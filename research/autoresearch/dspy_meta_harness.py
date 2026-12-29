"""Meta-Harness with a DSPy proposer instead of a Claude Code subprocess.

The outer loop follows gepa.oa.engines.meta_harness: score the seed and each
proposal on the visible train+val pool, keep an overall and a per-example
frontier, log every candidate, and stop on budget. The proposer, which gepa
runs as `claude --print` over a work directory, is a dspy.RLM: the history it
would read from files (summary, frontier, candidate texts, per-example traces,
earlier reports) arrives as REPL variables it explores with code and sub-LM
calls, and it returns typed proposals instead of writing pending_eval.json.

Candidates are always {component: text} dicts internally, so multi-predictor
DSPy programs work; a str seed is wrapped as {"candidate": text}.

Register with gepa.oa and use as optimize_anything(..., engine="dspy_meta_harness").
"""

from __future__ import annotations

import json
import time
from typing import Any, Literal

import gepa.oa.engines  # noqa: F401  load built-ins first: the registry skips them once it is non-empty
import pydantic
from gepa.oa.budget import BudgetExhausted
from gepa.oa.engine import Result
from gepa.oa.registry import register_engine

import dspy

TEXT_KEY = "candidate"


class Proposal(pydantic.BaseModel):
    name: str = pydantic.Field(description="snake_case, unique across the run")
    hypothesis: str = pydantic.Field(description="falsifiable claim about why this beats its base")
    axis: Literal["exploitation", "exploration"]
    base: str = pydantic.Field(description="name of the candidate this builds on")
    components: list[str] = pydantic.Field(description="short tags for the mechanisms it uses")
    candidate: dict[str, str] = pydantic.Field(description="full new text for every component key of the seed")


class ProposeCandidates(dspy.Signature):
    """Run one iteration of Meta-Harness candidate evolution.

    Analyze before proposing. Read the evolution summary to see what was tried, the frontier
    (overall best plus `per_example`: which candidate won each example), the texts of the best
    and per-example-winning candidates, and above all `eval_traces`: per-example scores and the
    evaluator's info for every scored candidate. Find why the best and worst candidates scored as
    they did, then form falsifiable hypotheses that each target a different mechanism.

    Good candidates change a mechanism: a new decomposition or control flow, a new prompt
    architecture (e.g. organized by failure clusters), a new representation, or a fusion of
    mechanisms from candidates that win different examples. Candidates that only reword or tune
    constants of an existing one almost always tie or regress; if recent iterations explored one
    axis, pick another. Mix exploitation and exploration.

    Conventions that hold across the data, such as the set of output labels or values, their exact
    wording and granularity, and the expected format, are general and worth stating explicitly.
    Never memorize individual inputs or echo example identifiers.
    Start each candidate from a strong existing candidate's text and edit it; keep every component
    key of the seed. Write a report of at most 30 lines on the last iteration's results: what
    changed, what improved or regressed and why, and a takeaway.
    """

    task: str = dspy.InputField(desc="objective, background, and how candidates are scored")
    seed_candidate: dict[str, str] = dspy.InputField()
    evolution_summary: list[dict[str, Any]] = dspy.InputField(desc="one row per scored candidate, oldest first")
    frontier: dict[str, Any] = dspy.InputField()
    candidate_texts: dict[str, dict[str, str]] = dspy.InputField(desc="name -> candidate, for every scored candidate")
    eval_traces: dict[str, dict[str, Any]] = dspy.InputField(
        desc="name -> {example_id: {score, info}}; info is what the evaluator returned"
    )
    earlier_reports: list[str] = dspy.InputField()
    max_candidates: int = dspy.InputField()
    report: str = dspy.OutputField()
    proposals: list[Proposal] = dspy.OutputField(desc="between 1 and max_candidates new candidates")


class MetaHarnessProposer(dspy.Module):
    def __init__(self, **rlm_kwargs):
        self.propose = dspy.RLM(ProposeCandidates, **rlm_kwargs)

    def forward(self, **inputs):
        return self.propose(**inputs)


class DSPyMetaHarnessEngine:
    """engine_config keys: proposer_lm (dspy.LM, default dspy.settings.lm), max_iterations (50),
    max_candidates_per_iter (3), rlm (dict of dspy.RLM kwargs)."""

    name = "dspy_meta_harness"

    def __init__(self, config):
        ec = dict(config.engine_config)
        self.proposer_lm = ec.pop("proposer_lm", None)
        self.max_iterations = ec.pop("max_iterations", 50)
        self.max_candidates = max(1, int(ec.pop("max_candidates_per_iter", 3)))
        self.proposer = MetaHarnessProposer(**{"max_iters": 15, "max_llm_calls": 30, **ec.pop("rlm", {})})
        if ec:
            raise TypeError(f"Unknown engine_config keys for {self.name}: {sorted(ec)}")
        self.max_token_cost = config.max_token_cost
        self.stop_at_score = config.stop_at_score

    def run(self, task, server) -> Result:
        str_seed = not isinstance(task.seed_candidate, dict)
        seed = {TEXT_KEY: task.seed_candidate or ""} if str_seed else dict(task.seed_candidate)
        to_eval = (lambda c: c[TEXT_KEY]) if str_seed else (lambda c: c)
        ids = [eid for s in ("train", "val") for eid, _ in server.iter_split(s)]
        task_md = "\n\n".join(
            x
            for x in (
                f"Objective: {task.objective}" if task.objective else "",
                f"Background: {task.background}" if task.background else "",
                f"Each candidate is scored as the mean over {len(ids)} examples; each example costs one eval."
                if ids
                else "Each candidate is scored once.",
            )
            if x
        )

        texts: dict[str, dict[str, str]] = {}
        traces: dict[str, dict[str, Any]] = {}
        summary: list[dict[str, Any]] = []
        frontier: dict[str, Any] = {"best_name": None, "best_score": None, "per_example": {}}
        reports: list[str] = []
        proposer_cost, stop_reason, iteration, empty_iters = 0.0, "max_iterations", 0, 0
        lm = self.proposer_lm or dspy.settings.lm
        start = time.time()

        def score(name, cand, meta):
            if ids:
                s, info = server.evaluate_examples(to_eval(cand), example_ids=ids)
                per = {eid: {"score": info["scores"][eid], "info": info["infos"].get(eid)} for eid in info["scores"]}
            else:
                s, info = server.evaluate(to_eval(cand))
                per = {"_single": {"score": s, "info": info}}
            prev = frontier["best_score"]
            texts[name], traces[name] = cand, per
            if prev is None or s > prev:
                frontier.update(best_name=name, best_score=s)
            for eid, r in per.items():
                cur = frontier["per_example"].get(eid)
                if cur is None or r["score"] > cur["score"]:
                    frontier["per_example"][eid] = {"best_name": name, "score": r["score"]}
            summary.append(
                {"iteration": iteration, "name": name, "score": s, "delta": None if prev is None else s - prev, **meta}
            )
            server.log_progress(s, candidate=to_eval(cand), reflection_cost=proposer_cost)
            print(
                f"[dspy-meta-harness] iter {iteration} {name}: {s:.4f} (best {frontier['best_score']:.4f})", flush=True
            )
            return s

        try:
            iteration = 0
            score("baseline", seed, {"axis": "seed", "hypothesis": "", "components": []})
            while iteration < self.max_iterations:
                iteration += 1
                remaining = server.budget.remaining
                if server.budget.exhausted or (remaining is not None and remaining < max(1, len(ids))):
                    stop_reason = "eval_budget_exhausted"
                    break
                if empty_iters >= 3:
                    stop_reason = "no_candidates"
                    break
                if self.max_token_cost is not None and proposer_cost >= self.max_token_cost:
                    stop_reason = "token_budget_exhausted"
                    break
                n_hist = len(lm.history)
                with dspy.context(lm=lm):
                    pred = self.proposer(
                        task=task_md,
                        seed_candidate=seed,
                        evolution_summary=summary,
                        frontier=frontier,
                        candidate_texts=texts,
                        eval_traces=traces,
                        earlier_reports=reports,
                        max_candidates=self.max_candidates,
                    )
                proposer_cost += sum(h.get("cost") or 0.0 for h in lm.history[n_hist:])
                empty_iters = 0 if pred.proposals else empty_iters + 1
                if pred.report:
                    reports.append(f"After iteration {iteration - 1}:\n{pred.report}")
                for p in pred.proposals[: self.max_candidates]:
                    name = p.name if p.name not in texts else f"{p.name}_i{iteration}"
                    cand = {k: p.candidate.get(k, v) for k, v in seed.items()}  # keep the seed's keys
                    s = score(name, cand, p.model_dump(exclude={"candidate", "name"}))
                    if self.stop_at_score is not None and s >= self.stop_at_score:
                        raise StopIteration
        except BudgetExhausted:
            stop_reason = "eval_budget_exhausted"
        except StopIteration:
            stop_reason = "stop_at_score"

        best = texts[frontier["best_name"]]
        return Result(
            best_candidate=to_eval(best),
            best_score=frontier["best_score"],
            total_evals=server.budget.used,
            eval_log=server.eval_log,
            metadata={
                "adapter_cost": proposer_cost,
                "dspy_meta_harness": {
                    "iterations_run": iteration,
                    "stop_reason": stop_reason,
                    "summary": summary,
                    "reports": reports,
                    "frontier": frontier,
                },
                "wall_time": time.time() - start,
            },
        )

    def process_result(self, result, output_dir):
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "dspy_meta_harness.json").write_text(
                json.dumps(result.metadata["dspy_meta_harness"], indent=2, default=str)
            )


register_engine(DSPyMetaHarnessEngine.name, DSPyMetaHarnessEngine)
