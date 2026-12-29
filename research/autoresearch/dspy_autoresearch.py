"""AutoResearch with a DSPy agent instead of a Claude Code session, plus forgetting.

gepa.oa.engines.autoresearch hands one long Claude Code session the whole loop:
choose, edit, and evaluate candidates. Here that agent is a dspy.RLM whose REPL
has an `evaluate(candidate)` tool backed by the optimize_anything eval server.

Forgetting (Tan et al., "Scaling Discovery Requires Forgetting", 2610.20563):
the run is split into episodes. Each episode is a fresh RLM call that sees only
the task and the best candidate so far with its score and per-example results;
everything else the previous episode did is dropped.

Register with gepa.oa and use as optimize_anything(..., engine="dspy_autoresearch").
"""

from __future__ import annotations

import time
from typing import Any

import gepa.oa.engines  # noqa: F401  load built-ins first: the registry skips them once it is non-empty
from gepa.oa.budget import BudgetExhausted
from gepa.oa.engine import Result
from gepa.oa.registry import register_engine

import dspy

TEXT_KEY = "candidate"


class ImproveCandidate(dspy.Signature):
    """Improve the candidate by running experiments.

    Call `evaluate(candidate)` with a full {component: text} dict, keeping every key of
    `best_candidate`. It returns {"score", "results"}, where results maps each example id to its
    score and the evaluator's info, or {"error"} once the eval budget is spent. Each call costs
    one eval per example, so think before you call it: study the failures in the results, form a
    hypothesis about a mechanism, write the candidate, evaluate it, and keep what works. Prefer
    changing mechanisms (structure, decomposition, representation) over rewording or tuning
    constants. Conventions that hold across the data (output labels or values, their exact wording,
    the format) are general and worth stating; never memorize individual inputs. Stop when evaluations stop improving
    or the budget runs out, and summarize what you learned.
    """

    task: str = dspy.InputField()
    best_candidate: dict[str, str] = dspy.InputField()
    best_score: float = dspy.InputField()
    best_results: dict[str, Any] = dspy.InputField(desc="example id -> {score, info} for best_candidate")
    notes: str = dspy.OutputField(desc="what you tried and what you learned")


class DSPyAutoResearchEngine:
    """engine_config keys: agent_lm (dspy.LM, default dspy.settings.lm), episodes (int, default 1;
    more than 1 turns on forgetting), rlm (dict of dspy.RLM kwargs)."""

    name = "dspy_autoresearch"

    def __init__(self, config):
        ec = dict(config.engine_config)
        self.agent_lm = ec.pop("agent_lm", None)
        self.episodes = max(1, int(ec.pop("episodes", 1)))
        self.rlm_kwargs = {"max_iters": 20, "max_llm_calls": 30, **ec.pop("rlm", {})}
        if ec:
            raise TypeError(f"Unknown engine_config keys for {self.name}: {sorted(ec)}")
        self.max_token_cost = config.max_token_cost
        self.stop_at_score = config.stop_at_score

    def run(self, task, server) -> Result:
        str_seed = not isinstance(task.seed_candidate, dict)
        seed = {TEXT_KEY: task.seed_candidate or ""} if str_seed else dict(task.seed_candidate)
        to_eval = (lambda c: c[TEXT_KEY]) if str_seed else (lambda c: c)
        ids = [eid for s in ("train", "val") for eid, _ in server.iter_split(s)]
        task_md = "\n\n".join(x for x in (task.objective, task.background) if x)
        task_lm = dspy.settings.lm  # the program under evaluation keeps this LM, not the agent's
        lm = self.agent_lm or task_lm
        best = {"candidate": seed, "score": None, "results": {}}
        log: list[dict[str, Any]] = []
        state = {"exhausted": False}

        def evaluate(candidate: dict[str, str]) -> dict[str, Any]:
            """Score a {component: text} candidate on every visible example."""
            if state["exhausted"]:
                return {"error": "eval budget exhausted"}
            cand = {k: str(candidate.get(k, v)) for k, v in seed.items()}
            try:
                with dspy.context(lm=task_lm):
                    if ids:
                        s, info = server.evaluate_examples(to_eval(cand), example_ids=ids)
                        res = {e: {"score": info["scores"][e], "info": info["infos"].get(e)} for e in info["scores"]}
                    else:
                        s, info = server.evaluate(to_eval(cand))
                        res = {"_single": {"score": s, "info": info}}
            except BudgetExhausted:
                state["exhausted"] = True
                return {"error": "eval budget exhausted"}
            log.append({"episode": episode, "score": s})
            if best["score"] is None or s > best["score"]:
                best.update(candidate=cand, score=s, results=res)
            server.log_progress(s, candidate=to_eval(cand), reflection_cost=cost)
            print(
                f"[dspy-autoresearch] episode {episode} eval {len(log)}: {s:.4f} (best {best['score']:.4f})", flush=True
            )
            if self.stop_at_score is not None and s >= self.stop_at_score:
                state["exhausted"] = True
            return {"score": s, "results": res}

        cost, episode, start, notes = 0.0, 0, time.time(), []
        evaluate(seed)
        agent = dspy.RLM(ImproveCandidate, tools=[evaluate], **self.rlm_kwargs)
        while episode < self.episodes and not state["exhausted"]:
            episode += 1
            if self.max_token_cost is not None and cost >= self.max_token_cost:
                break
            # A new rollout_id per episode: identical inputs would otherwise replay the last episode from cache.
            episode_lm = lm.copy(rollout_id=episode)
            n_hist = len(episode_lm.history)
            with dspy.context(lm=episode_lm):
                try:
                    pred = agent(
                        task=task_md,
                        best_candidate=best["candidate"],
                        best_score=best["score"],
                        best_results=best["results"],
                    )
                    notes.append(pred.notes)
                except Exception as e:  # an episode that crashes still keeps its best candidate
                    notes.append(f"episode failed: {e!r}")
            cost += sum(h.get("cost") or 0.0 for h in episode_lm.history[n_hist:])

        return Result(
            best_candidate=to_eval(best["candidate"]),
            best_score=best["score"],
            total_evals=server.budget.used,
            eval_log=server.eval_log,
            metadata={
                "adapter_cost": cost,
                "dspy_autoresearch": {"episodes_run": episode, "notes": notes, "log": log},
                "wall_time": time.time() - start,
            },
        )

    def process_result(self, result, output_dir):
        pass


register_engine(DSPyAutoResearchEngine.name, DSPyAutoResearchEngine)
