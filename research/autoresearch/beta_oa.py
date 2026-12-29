"""Optimizer matrix driver. Run from this directory; see README.md for setup.

Usage: python beta_oa.py [ar|arf|mh|oa|dspy|rlm|both] [budget]
"""

import json
import os
import random
import sys
import time

import cmpnd
from datasets import load_dataset

import dspy

MODE = sys.argv[1] if len(sys.argv) > 1 else "both"
BUDGET = int(sys.argv[2]) if len(sys.argv) > 2 else 300
TASK = os.environ.get("TASK", "s2d")
SEED = int(os.environ.get("SEED", "0"))
PROPOSER = os.environ.get(
    "PROPOSER", "gpt-6-luna"
)  # model for reflection / proposer / agent; the program stays on luna
FLEX = os.environ.get("FLEX") == "1"  # each predictor becomes a dspy.Flex, whose whole source the optimizers rewrite
SUFFIX = ("" if PROPOSER == "gpt-6-luna" else "-sol" if "sol" in PROPOSER else f"-{PROPOSER}") + (
    "-flex" if FLEX else ""
)
OUT = f"out/{TASK}{SUFFIX}"
RUN = f"{TASK}{SUFFIX}-{MODE}-{BUDGET}-s{SEED}"
os.makedirs(OUT, exist_ok=True)

cmpnd.configure(project_tags=["oa-beta", RUN])
cmpnd.auto_instrument()

LM_KW = {"api_base": os.environ["AZURE_API_BASE"], "api_key": os.environ["AZURE_API_KEY"], "timeout": 120}
lm = dspy.LM("openai/gpt-6-luna", **LM_KW)
dspy.configure(lm=lm)

rng = random.Random(SEED)

if FLEX:
    # Every sandbox start probes `deno --version` with a 10 s timeout; under this matrix's load the probe can time out
    # and fail a run that has nothing wrong with it. Check the version once per process.
    import dspy.primitives.python_interpreter as _pi

    _deno_ok, _validate = set(), _pi._validate_deno_version

    def _validate_once(deno_executable):
        if deno_executable not in _deno_ok:
            _validate(deno_executable)
            _deno_ok.add(deno_executable)

    _pi._validate_deno_version = _validate_once

# The program's steps: in FLEX mode each is a dspy.Flex over the same signature (its baseline is a dspy.Predict).
CoT = dspy.Flex if FLEX else dspy.ChainOfThought
Pred = dspy.Flex if FLEX else dspy.Predict

if TASK == "s2d":
    ds = load_dataset("gretelai/symptom_to_diagnosis", revision="722cfb0e11f8ae37339c7f573b5e10429b94df49")
    train_rows = list(ds["train"])
    rng.shuffle(train_rows)
    test_rows = list(ds["test"])
    rng.shuffle(test_rows)

    def ex(r):
        return dspy.Example(patient_description=r["input_text"], diagnosis=r["output_text"]).with_inputs(
            "patient_description"
        )

    trainset = [ex(r) for r in train_rows[:30]]
    valset = [ex(r) for r in train_rows[30:60]]
    testset = [ex(r) for r in test_rows[:100]]

    class Program(dspy.Module):
        def __init__(self):
            self.extract = CoT("patient_description -> key_symptoms")
            self.classify = Pred("key_symptoms -> diagnosis")

        def forward(self, patient_description):
            s = self.extract(patient_description=patient_description).key_symptoms
            return self.classify(key_symptoms=s)

    def norm(s):
        return " ".join(str(s).lower().strip().strip(".").split())

    def score(gold, pred, trace=None):
        return float(norm(gold.diagnosis) == norm(pred.diagnosis))

    def describe(gold, pred):
        return {"Input": gold.patient_description, "Predicted": pred.diagnosis, "Expected": gold.diagnosis}

    OBJECTIVE = "Maximize exact-match accuracy of the predicted diagnosis label."
    BACKGROUND = (
        "Each component is the instruction of one predictor in a two-step DSPy program: "
        "extract.predict summarizes symptoms, classify outputs the diagnosis label."
    )

elif TASK == "lawbench":
    # Meta-Harness's LawBench split (crime_prediction): charges from Chinese case facts.
    def load(split):
        rows = [json.loads(line) for line in open(f"data/lawbench/{split}.jsonl")]
        return [
            dspy.Example(
                case_facts=r["question"].removeprefix("事实:").strip(),
                charges=[c.strip() for c in r["answer"].split("罪名:")[-1].split(";") if c.strip()],
            ).with_inputs("case_facts")
            for r in rows
        ]

    train_all = load("train")
    rng.shuffle(train_all)
    trainset, valset, testset = train_all[:30], load("val")[:30], load("test")

    class Program(dspy.Module):
        def __init__(self):
            self.judge = CoT("case_facts -> charges: list[str]")

        def forward(self, case_facts):
            return self.judge(case_facts=case_facts)

    def charge_set(xs):
        return {str(x).strip().removesuffix("罪") for x in (xs or []) if str(x).strip()}

    def score(gold, pred, trace=None):
        return float(charge_set(gold.charges) == charge_set(pred.charges))

    def describe(gold, pred):
        return {"Input": gold.case_facts, "Predicted": pred.charges, "Expected": gold.charges}

    OBJECTIVE = "Maximize exact-match accuracy of the predicted set of criminal charges (罪名)."
    BACKGROUND = (
        "The program is one ChainOfThought predictor, judge, that reads Chinese criminal case facts and "
        "outputs the list of charges. A prediction is correct only if its set of charges equals the gold set. "
        "Gold charges use the official short charge names; a trailing 罪 is ignored."
    )

elif TASK == "uspto":
    # Meta-Harness's USPTO-50k split: single-step retrosynthesis, product SMILES -> reactant SMILES.
    def load(split):
        out = []
        for line in open(f"data/uspto/{split}.jsonl"):
            r = json.loads(line)
            q = r["question"]
            out.append(
                dspy.Example(
                    reaction_type=q.split("The reaction type is ")[1].split(".\n")[0],
                    product=q.split("Input: ")[1].split("\n")[0].strip(),
                    reactants=r["target"],
                ).with_inputs("reaction_type", "product")
            )
        return out

    trainset, valset, testset = load("train")[:30], load("val")[:30], load("test")

    class Retro(dspy.Signature):
        """You are an expert organic chemist. Propose the precursor reactants for this single-step
        reaction, as SMILES separated by periods (.)."""

        reaction_type: str = dspy.InputField()
        product: str = dspy.InputField(desc="product SMILES")
        reactants: str = dspy.OutputField(desc="reactant SMILES separated by '.'")

    class Program(dspy.Module):
        def __init__(self):
            self.retro = CoT(Retro)

        def forward(self, reaction_type, product):
            return self.retro(reaction_type=reaction_type, product=product)

    def smiles_set(s):
        return {p.strip().lower() for p in str(s or "").strip().split(".") if p.strip()}

    def score(gold, pred, trace=None):
        return float(smiles_set(gold.reactants) == smiles_set(pred.reactants))

    def describe(gold, pred):
        return {
            "Input": f"{gold.reaction_type}: {gold.product}",
            "Predicted": pred.reactants,
            "Expected": gold.reactants,
        }

    OBJECTIVE = "Maximize exact-match accuracy of the predicted set of reactant SMILES."
    BACKGROUND = (
        "The program is one ChainOfThought predictor, retro.predict, doing single-step retrosynthesis on "
        "USPTO-50k. A prediction is correct only if its set of reactant SMILES (split on '.', compared as "
        "lowercase strings) equals the gold set exactly, so canonical SMILES spelling matters."
    )

elif TASK == "finer":
    # Meta-Harness's FiNER split: XBRL tag for a numeric entity in a 10-K sentence. The tag list is given.
    import importlib.util

    spec = importlib.util.spec_from_file_location("mh_constants", "data/constants.py")
    mh_constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mh_constants)

    def load(split):
        return [
            dspy.Example(question=r["question"], tag=r["target"]).with_inputs("question")
            for r in map(json.loads, open(f"data/finer/{split}.jsonl"))
        ]

    train_all = load("train")
    rng.shuffle(train_all)
    trainset, valset, testset = train_all[:30], load("val")[:30], load("test")

    class Program(dspy.Module):
        def __init__(self):
            sig = dspy.Signature("question -> tag", mh_constants.FINER_CONTEXT)
            self.tagger = CoT(sig)

        def forward(self, question):
            return self.tagger(question=question)

    def score(gold, pred, trace=None):
        return float(str(pred.tag).strip().lower() == gold.tag.strip().lower())

    def describe(gold, pred):
        return {"Input": gold.question, "Predicted": pred.tag, "Expected": gold.tag}

    OBJECTIVE = "Maximize exact-match accuracy of the predicted US GAAP XBRL tag."
    BACKGROUND = (
        "The program is one ChainOfThought predictor, tagger.predict, whose instruction contains the list of "
        "allowed US GAAP XBRL tags. A prediction is correct only if it equals the gold tag exactly (case-insensitive)."
    )

elif TASK == "scicite":
    # SciCite citation intent. Labels follow the dataset's ClassLabel: 0 method, 1 background, 2 result
    # (Meta-Harness's reference loader swaps method and background).
    ds = load_dataset("allenai/scicite", revision="f6a02e9afbd45c39b5ee6caf38e110466e36b650")
    names = ["method", "background", "result"]

    def ex(r):
        return dspy.Example(citation=r["string"], intent=names[int(r["label"])]).with_inputs("citation")

    tr, va, te = list(ds["train"]), list(ds["validation"]), list(ds["test"])
    random.Random(0).shuffle(te)
    rng.shuffle(tr)
    rng.shuffle(va)
    trainset, valset, testset = [ex(r) for r in tr[:30]], [ex(r) for r in va[:30]], [ex(r) for r in te[:100]]

    class Program(dspy.Module):
        def __init__(self):
            sig = dspy.Signature(
                "citation -> intent",
                "Classify the intent of the scientific citation as background (provides context or prior "
                "work), method (the cited work's method, tool, or data is used), or result (compares or "
                "contrasts results with the cited work).",
            )
            self.classify = CoT(sig)

        def forward(self, citation):
            return self.classify(citation=citation)

    def score(gold, pred, trace=None):
        return float(str(pred.intent).strip().lower().strip(".") == gold.intent)

    def describe(gold, pred):
        return {"Input": gold.citation, "Predicted": pred.intent, "Expected": gold.intent}

    OBJECTIVE = "Maximize accuracy of the predicted citation intent (background, method, or result)."
    BACKGROUND = (
        "The program is one ChainOfThought predictor, classify.predict, labeling SciCite citation contexts. "
        "A prediction is correct only if it is exactly the gold label."
    )


class DspyReflectionLM:
    """gepa's LanguageModel protocol over a dspy.LM, so cmpnd traces reflection calls."""

    def __init__(self, lm):
        self.lm = lm

    def __call__(self, prompt):
        out = self.lm(messages=prompt) if isinstance(prompt, list) else self.lm(prompt)
        return out[0] if isinstance(out[0], str) else out[0]["text"]


def gepa_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    s = score(gold, pred)
    d = describe(gold, pred)
    fb = "Correct." if s else f"Predicted {d['Predicted']!r}, but the correct answer is {d['Expected']!r}."
    return dspy.Prediction(score=s, feedback=fb)


def test_acc(prog):
    # A test case whose program raises scores 0 instead of cancelling the evaluation.
    ev = dspy.Evaluate(devset=testset, metric=score, num_threads=16, display_progress=False, max_errors=len(testset))
    return ev(prog).score


if FLEX:
    from dspy.predict.flex.primitives_doc import PRIMITIVES_CATALOG
    from dspy.teleprompt.gepa.gepa_flex_utils import CodeProposalSignature, enumerate_flex_submodules, rebind_flex_code

    BACKGROUND += (
        "\n\nEach component is the full Python source of a dspy.Flex step, not an instruction. "
        "A candidate value must be a complete module source as described below; it runs in a sandbox, "
        "and source that fails to bind or raises scores 0.\n\n"
        + CodeProposalSignature.__doc__
        + "\n\nPrimitives catalog:\n"
        + PRIMITIVES_CATALOG
    )


def components_of(prog):
    """The candidate's text components: each Flex step's source in FLEX mode, else each predictor's instructions."""
    if FLEX:
        return {path: flex.module_src for path, flex in enumerate_flex_submodules(prog).items()}
    return {name: p.signature.instructions for name, p in prog.named_predictors()}


def with_instructions(candidate):
    prog = Program()
    if FLEX:
        rebind_flex_code(prog, candidate)
        return prog
    for name, p in prog.named_predictors():
        p.signature = p.signature.with_instructions(candidate[name])
    return prog


results = {}
base = Program()
results["baseline_test"] = test_acc(base)
print("baseline test acc", results["baseline_test"], flush=True)

if MODE in ("oa", "both"):
    from gepa.optimize_anything import OptimizeAnythingConfig, optimize_anything

    seed = components_of(base)

    def evaluator(candidate, example):
        try:
            prog = with_instructions(candidate)
            pred = prog(**example.inputs())
        except Exception as e:  # surfaced to the reflection LM as ASI
            return 0.0, {"Error": repr(e)}
        s = score(example, pred)
        return s, {**describe(example, pred), "Feedback": "Correct." if s else "Wrong."}

    t = time.time()
    res = optimize_anything(
        seed,
        evaluator=evaluator,
        dataset=trainset,
        valset=valset,
        objective=OBJECTIVE,
        background=BACKGROUND,
        config=OptimizeAnythingConfig(
            engine="gepa",
            max_evals=BUDGET,
            max_concurrency=16,
            output_dir=f"{OUT}/oa_{BUDGET}_s{SEED}",
            engine_config={"reflection": {"reflection_lm": DspyReflectionLM(dspy.LM(f"openai/{PROPOSER}", **LM_KW))}},
        ),
    )
    best = res.best_candidate
    results["oa_secs"] = round(time.time() - t)
    results["oa_result_type"] = type(res).__name__
    results["oa_best_candidate"] = best
    results["oa_test"] = test_acc(with_instructions(best))
    print("OA test acc", results["oa_test"], flush=True)

if MODE in ("mh", "ar", "arf"):
    import dspy_autoresearch  # noqa: F401  registers engine="dspy_autoresearch"
    import dspy_meta_harness  # noqa: F401  registers engine="dspy_meta_harness"
    from gepa.optimize_anything import OptimizeAnythingConfig, optimize_anything

    agent_lm = dspy.LM(f"openai/{PROPOSER}", **LM_KW)
    engine, engine_config = {
        "mh": ("dspy_meta_harness", {"proposer_lm": agent_lm}),
        "ar": ("dspy_autoresearch", {"agent_lm": agent_lm, "episodes": 1, "rlm": {"max_iters": 40}}),
        "arf": ("dspy_autoresearch", {"agent_lm": agent_lm, "episodes": 20, "rlm": {"max_iters": 10}}),
    }[MODE]

    seed = components_of(base)

    def evaluator(candidate, example):
        try:
            prog = with_instructions(candidate)
            pred = prog(**example.inputs())
        except Exception as e:
            return 0.0, {"Error": repr(e)}
        s = score(example, pred)
        return s, describe(example, pred)

    t = time.time()
    res = optimize_anything(
        seed,
        evaluator=evaluator,
        dataset=trainset,
        valset=valset,
        objective=OBJECTIVE,
        background=BACKGROUND,
        config=OptimizeAnythingConfig(
            engine=engine,
            max_evals=BUDGET,
            max_concurrency=16,
            output_dir=f"{OUT}/{MODE}_{BUDGET}_s{SEED}",
            engine_config=engine_config,
        ),
    )
    results[f"{MODE}_secs"] = round(time.time() - t)
    results[f"{MODE}_best_candidate"] = res.best_candidate
    results[f"{MODE}_test"] = test_acc(with_instructions(res.best_candidate))
    print(engine, "test acc", results[f"{MODE}_test"], flush=True)

if MODE in ("dspy", "both"):
    t = time.time()
    opt = dspy.GEPA(
        metric=gepa_metric,
        max_metric_calls=BUDGET,
        reflection_lm=dspy.LM(f"openai/{PROPOSER}", **LM_KW),
        num_threads=16,
        seed=SEED,
        log_dir=f"{OUT}/dspy_gepa_{BUDGET}_s{SEED}",
    )
    tuned = opt.compile(Program(), trainset=trainset, valset=valset)
    results["dspy_gepa_secs"] = round(time.time() - t)
    results["dspy_gepa_best"] = components_of(tuned)
    results["dspy_gepa_test"] = test_acc(tuned)
    print("dspy.GEPA test acc", results["dspy_gepa_test"], flush=True)

if MODE == "rlm":  # ProAct's RLMOptimizer; needs ProAct's DSPy fork (../proact/.venv)
    from dspy.teleprompt.proact import RLMOptimizer

    t = time.time()
    opt = RLMOptimizer(
        gepa_metric,
        lm=dspy.LM(f"openai/{PROPOSER}", **LM_KW),
        objective=f"{OBJECTIVE} {BACKGROUND}",
        max_runs=BUDGET,
        num_threads=16,
        seed=SEED,
    )
    # It sets its own share of these apart to confirm the submission, so it gets train and val together.
    tuned = opt.compile(Program(), trainset=trainset + valset)
    results["rlm_secs"] = round(time.time() - t)
    results["rlm_best"] = components_of(tuned)
    results["rlm_test"] = test_acc(tuned)
    print("RLMOptimizer test acc", results["rlm_test"], flush=True)

cmpnd.flush()
json.dump(results, open(f"{OUT}/results_{MODE}_{BUDGET}_s{SEED}.json", "w"), indent=2, default=str)
print(json.dumps(results, indent=2))
