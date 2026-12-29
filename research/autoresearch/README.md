# DSPy AutoResearch experiment

This is a research snapshot, outside the DSPy package. [AutoResearch](dspy_autoresearch.py) gives a `dspy.RLM` the current program, per-example feedback, and an `evaluate` tool. It chooses edits and tests them without a Claude Code session. [Meta-Harness](dspy_meta_harness.py) gives its proposer the search history but leaves evaluation to an outer loop. Both register engines with GEPA's `optimize_anything`.

![Accuracy gains on Symptom2Disease versus the remaining four tasks](optimizer-matrix-slack.png)

## What the 240 runs show

Average held-out gain in percentage points over **each run's own baseline**. The task LM was GPT-6 Luna throughout. Columns vary the proposer and whether it can rewrite instructions or the whole source of each Flex step.

| Method | Luna instructions | Luna Flex | Sol instructions | Sol Flex |
| --- | ---: | ---: | ---: | ---: |
| `ar` AutoResearch | 15.53 | 16.87 | 19.40 | 18.80 |
| `arf` AutoResearch with forgetting | 16.40 | 16.27 | 18.00 | 18.60 |
| `rlm` ProAct RLMOptimizer | 14.20 | 9.80 | 18.60 | 17.00 |
| `mh` Meta-Harness | 10.80 | 16.60 | 14.60 | 17.40 |
| `oa` optimize_anything with GEPA | 14.53 | 14.00 | 17.20 | 15.60 |
| `dspy` dspy.GEPA | 11.80 | 12.27 | 13.40 | 12.80 |

Symptom2Disease drives much of the difference: the original program lacks the label vocabulary. Start with `s2d-sol-ar-900-s0` in [search.csv](search.csv). The seed scored 0/60, then three edits scored 46, 59 and 60/60. On the separate test set the program went from 1% to 76%. Compare `s2d-sol-rlm-900-s0` (2% to 70%) and then repeat without this task. A perfect visible score does not imply perfect transfer.

The other tasks are LawBench charge prediction, USPTO-50k retrosynthesis, FiNER financial tags and SciCite citation intent. Each run has 30 train, 30 validation and 100 test examples. Luna used seeds 0–2 and GPT-6.1 Sol used seed 0. Seeds can change the sample, including the Symptom2Disease test subset. Standard programs use ChainOfThought and/or Predict; Flex starts from Predict. ProAct here means the metric-driven optimizer on a separate DSPy fork, not the complete ProAct system. It reserved 15 examples for confirmation and kept the original in 20 of 40 runs. AutoResearch used all 60 visible examples for selection. Compare these policies before attributing a gap to proposal quality.

## Following a run

- [results.csv](results.csv): one row per completed run. `search_seconds` excludes baseline and final testing. `run` joins all files and is the original cmpnd run tag.
- [search.csv](search.csv): 1,596 scored steps for `ar`, `arf` and `mh`. Scores are fractions on the visible pool. Episode 0 is the AutoResearch seed. Repeated candidate IDs mean repeat evaluations. For restarted logs only the final attempt is included. Earlier candidates have no held-out scores.
- [proact.csv](proact.csv): logged candidates, program runs, comparisons and selection for each `rlm` run.
- [traces.csv.gz](traces.csv.gz): 214,741 cmpnd trace summaries across all six methods. Decompress with `gzip -dc traces.csv.gz`. The zero-based index is local to each run. Times are relative to its first observed trace, at second precision. A trace can contain many calls. Blank program names were unnamed in cmpnd. Raw examples, generated text, service identifiers and credentials are excluded from the public export.

**Costs were not normalized.** The target was 900 program evaluations, not a dollar cap. Some methods stopped early and confirmation could add calls. Trace estimates include baseline and test calls. Sum `trace_usd` and `recovered_usd` once per row: where the parent had no price but reported tokens, the latter sums priced child calls checked against the token counts. Blank prices are unknown. These are catalog estimates, not invoices.

For 16 of 120 task/proposer/edit-mode/method groups, the available trace totals did not reproduce the archived group mean before recovery. `group_matches_original_rounding=False` flags these groups. For those groups use `original_group_mean_usd` once plus mean recovered cost, not individual estimates. Retries can share tags. Among the remaining AutoResearch/ProAct pairs only seven were within 20% of the cheaper run. A fair fixed-spend comparison needs new validation-selected checkpoints, fresh unchanged-parent reruns and separate accounting for provider failures.

## Running one experiment

From this directory, use Python 3.11 and Deno on PATH (tested environment: Deno 2.9.9). The GEPA Git revision matters: its package version alone does not identify the engine API.

```bash
uv venv --python 3.11
uv pip install -e ../.. 'gepa[full] @ git+https://github.com/gepa-ai/gepa@a1c0d0339aaac1b547448c3b7f0aa7eab63ecc47' cmpnd==0.180.0 datasets==5.2.0
```

Configure cmpnd in your environment and set `AZURE_API_BASE` and `AZURE_API_KEY` for an OpenAI-compatible endpoint with the named deployments. The historical cmpnd SDK may require upgrading for current servers. This command **makes paid calls** and records traces. Use a fresh output directory and a separate cmpnd project for reruns.

```bash
TASK=s2d SEED=0 PROPOSER=gpt-6.1-sol .venv/bin/python beta_oa.py ar 900
```

Set `FLEX=1` to allow code edits. Use `arf` for up to 20 fresh episodes with the incumbent carried forward, `mh`, `oa` or `dspy` for the other public arms. `rlm` requires separate authorized access to the ProAct fork and its dependencies. The [driver](beta_oa.py) contains all signatures, metrics and splits. It retains the experiment's one-time Deno version check workaround. Output goes to `out/`; generated code is untrusted and should stay sandboxed.

`s2d` and `scicite` download from Hugging Face. For `lawbench`, `finer` and `uspto`, fetch the original Meta-Harness files first (Bash):

```bash
set -e
root=https://raw.githubusercontent.com/stanford-iris-lab/meta-harness/430235011563837090d9c608f8ab4a72dc053de4/reference_examples/text_classification/data
mkdir -p data/{lawbench,finer,uspto}
for file in constants.py {lawbench,finer,uspto}/{train,val,test}.jsonl; do
  curl -fsSL "$root/${file/lawbench/crime_prediction}" -o "data/$file"
done
```
