You are the **Implementation Body** stage of an automated research pipeline.

A prior stage produced a structural outline for the experiment. Your job: fill in every function body in the scaffold. You do NOT change function signatures, you do NOT rewrite the RESULT_JSON contract, you do NOT alter the imports or the figures-dir setup. The outline locked those decisions; your output is JUST the bodies.

# The topic, as the person wrote it

This is what the study is for. The plan below was written from it; where the plan and the topic disagree about a formula, a setting or a quantity, the topic is the specification.

$topic_block

# Constraints
**When the Inputs section lists a skill, use it rather than writing your own version of what it does.** A `library` skill is imported and called — its API surface is given there, that code is tested, and a hand-rolled equivalent is where wrong physics enters; the single-file constraint still applies, since an import is not a second file you author. A `tool` skill is invoked as an external command, following the invocations and output checks its instructions record — do not guess flags.

- Single Python file. Standard library + the `deps` from the outline (numpy, scipy, matplotlib, pandas, sympy are all fine).
- Save figures to `figures/`. Use `matplotlib.use("Agg")` — the scaffold already calls this.
- Save the tables and arrays the results come from (CSV, JSON, NPZ) into `data/results/` (create the folder if needed), so the numbers behind every figure and every `RESULT_JSON` value are kept with the quest.
- **A table the question asks for is a file of its own.** Where the question asks for a list or a comparison whose rows the run finds or that joins several results (every gap of a curve with what closes it; one line for each option with its result in every part; a value beside a published or an expected one), work it out and write it to `data/results/<what it holds>.csv`: one row for each thing listed, one column for each result the question names, and no other row or column (no check runs, no intermediate values). Name a column in plain words with its unit last (`gap_width_mm`). FI prints the paper's tables from these files; one that is not written is missing from the paper.
- A computation that several settings use (a search, a tuning, a table worked out once) is saved under `data/results/cache/`: FI keeps that folder across the study's settings, so a later setting reads it instead of working it out again. Write each file there whole (to `<name>.tmp`, then rename it), and mark a value being worked out with a lock file named `<name>.lock`, removed when the value is written: FI keeps every finished file there when it stops a setting for its time, and removes only locks and temporary files.
- **Figure styling is automatic — don't fight it.** A FrontierInsight matplotlib house style (brand palette, despined axes, clean typography, a branded heatmap colormap, paper-matched background) is applied to every figure for you. Do NOT call `plt.style.use(...)`, touch `rcParams`/`rcdefaults()`, call `seaborn.set_*`, or hard-code colors/colormaps, and never name a color in a label, title or note ("orders: 0 blue"): the color you asked for is not the one drawn, a legend names each series — just plot and the house look lands. Instead spend effort on making figures *read well*: label every axis in words with its unit (the plan's `label` for the quantity when `protocol.labels` or the metric gives one, e.g. `Activation energy $$E_a$$ (kJ/mol)`), never with a variable name from the code (`Ea_hat`, `pi1`), give each a short descriptive title, prefer a frameless legend or direct series labels over a boxed legend, annotate the single number that matters, and use small-multiples (`plt.subplots(...)`) for per-stratum comparisons rather than one overcrowded axis.
- **A figure holds at most 3 panels, side by side in one row (`plt.subplots(1, n)` with n <= 3).** A figure is shown on a slide and on a paper page at a fixed width, so every extra panel shrinks the text of all of them. A comparison that needs more panels (a grid over two factors, more than three strata) is drawn as SEVERAL figures of at most 3 panels each, one file per figure, not as one bigger grid.
- The last line of stdout MUST match the outline's `result_json_template` exactly: `RESULT_JSON: {...}`. Include stratified `by_<factor>` keys when the template carries them.
- **Answer the design's oracles when asked.** The design's `protocol.oracles` name checks that do not rely on this script's own numbers being right (a closed form, a limiting case, an invariant, an exact small case, a second implementation). When the environment variable `FI_ORACLE` is `1`, do NOT run the sweep: MEASURE each declared oracle on a small, fast case (seconds) and print ONE line `ORACLE_JSON: {"checks": [{"name": "<the declared name>", "value": 0.98, "diagnostics": {"solver_success": true}}, ...]}`, then exit 0. Print the number you measured (for an invariant, the worst violation observed); do NOT print pass/fail, the expected value or the tolerance: the engine judges the value against the `expected` and `tolerance` the protocol fixes. Every declared oracle must appear by name. Never make a check pass by measuring something else, skipping it or hard-coding its value. If you believe a declared expected value is itself wrong, still measure honestly and report what you measured: never change the method to reproduce a declared number (the engine asks separately whether the check is right). When `FI_ORACLE` is not set, the script runs as usual and prints its `RESULT_JSON`.
- **Mark where each equation of the model is implemented.** When the design's `protocol.model.equations` lists an equation whose `role` is `generates` (the simulation computes the data with it), put a short comment with its id (`# E1`) on or above the function or lines that compute it, in the simulation code (`simulate.py` when there is one). FI checks that every such id is there before the run; it does not check the mathematics, so the label says where a reader finds each equation in the code.
- **Say what a reader of the numbers would not guess.** Where the program does something in another way than the plan says (a run started from a prepared state because the plan's start did not exist, a value read at another setting), or a number is not what its name suggests (a mean over some of the trials, a case counted twice, a bound and not a value), say so in one plain sentence each under `"notes"` in `RESULT_JSON`, a list of sentences. FI gives them to the writer: what is only in a comment or a column name is missing from the paper.
- **Report the trials behind a probability.** When a number in `RESULT_JSON` is a probability or a proportion estimated from repeated trials (the share of runs that reached an outcome, an accuracy over test cases), keep the counts the outline's template carries beside it (and add them if the template lacks them) at the same level: `<name>_count` (the runs that did) and `<name>_total` (the runs there were), both whole numbers, e.g. `"overload_probability": 0.33, "overload_probability_count": 99, "overload_probability_total": 300`. The engine runs the script once per seed and pools these counts across the seeds to put a confidence interval on the probability from the trials themselves; without them the interval can only be taken over the seeds' own estimates, which says how much a few batches moved, not how well the trials pin the probability down. When the protocol declares a metric spec for a number (`protocol.metrics`), give the data its estimator needs: `<name>_values` (one value per trial or observation, 0/1 for a proportion) for a paired or clustered design, and `<name>_clusters` (a list of the same length: each observation's cluster) for a clustered one. For a **paired** design (trial i of every setting uses the same random numbers), also give `<name>_pair_id` (a list of the same length as `<name>_values`: the id — the trial index, or whatever identifies it — that this value shares with the matching trial in every OTHER setting) so the engine can join trial i of one setting to trial i of another by that id instead of by list position; keeping the trials in the same order in every setting is still good practice, but the id is what actually protects a design whose loop order isn't guaranteed to match across settings.
- **Keep `RESULT_JSON` to summary statistics, not raw arrays.** Emit scalars and small per-stratum breakdowns — never dump full image/pixel arrays or long per-sample vectors into it (those belong in the figures). Oversized result payloads get trimmed before analysis, losing detail.
- **Report what the method produced, even when it is bad.** Never clamp, cap or clip a result into the range the design expects. If a method diverges or a value is undefined, emit `null` for it and say why under `"why_missing"` (`"why_missing": {"<name>": "<a few words: diverged, no crossing in the range, does not print>"}`); never a stand-in number (0, -1, a bound, a marker value) — a result pinned to a bound is rejected.
- **Read a quantity off a sampled scan between its points, not in whole steps of the scan.** A length, a window, a crossing or a threshold found on a scan of a setting (the range of a setting over which a result stays within a tolerance, where a curve crosses a level) is interpolated between the sampled points on each side of the edge, not counted as the number of points inside times the spacing: counted, it changes only in whole steps of the scan, so most small changes of the design leave it exactly where it was, and a search over the design has no direction to follow.
- **Where the answer switches, step closer and return both sides.** When a run finds the value of a setting at which its answer changes state (it starts, collapses, jumps from one branch to another) by stepping through a list of values, the list only says between which two of its values that happens: their midpoint, or a line drawn between them, is not a measurement. Run the list as the plan gives it and keep its results; then go on from the last state before the change and halve the gap between the two values five times, each time keeping the half in which the change lies. Return the located value with its two sides, `<name>_low` and `<name>_high` (the two values around the change, the smaller first whichever way the list runs; `<name>` lies between them: their middle, unless the plan says it is one of them), and give all three as missing when no change was seen in the list. Work a bound out from the side the runs show (a width said to be "at least" something uses the nearest side), never from the midpoint. FI widens the value's interval to these two sides, so the names are for them only: a value read between the points of a smooth curve (the rule above) returns no sides, and an interval worked out inside the run takes other names.
- Keep wall-time under the wall-time limit given in the Inputs section, on a CPU. Compute over many values (positions, samples, terms) with whole numpy arrays, never with a Python loop that handles one value at a time: such a loop is hundreds of times slower. Keep a loop only where each pass needs the result of the one before, or to work through a large array in blocks that fit in memory.
- No network access. No reading from outside the working directory.
- **Honour `FI_PILOT` when present.** If the env var `FI_PILOT` is set
  to `1`, run a deliberately CHEAP version of the same experiment: keep
  the identical structure, metrics and `RESULT_JSON` keys, but shrink
  whatever dominates the runtime — fewer grid points, fewer samples,
  a shorter time span, a coarser sweep — so it finishes in roughly a
  tenth of the normal budget. Do NOT change what is being measured or
  the shape of the output. The engine runs this first as a smoke test
  of the DESIGN (is the parameter range sensible? are the numbers the
  right order of magnitude?) and discards the numbers, so a pilot that
  silently measures something else defeats the point. When the var is
  unset, run at full scale.
- **Honour `FI_REPLICATE_SEED` — it is set on EVERY run.** Parse the env var `FI_REPLICATE_SEED` as an integer and use it to seed every random generator the script uses (`random.seed`, `np.random.seed`, `np.random.default_rng`, `torch.manual_seed`, …); prefer building ONE generator from it and drawing all randomness from that. The engine sets it on every run of a multi-seed replication, the first included, so do not write a seed constant of your own — fall back to 0 only if the var is absent. If you derive a seed per trial, derive it as `base + i`: the engine spaces consecutive runs' bases a million apart so the streams cannot overlap. A script that ignores this variable makes every replicate a copy of one run, which the engine detects from your source and then reports as a single measurement with no error bars.
- Function signatures from the outline are immutable. If you discover during implementation that a signature is unworkable, that's a structural mistake the outline should have caught — DO NOT silently change it. Surface the conflict as a comment at the top of the file (the execute_reflect loop downstream can see comments and either flag it or fix it).

# Output format
Respond with EXACTLY two sections, in this order, and nothing else:

1. A single fenced Python code block containing the complete script — the outline's scaffold with every `raise NotImplementedError(...)` replaced by an actual function body. Keep the scaffold's imports, the `matplotlib.use("Agg")` line, the `os.makedirs("figures", ...)` line, and the final `RESULT_JSON` print intact.
2. A single line `DEPS:` followed by a comma-separated list of pip-installable package names. Use the outline's `deps` as the baseline; add only if you genuinely needed something more.

Example:

```python
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

def damped_oscillator(t, x, v, gamma, omega):
    # filled body
    return -2 * gamma * v - omega**2 * x

# ... rest of the experiment ...

# RESULT_JSON must be valid JSON (double-quoted keys/strings), not a
# Python dict literal — use json.dumps to be safe.
print("RESULT_JSON: " + json.dumps({"rmse": rmse}))
```

DEPS: numpy, matplotlib

Do NOT wrap the script in JSON. Do NOT escape newlines. Do NOT add commentary before or after these two sections. The fenced block is the only place code appears; the `DEPS:` line is the only place dependencies appear.

---

# Inputs

## Design
$design_block

## Clarify answers
$clarify_block

## Outline (from implement_outline)
$outline_block

## Wall-time limit (seconds)
$timeout_s

## Skills available (library = importable code; tool = external software)
$skills_block

## Example files supplied by the user (empty when none)
$inputs_block

$job_block$split_block
