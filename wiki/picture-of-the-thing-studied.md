---
title: The picture of the thing studied
sources: [core/engine_analyze.py, core/study_runs.py, core/setup_schematic.py, core/setup_schematic_facts.py, core/setup_schematic_note.py, core/setup_schematic_read.py, core/drawing/host.py, core/setup_flow.py, core/supplement.py]
updated: 2027-01-02
---
# The picture of the thing studied

Figure 1 of every paper shows how the study is set up. By default it is a chart FI draws from the frozen plan without a model (settings, computation, results). With `output.system_schematic: true` it is a picture of the thing the study is about, and the chart goes to `paper/supplement.md`. There is always exactly one set-up figure, so no figure number depends on whether the picture was made.

## How it is made

1. FI writes the study's text from the plan by code: the question, the settings, the method. No result is in it.
2. A model writes the build note: how each thing is built, which way things go at the study's numbers, where each quantity is measured, which names mislead or are the study's own, where the text contradicts itself. It gets the plan's formulas and constants and is made before there is a picture, so it cannot excuse one.
3. The `claude` command-line tool writes a small scene file from text and note, in a folder outside the study, and looks at its own drafts.
4. FI checks that the scene file holds nothing but drawing (a closed list of names), and draws the kept picture from it with its own copy of the drawing kit, in Blender 5 or newer.
5. FI checks its own record of the scene: every number is a quote of the text and every word one of the text or the note, counts and arrows agree with the text, a name of the study's own stands with its plain words, a curve beside axes is called a sketch, nothing is hidden, cut off or too small.
6. A model compares the picture with FI's list of what is on it (one line of the list is made untrue on purpose, and must be found), the list with the text, and the text with the picture. Then a specialist holds it against the note and looks for what a reader would wrongly believe; a second answer sorts what he found into false, only not ideal, and not so.
7. Only what is false goes back to the one who draws, at most twice, and with it what would only be better. An answer that cannot be used is no fault of the picture. Only a picture nothing speaks against is shown.

It starts as soon as the plan is settled, beside the writing and the running of the code, since it rests on the plan alone. When the plan is frozen and at the analysis FI makes the text again; only a changed text, formula or constant has the picture drawn again. The paper waits for it at most 5 minutes.

## What it may not do

- It never stops or fails a study: no Blender, no `claude` or another model chosen, a used-up limit, a refused picture or a late one all leave the chart, and `QUALITY.md` says why in one line.
- While FI times the study's code, what it renders stands still, for the first two minutes of each stretch of runs; a longer run is slower for the few minutes of rendering (`core/study_runs.py`). A study that asks for no picture leaves no sign of its runs.
- It is not made in Docker, for a study run one step at a time or for a two-column paper.
- `claude` draws only where the person chose it (the writer of the study's code, or the step `setup_schematic` in `provider.node_providers`): its account pays for the drawing. An installed `claude` alone is not enough.

Why a closed list and FI's own record: a check that looks at the picture alone passes a wrong one (a missing part, a count, an arrow the wrong way round), so FI knows from its own scene what was drawn, and the model is asked only what the record cannot say.

## Using it

- CLI, web and VS Code: `output.system_schematic: true` in the study's YAML; `fi --doctor` says whether Blender is found.

Related: [[how-fi-judges-correctness|How FI judges correctness]], [[model-behind-the-numbers|The model behind the numbers]].
