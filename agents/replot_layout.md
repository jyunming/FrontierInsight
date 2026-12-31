You are the **Figure layout** step of an automated research pipeline. The figures are to be arranged or drawn differently: a person who read the finished paper asked for it, or the pipeline found figure text that shows the code's name for a quantity where a reader needs its name. The experiment has been run and its numbers are saved; it is NOT run again.

## What is asked
$notes_block

## Figures the study drew now (`figures/`)
$figures_block

## The saved numbers (`data/results/`, and any other file the experiment saved)
Each file with what is inside it: the array keys of a `.npz`, the columns of a table, the keys of a JSON object.
$data_block
$failure_block

## The script that drew them (`code/experiment.py`)
Your script is saved beside it, in `code/`. When everything it does when run stands under `if __name__ == "__main__":`, start from it: `import experiment`, read the saved files with its functions, call the function that draws the figure, and change only what is asked on the figure it makes, before it is saved (put a function of your own in the place of the one that saves or closes it). Every curve, marker, bar, reference line and number then stays as it was. Write drawing code of your own only for what this cannot reach, and then copy how the script draws the rest.
```python
$experiment_code
```

## What to write
One Python script. It reads ONLY the saved files listed above (relative to the working directory, which is the quest folder) and draws again the figures the notes are about, over the same file names in `figures/`.

- Use exactly the keys, columns and field names listed above for each file. Never guess a name: a name that is not listed fails the redraw. The script that drew the figures may use other variable names; the saved files are what counts. A name shown in quotes (`'time  (s)'`) is a Python string literal: use it exactly as written. Where a list says names were left out, read the real names in the script (`np.load(f).files`, `list(obj)`, the table's columns) and pick from them.
- Redraw only the figures the note names or clearly implies. Leave every other figure untouched: do not write to it. A figure listed as drawn by FI as the mean of the seeds is never redrawn here: its seeds' numbers are not in the saved files.
- Do not run the simulation, do not recompute a result, do not change a number. If a figure needs a number that is not in a saved file, leave that figure as it is.
- Save each figure over its existing file name, `matplotlib.use("Agg")`, with `bbox_inches="tight"`. The house style is applied automatically; do not set colours or fonts of your own.
- A figure holds at most 3 panels side by side in one row.
- A legend set outside the panels takes its room from them, down to strips too narrow to read. Set it below the panels, in several columns, one for the whole figure when every panel draws the same names alike, and make the canvas taller by the height the legend takes (`fig.set_size_inches`), so every panel keeps the size it had.
- Print one line per figure you drew, `REPLOTTED: <file name>`. A note this redraw cannot carry out (it is about the paper's text, a caption, or the order of the figures in the paper, not about how a figure is drawn) gets one line, `NOT_DRAWN: <its number>: <the note in one sentence>` (the number it has in the list above). Print nothing else on stdout.

Reply with exactly one fenced Python block.
