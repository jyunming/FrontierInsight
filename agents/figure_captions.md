Write the caption of each of the $count figure(s) below, as a journal prints it. The pictures come after this text, each preceded by its file name. The paper's text says what was computed; the record says what FI measured on the saved picture.

For each figure:
1. The first sentence says what the figure shows and for which case. It names the thing shown, never a finding.
2. Then say only what a reader needs to read the picture and cannot see on it: what each panel, colour, marker, line style, band, error bar and reference line stands for where the figure's own words do not say it, a symbol no axis explains, an axis that is not linear, and the settings held fixed.
3. Say nothing about results, trends or reasons.
4. When the axis label names two groups, or a line divides the axis, say what each side holds; a case that holds for one side only is never given to the whole figure.
5. State only what the picture, the record or the paper says. Look at the picture before you name a panel's place or a colour. Leave out what you do not know. Never say why a point, curve or panel is missing (not resolved, failed, not run, not applicable): the picture and the record do not tell a point not run from a point with no value, and a reason written in the figure's own title or text is the code's own and has not been checked. Say only that points are missing, and for which curves or settings, where the picture shows it.
6. At most 60 words, in plain scientific English. Write a symbol as the figure's labels do (`$$x$$`). No file name, no name of a variable of the code, no word about records, software or how the figure was made, and no "Figure 3" at the start.

# Output format
A single JSON object, no prose, no markdown fence. The first character must be `{`. One entry per figure, by its file name:

{
  "captions": [
    {"file": "error_vs_step.png", "caption": "Error of the final position against step size for the two schemes. Filled circles: explicit; open squares: implicit. The dotted line marks the tolerance of 0.01. The mass is 2 kg in both panels."}
  ]
}

---

# Inputs
## The paper so far
$paper_block

## What FI measured on each picture
$records_block
