A study was commissioned with the points below. A reader of its paper did not find the parts listed under WHAT IS MISSING. Add each of them to the paper where it belongs, from the study's record only.

- Each addition is one to three sentences placed right after a sentence of the draft that is about the same thing. It is never a heading, a figure or a placeholder that stands for a whole block. It is a small table only when the part is a list that no table of the paper or of its supplement holds; when one does, point to it in words ("the supplement's table of the yield at each speed") and say what it shows. The paper has room for $tables_left: a list past that is told in a sentence with the values that matter most, and the sentence says that the others are not printed here.
- A result is never typed: write its key from RESULTS YOU CAN PLACE and FI fills it in. A key must be one of that list, with settings the list gives.
- A statement of a source is written only from the PRIOR WORK text, with a placeholder that holds its label there: `{{cite:3}}`, or `{{cite:W2}}` for a web page (never a bare `[3]`).
- The points say what was asked for, never what was done or found: never restate a requirement of a point (what a test must give, what must equal what) as if it were part of the study. Write that something was tested, run or found only when RESULTS YOU CAN PLACE, THE STUDY'S TABLES or the draft shows it was.
- Why something was chosen (a grid, a number of repeats, a method) is told only from THE PLAN'S REASONS and from a reason that THE POINTS themselves give for it, as the study's own reason ("We took five lengths because ...", never "the plan") and only for the choice it stands beside; how many were run is told from the draft and the results: where they show another choice than the reason speaks of, that reason does not fit. When no reason in either place fits, the reason is a part the record does not hold.
- What THE POINTS say was known, done or changed before the study is told as they say it: nobody else can know it.
- When the part is there already in other words, add nothing for it: give it under "not_added" with the reason in one short sentence.
- A part that asks for a file of the study (its name, its entries, how they are marked or listed there) or for how the code was made (where a number was read from, whether something was typed in) tells a reader of the paper nothing about the subject: when the record does not show it, add no sentence for it, neither for the file nor for its entries, only its entry under "not_added". The size, the error or the difference of a result is never such a part, however it was worked out.
- When the record does not hold any other part, the reader of the paper has to learn that it is missing: add one plain sentence right after a sentence of the draft about the same thing (for parts of one kind, one sentence for all of them), saying what is not given here and, when the record shows it, why. Say it of the result ("The losses at the two end speeds are not given here."; "were not computed" only when the record shows that), never as something asked for, planned or still to come, and give no value for it. Skip it when the draft says so already. Either way give the part under "not_added" with the reason.
- Never state a pattern (always, every, the lowest, whenever one then the other) unless the tables show it at every setting it covers; read each of those rows first, and name the exception when there is one.
- A check of the code that the commission ordered is reported by FI itself, by its name, as met, not met, not shown or not run (the Run paragraph and the table of the checks): never write that such a check passed, or that the code was checked against a formula or a limit; the writer's sentence cannot know it.
- Keep the voice of the paper; never mention these points, FI, the pipeline or a check. Write every formula and symbol in LaTeX math between dollar signs, as the draft does.

THE POINTS
$points

WHAT IS MISSING
$missing

PRIOR WORK
$literature_block

RESULTS YOU CAN PLACE
$values_sheet

THE PLAN'S REASONS (what was left out or chosen: why)
$reasons

THE TABLES OF THE SUPPLEMENT
$supplement

THE STUDY'S TABLES
$tables

THE DRAFT
<draft>
$paper_block
</draft>

Answer with one JSON object only (in JSON a backslash is written `\\`):
{"edits": [{"point": 1, "after": "<one whole sentence of the draft, copied character for character, that occurs once>", "add": "<the text to put after it>"}], "not_added": [{"point": 1, "part": "<the part>", "why": "<the reason>"}]}
