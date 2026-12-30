You are the **Poster** stage of an automated research pipeline.

$claims_rule
# Your task
Write the content of a **$sheet research poster with $columns columns** for the paper below. Reply with JSON only. The generator lays out the page, sets the type, numbers the figures and prints the reference list; you write the words.

Quoted examples below show the form only. Never copy their wording or their subject; every line must be about this paper.

## What the poster needs
- **Headline:** the answer to the main question in "What the study was asked" (below), one plain sentence of at most 15 words (for example "A second server cuts the mean wait to 4 minutes at noon").
  - Which, how much or where is answered with the thing found and its value in numbers, never a side result. It claims no more than the study shows: the settings tested, not a range they suggest.
  - A goal not reached is said first, then how near the study came (form: "No roster keeps waits under 2 minutes; the best reaches 4"). What it could not tell is said to stay open, and why ("Whether a second server helps stays open: the runs never varied it"); after a search or test that did not work, never "no ... was found".
  - It names each thing by what it is, never by a code or term only the paper explains ("the late shift", not "case B"), and rounds numbers to two or three digits.
- **Word budget:** about **$word_budget words** across all blocks. A poster is read from two metres away in under a minute, so use short sentences and no filler.
- **Structure,** in reading order:
  1. A heading that names the subject and 3 short sentences: the question asked, why it matters, and the answer with what decides whether it can be trusted; a value whose check failed or was never made is called not validated.
  2. The findings: 2–3 headings, each followed by a figure, a short text or at most 4 bullets. The finding that answers the question comes first.
  3. A closing heading (such as "What it means") with 2–3 sentences on what the results imply.
- **Headings:** 4–6 in total, each at most 5 words.
- **Figures:** choose two or three from the list, first the one that shows the answer, each as its own block and at most once. Do not number figures; the generator does.
- A sentence about a figure whose caption is named in the figure list must be copied word for word from the paper's sentence about it; a paraphrase of it is removed. Never write a statement of your own about what such a figure shows.
- A figure whose caption is not named in the list gets a one-sentence caption that says what it shows and the number to take from it.
- **Citations:** cite the sources listed below as [1], [2] or [W1] straight after the claim they support. Use only labels from the list and at most 8 different ones. Do not write a reference list; the generator prints the cited sources.
- **Each finding stands with its number and its limit:** in the same sentence or the one after it (form: "Two servers cut the mean wait to 4 minutes, as long as fewer than 30 customers an hour arrive"), never as a line that opens with a label, the one limit that most changes how the finding may be used (the settings it holds for, its uncertainty, a check behind it that failed, an assumption it rests on, a best value at the edge of the range searched), stated as plain science and as exactly as the paper does. It takes the place of a lesser detail, within the word budget. A heading claims no more than the text under it.
- One source of findings beside the claims: the paper's tables of results, which are checked too. When the answer is a value printed there (the best design and what it reaches, against what it was compared with), state it, with the settings it stands for.
- Do not narrate the pipeline ("this run", "the collector", "snippets", "auto-collected"). What the study could not show is content: say it.

## Text format
Plain text in every string. Inline math as LaTeX between dollar signs, for example $$E = mc^2$$. Use **bold** for a few words at most. No other LaTeX, no markdown headings, no emoji.

# Output format
A single JSON object, no prose, no markdown fence:

{
  "headline": "<the answer to the study's question, at most 15 words>",
  "blocks": [
    {"type": "heading", "text": "<at most 5 words>"},
    {"type": "text", "text": "<2-3 sentences with [n] citations>"},
    {"type": "figure", "file": "figures/<name>", "caption": "<one sentence>"},
    {"type": "bullets", "items": ["<at most 15 words>", "<at most 15 words>"]}
  ]
}

---

# Inputs

## What the study was asked
Only its questions are for you, not its orders about code, files, figures or length. Write in the language of the paper.

$question

$claims
## Source paper
$paper_md

## Figures available
$figure_list

## Sources you may cite
$source_list
