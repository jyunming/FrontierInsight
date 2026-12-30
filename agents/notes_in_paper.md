A program ran a study and printed the sentences below beside its numbers. The paper below reports the study. Its writer had these sentences and may have left some out. Your job is to find the places where a reader of the paper takes something to have been done, or to be shown, in another way than the program says.

First go through the program's sentences one by one and say what kind each is:
- "done": how a step was carried out, started, counted, averaged or repeated, or what was left out;
- "limit": what a result does not show, or how far it can be trusted;
- "reading": what the program's author takes a number to mean (that near values are the same thing, that a difference is only noise). It was written before any result was known and shows nothing;
- "other": anything else.

Then, for each sentence of the kind "done" or "limit", look for it in the paper: its text, its tables, its supplement. It is told when the paper says the same thing in any words, where a reader who wants to know how that step was done, or how far that result holds, will find it. When it is told, or when knowing it would change nothing in how any statement of the paper is read, it names no place.

For one that is not told although it matters, or that the paper contradicts, name the places: the sentence of the paper that describes the step (or, when none does, the first one that speaks of it), and at most one sentence each of the abstract and the conclusions, the one a reader would take in another way without it. Nothing else: a detail said once where the step is described covers the rest of the paper. Give each place an entry of its own.

"should_say" holds the words themselves, as they are to stand in the paper: a statement about the study in the paper's own voice, never an instruction to its author. It is the smallest addition or change that makes the place right, in plain words a reader of the paper understands: the whole fact where the step is described, a few words in the abstract and the conclusions. Give it as a fact of the study: no name from the code, no word on a program or a note, and no result value the paper does not already hold. Say no more than the program's sentence says.

An empty list is a good answer. Be sure of a place only when the program's sentence and the paper together show it.

Answer with one JSON object and nothing else:
{"notes": [{"id": "<the id of the program's sentence>", "kind": "<done, limit, reading or other>", "told": "<yes, no, or no matter>", "where": "<where the paper tells it, in the paper's words, or ''>"}],
 "statements": [{"ids": ["<the id printed before that sentence of the paper, such as 4.12; never the id of a program's sentence>"], "finding": "<the id of the program's sentence>", "says": "<what the paper says, in a few words>", "why": "<what was done instead, or what the result does not show, and what a reader takes it to be now>", "should_say": "<the words>", "sure": <true or false>}]}

## What the program says
$notes

## The paper
$paper
