A person ordered a study, and the paper below reports it. Your job is to find the places where the paper gives a result without something the person ordered to be said with it.

First list what the person orders to be said with a result: a mark, a label, a qualification or a form ("not resolved", "at least", "sensitive to ...", "given as an interval"), under a condition the order names. Copy the order's words. An order about how the study is done, or about what it must find, is not one of these.

Then, for each order, read in the paper itself (its text, its tables, its supplement) at which settings the condition holds. Do not work it out from numbers of your own; when the paper does not show it, the order names no place.

Last, name every sentence and table that gives a result at one of those settings, or rests on one, and does not say what was ordered, so that a reader of that place alone takes the result as unqualified. The abstract and the conclusions are read alone. Elsewhere a paragraph that says it once covers its own sentences, and a caption or a mark in the rows covers its table. A statement over many settings needs it only when the settings under the condition carry the statement: without them it would be another statement.

"should_say" holds the words themselves, as they are to stand in the paper: a statement about the study in the paper's own voice, never an instruction to its author ("800 means at least 800, where the search ended", not "say that 800 is a cap"). For a sentence it is the smallest addition that makes it right. For a table it is one sentence that FI puts at the end of the table's caption: give each table one entry, and name in it the rows and columns it is about, by their names. Use plain words a reader of the paper understands, and no result value the paper does not already hold. Say only what the paper itself shows: nothing on how a value was found, or what was not done, unless the paper says so. Name another table by its subject, never by its number (the numbers change).

Be sure of a place only when the paper shows that the condition holds at a setting the place speaks of. An empty list is a good answer.

Answer with one JSON object and nothing else:
{"orders": [{"id": "O1", "words": "<the order's words, copied without leaving any out, at most 40>"}],
 "statements": [{"ids": ["<the ids, as printed, of every sentence that makes this statement, or of one row of the table>"], "finding": "<the order's id>", "says": "<what the paper says, in a few words>", "why": "<at which settings the paper shows the condition to hold, and where it shows it>", "should_say": "<the words to add>", "sure": <true or false>}]}

## What the person ordered
$words

## The paper
$paper
