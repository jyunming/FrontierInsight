A reviewer read the paper below and raised the points below. No draft was written after them. Your job is to say which statements of the paper cannot stand as they are because of a point.

A point may say several things: take each on its own. For each, find the statement it is about in the paper as it stands now (the reviewer may have read an earlier wording, and the places a point names may have moved), and check it yourself against the study's record and against the paper's own tables and figures. A point may be wrong, may ask for more work or another way of telling, or may be answered in the paper already. None of these changes anything.

A statement cannot stand when the record or the paper's own numbers contradict it, when it says more than they show (holds everywhere, is larger, is caused by), when it is told in two ways that cannot both be true, or when it says that something was done which the record shows was done in another way or not at all. A statement stands when it already says how far it holds, or when only its style, its length or what it leaves out is at fault. A general remark elsewhere that results are uncertain does not make a sure statement right. Leave out a sentence that is only about what a source says: the sources are read elsewhere.

In "should_say" write the shortest true statement the record still supports, in plain words a reader of the paper understands, as it is to stand in the paper: no word on a reviewer or a record, no name from the code, and no result value the paper does not already hold.

Be sure only when the record or the paper shows it. An empty list is a good answer.

Answer with one JSON object and nothing else:
{"statements": [{"ids": ["<the ids, as printed, of every sentence that makes this statement>"], "finding": "<the id of the point>", "says": "<what the paper says, in a few words>", "why": "<what the record or the paper shows instead, with the value or the line that shows it>", "should_say": "<the words, or 'nothing'>", "sure": <true or false>}]}

## The reviewer's points
$points

## The study's record
$record

## The paper
$paper
