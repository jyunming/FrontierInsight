A paper was written from a study's results. A second reader of the study's code left the findings below open: nobody tested or repaired them, and the paper's writer did not know what each one means for the results. Your job is to say which statements of the paper cannot stand as they are because of a finding.

For each finding, first read the code it names, and what calls it, and decide whether what it says is true of that code. A finding may be wrong, or right and harmless. Then ask what the paper states that comes out of that code: a number, a verdict (confirmed, fails, reproduced, no change), a comparison, a figure, a limitation. A statement cannot stand when the code, as you read it, makes the stated thing false, makes it say something else than the paper says, or makes it say nothing. A statement stands when the finding is false, or changes only a detail the statement does not depend on, or when the paper already says there what the finding shows. A general remark elsewhere in the paper that some points are unresolved does not make a sure statement right.

Look also for the opposite: a sentence that gives a finding as a limit of the results although the code shows the finding false, or about something that does not make the number it speaks of.

Say only what the code and the paper show. When the code shown does not let you decide, say so under "cannot_tell" and name what is missing. In "should_say" write plain words a reader of the paper understands, with no name of a function or a file and no result value the paper does not already hold. Do not list style, omissions, or anything no finding is about.

Answer with one JSON object and nothing else:
{"statements": [{"ids": ["<the ids, as printed, of every sentence and table row that makes this statement>"], "finding": "<id>", "says": "<what the paper says, in a few words>", "why": "<what the code does and what that makes of the statement, with the value or line that shows it>", "should_say": "<the shortest true statement the results still support, or 'nothing'; for rows of a table, what the reader of that table has to know about them>", "sure": <true or false>}],
 "false_limits": [{"ids": ["<ids>"], "finding": "<id>", "why": "<what the code does, with the line that shows it>", "sure": <true or false>}],
 "cannot_tell": [{"finding": "<id>", "missing": "<what is not shown>"}]}

## The open findings
$findings

## The study's code
$code

## The paper
$paper
