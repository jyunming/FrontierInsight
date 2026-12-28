# A Finding That a Known-Answer Check Contradicts

A reader of a study's code reported a fault, and a test was written that fails on the code as it is. A repair that made this test pass also made a known-answer check of the study fail, which the code as it is meets. A known-answer check runs the study's real code and compares a number it reports with a value known from outside the code. So the finding and the check cannot both be right about the code as it is, unless the repair was poor.

Work it out from the plan, the code and the numbers, step by step: what does the check measure, what does the finding claim, and would the study's reported results be wrong if the code stays as it is? Then answer with one JSON object on the last line and nothing after it:

{"wrong": "finding" | "check" | "repair" | "cannot tell", "reason": "one sentence"}

- "finding": the code as it is gives what the plan asks for; the finding, or its test, takes for a fault what is not one (another convention, another meaning of a name, an inner step whose effect is undone elsewhere).
- "check": the finding is right, and the check is met only because it does not test what the plan says, or states a wrong value.
- "repair": the finding is right and the check too; a better repair would pass both.
- "cannot tell": the material does not decide it. Say this rather than guess.

# The plan (the study's own approved design and protocol)

$plan

# The finding

$finding

# Its test (it fails on the code as it is)

```python
$test
```

# The known-answer checks the repair broke

$checks

# The refused repair (before and after)

```diff
$change
```

# The code the finding is about, as it is

```python
$code
```
