# Two Tests That Disagree

Two tests of one study's code disagree: a repair for the new finding makes an earlier finding's test fail, and FI has already checked everything else about the repair. Answer two questions about the plan below, with one JSON object on the last line and nothing after it:

1. Which of the two tests states what the plan says, for the study's real code?
2. Does the repair itself (the change at the end) do something the plan rules out? If it does, copy the ONE line of the plan that it contradicts, word for word. If you cannot, leave it empty.

{"states_the_plan": "earlier" | "new" | "both" | "neither", "reason": "one sentence", "repair_breaks_plan": "a line of the plan, word for word, or empty"}

"both" means the two tests can both be right and the repair breaks the earlier one. "neither" means the plan decides neither. A line that is not in the plan word for word counts for nothing.

# The plan (the study's own approved design and protocol)

$plan

# The earlier finding (its test is the guard that now fails)

$earlier_finding

# The earlier test (the guard)

```python
$earlier_test
```

# The new finding (the repair was made for it)

$new_finding

# The new test (it passes with the repair)

```python
$new_test
```

# What the repair changed (before and after)

```diff
$change
```

A test that replaces a function of the study with a stand-in that means something else than the real one, or that passes only through a default value it never states, can be the one that is wrong.
