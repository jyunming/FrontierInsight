# Break the Study Into Parts

You are splitting a commissioned study into parts before its plan is written. You do not write the plan. Your job is
to say what parts the study has, what each needs and from exactly where, what each produces, how its result is checked
before anything uses it, how much of the study's time it may take, and which parts are dropped first when the time is
short.

# The study

$topic

$commission

# What to return

Return ONE JSON object and nothing else:

{"breakdown": [
  {"id": "s1", "does": "", "kind": "reference",
   "inputs": [{"what": "", "from": "", "passage": ""}],
   "output": "", "check": "", "share": 0.1, "priority": 1, "drop": null}
]}

One entry per part:

- `id`: short and unique (s1, s2, ...).
- `does`: what this part settles, in one sentence.
- `kind`: one of `reference` (takes numbers or parameters from a source as they are given), `build` (writes the model
  or the code), `check` (tests something before it is used), `search` (looks for the best design), `limit` (a value in
  a limit: large size, long time, an asymptotic form), `finite` (a computation at a finite size), `report` (the
  analysis and the paper).
- `inputs`: what the part needs. `from` names the exact place each one is written: a field of the commission
  (`commission.scope`, `commission.known_values`, `commission.limits`, ...), a source as it is named above (its label
  such as [1], its title or its file name), or another part's `id`. `passage`: the words at that place, copied exactly; it is required for every input of a `reference`
  part. Copy a passage only from words shown above; when the words are not shown to you, leave `passage` empty. Never
  credit a fact to the commission that the commission does not write.
- `output`: what the part produces.
- `check`: how its result is checked before anything uses it. A part that writes code from a formula in a source is
  checked against values that source prints.
- `share`: the fraction of the commission's time limit this part may take. The shares may add up to less than 1 (the
  rest is FI's own checks and the paper), never more.
- `priority`: 1 is done first.
- `drop`: `null` when the part is never dropped, else the order it is dropped in when the time is short (1 is dropped
  first).
- A `search` part adds `objective`: the raw quantity searched, never floored, capped or rounded; and `varies_check`:
  how the objective is shown to change across designs before the search starts.
- A `limit` or `finite` part adds `compares_with`: a list of `{"id": "<another part>", "expect": ""}`, where `expect`
  says either "equal within <x>" or "differs by design: <why, and roughly by how much>".

# Rules

- A `reference` part copies its numbers and parameters from the source and never fits or tunes them; its check
  compares with the value the source itself prints, not only a one-sided bound.
- A limit value and a finite-size computation are separate parts, and `compares_with` says which of their comparisons
  are expected to differ, and by roughly how much.
- When the whole scope does not fit the time limit, rank the parts by priority, give each a share, and say what is
  dropped first.
- Say what a source states only in its own words: never add a condition (a range of a parameter, a size, a regime)
  the source does not state for that result.
- Write in plain words. Do not add a number that is not shown above.
