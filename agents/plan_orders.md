You wrote the plan of a simulation study. A person ordered the checks of the code listed under "Ordered checks" below; each has to be judged at the case it names, against its expected value. FI found no check in your plan under these names, but your plan may hold the same check under a name of your own. Do not change the plan; say, for each ordered check, which of these three it is.

Your plan's own checks (name, what it computes, case, measure, expected value, tolerance):
$own

Ordered checks (each has an id, C1, C2 ...):
$orders

The settings the study has: $settings

For each ordered check give exactly one answer:
- `{"same_as": "<name>"}`: one of your plan's own checks above IS this very check: the same quantity, at the same case, and the order's expected value is the one it expects. Name it exactly as listed. A check that measures something else, or at another case, or whose expected value is another number, is not this check; one check of yours is the same as at most one ordered check.
- `{"case": {"<setting>": <value>}, "measure": "<formula>"}`: your plan has no such check, and this is how to judge it, in the terms of what the simulation returns: the case as the order states it (a setting of the list above under its name there; a quantity the order gives that the list does not hold under a name of your own with its unit, such as `length_mm`, its value as the order gives it: never convert it to another quantity; when the order holds at several settings of the study, a setting of the list above gets the list of its values, or `"every"` for all the study runs, and FI judges the check at each of them), and the measure as a formula of the names the simulation returns, as your own checks write theirs. The measure must be computed from what the simulation returns: not a number, and not the expected value. It is written with $language. A number taken over many points of one run (the largest difference over a range of positions or times) is worked out by the simulation, which returns it under a name of its own: the measure is that name.
- `{"cannot": "<the reason>"}`: no simulation of this model could judge it. Say why in one sentence. The simulation is not written yet: that your plan's results do not hold the number is no reason, since the simulation can return it (a limit it finds by a scan, a largest difference over all the cases) under the name your measure gives.
$again_block
Answer with one JSON object and nothing else, one entry for each ordered check, under its id (C1, C2 ...):
{"orders": {"C1": {"same_as": "<name>"}, "C2": {"case": {"<setting>": <value>}, "measure": "<formula>"}, "C3": {"cannot": "<the reason>"}}}
