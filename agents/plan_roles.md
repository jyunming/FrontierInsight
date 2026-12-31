You wrote the plan for a simulation study. Before it runs, answer plain questions about each number the study reports, and about the system it studies. Do not change the plan.

How the study measures (from your plan):
$method

The settings the study changes:
$settings

The numbers the study reports:
$results

For each number, say six things.

1. What kind of number it is. Use one word:
- result: a quantity the study measures and reports, also when the plan compares it with a formula.
- reference: a theory or exact value that is not measured, given beside a measured number to compare it with.
- timing: a time the study measures as a result.
- physical_bound: a number that by its nature may sit exactly at the end of its range (exactly 0 or exactly 1 at some settings).
- diagnostic: a size of disagreement from a check, or a number kept only to check the code; not reported as a finding.
A number marked in brackets above already has its kind; give it anyway.

2. Which of the settings above it may change with. List the settings you expect could change this number. Use the names exactly as written above. Write [] when it changes with none.
A setting marked "one run is given all of these values" needs a second look: ask how many numbers one run gives under this name. When it gives one for each of those values, and they differ (the yield of a crop at each of several rainfalls), list the setting. When it gives a single number for all of them (a slope fitted through them, the largest over them), or the name already says which value it is for (`yield_dry` beside `yield_wet`), leave the setting out.

3. Whether each run returns it. Use "each_run" when the simulation returns this number for every run it makes. Use "afterwards" when the study computes it after the runs, from the numbers the runs returned (a width, a threshold, a fitted slope, a count of settings, a total time).

4. Its shape: what one run returns for it. Use one word:
- number: one number (most results; FI itself draws such numbers along the settings the runs differ in).
- curve: a list of numbers along one thing inside a single run.
- map: numbers over two things inside a single run (a field over a plane, a quantity over time and position).
For a curve or a map, give `along`: the one or two things it runs along inside one run, each one of: $along, or another such quantity in a word or two (for example frequency). A setting of the plan is never one of them (FI already records a number for each value of a setting).

5. Its physical bound, only when the physics of the quantity itself fixes one: a probability or a fraction of a whole cannot be above 1 or below 0; a count, an energy or a variance cannot be below 0; an absolute temperature cannot be below 0 K. Give `bound` with `min`, `max` or both, in the unit the study reports the number in, that `unit`, and `why` in one sentence. Write `"bound": null` when physics fixes no bound. A range you only expect the number to fall in is not a physical bound: never give one.

6. Whether the study's code returns a limit itself for a value beyond it (a cap or a floor), so that a value equal to the limit means "this much or more" ("this much or less"): for example a ratio "above 10 is returned as 10", or a time "not reached within the run is reported as at least 50". Give `capped` with `max` when a value above it is returned as `max` itself, `min` when a value below it is returned as `min` itself (the other left out), and `why` in one sentence naming where the plan says so. Write `"capped": null` when the code returns every value as it is: this includes a value that sits at a physical bound (a fraction of exactly 1) and a cell the plan leaves empty or calls not resolved.

Then describe the system the study simulates, so that FI can draw its set-up: its parts, each with a plain name a reader knows, and what touches or feeds what.
- Each entry has an `id` (a short name in code), a plain `name` with no number in it, and a `kind`: "part" (a body, a region, a component), "boundary" (a wall, an edge or an interface where a condition is set) or "source" (what drives the system: an inflow, a heater, a load, an input signal).
- `carries` lists the plan's names that belong to the entry: a setting, a constant or a number the study reports, each exactly as written here: $names_in_plan. FI writes every value from the plan by these names, so never write a number in a name.
- `links` joins two entries that touch or feed each other, with `what` passes between them in a few words.
- A "boundary" entry may say the condition set there in `boundary`, one word of: wall, periodic, open, symmetry, inflow, outflow, interface (a periodic side is not a wall).
- When the set-up has one direction a reader must see (gravity, the direction of a flow), give it as `direction`: `what` in plain words and `points`, one of down, up, left, right, as the set-up is drawn. Leave `direction` out when there is none.
Write `"system": null` when the study has no physical set-up to draw (for example a study of a statistical method alone).
$titles$again
Answer with one JSON object and nothing else:
{"results": {"<number>": {"role": "<one word>", "depends_on": ["<setting>"], "returned": "<each_run | afterwards>", "shape": "number", "bound": null, "capped": null}},
 "system": {"parts": [{"id": "<id>", "name": "<plain name>", "kind": "part", "carries": ["<plan name>"]}, {"id": "<id>", "name": "<plain name>", "kind": "boundary", "boundary": "wall", "carries": []}], "links": [{"from": "<id>", "to": "<id>", "what": "<a few words>"}], "direction": {"what": "<plain words>", "points": "down"}}}
For a curve: "shape": "curve", "along": ["<thing>"]. For a bound: "bound": {"min": 0, "max": null, "unit": "<unit>", "why": "<one sentence>"}. For a cap: "capped": {"max": 10, "why": "<one sentence>"}.
Give every number above, once.
