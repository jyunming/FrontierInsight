You wrote the plan for a simulation study that searches for the best design. Before it runs, answer one question about each of these settings: $names. Do not change the plan.

FI runs the search. For $scan it looks for ONE design ($variables) that makes `$objective` ($meaning) as $direction as possible. As the plan stands, the values of these settings do not each get a search of their own:
$settings

What the study asks:
$question

What it reports:
$results

How it measures (from your plan):
$method

Settings to answer about: $names (no other). For each, say which of these the study needs:
- "each": the study wants the best design at each value of the setting (the best found at one value is reported for that value, and another value may have another best design). FI then searches once for each value.
- "together": one and the same design has to serve all the values (the objective combines them: the worst case, the sum, the range they share), or the values are only several ways of computing one number, or repeats of it (restarts, seeds), even when their spread is reported.
- "one": the best design is wanted at the one value the search is made at; the other values are there only to see how the starting design changes with the setting.

Answer with one JSON object and nothing else, with exactly these entries:
$entries
