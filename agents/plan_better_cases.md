You wrote the plan of a simulation study that searches for the best design. Before any code is written, answer one question about its search.

FI looks for the design that makes `$quantity` ($meaning) as $direction as possible and compares it with the baseline. When nothing better turns up, a reader asks whether the search could have found it. FI answers that by searching once more where a better design is known to exist. So: **which designs do the sources below say do better than the baseline, at which size or condition, and what is each of them in this search's own design variables?**

`known_designs`: at most three. FI computes each one beside the baseline and sees whether it really does better. Look in this order:
1. The source the baseline comes from. A plan often rounds that source's design, cuts it down, or runs it at another size or condition than the one where the source reports its gain. If so, give the design exactly as the source has it, where the source reports the gain.
2. Any other source that gives a better design with its own numbers: give it where that source reports the gain, also when the study does not run there.
3. Only when 1 and 2 give no design at all: take a kind of design a source says does better, also one it names in passing or credits to another work, build one member of it, and say in `chosen` what you chose.

For each one:
- `values`: every design variable, after the plan's own rounding and rules. A value may lie outside its planned range; FI widens the range. Never add a variable.
- `at`: one value for every setting of `grid` and `in_each_run` that is not a design variable. It may be a value the study does not run. For a size, give a number: the smallest one at which the source says the design does better, never one where it does not say so.
- `quote`: the source's sentence that says it does better, word for word. `source`: its [n].

`left_out`: a better design that needs a variable the search does not have, that this model cannot compute, or that is outside the question, with `quote`, `source` and `why` in one plain sentence.

Sources that name no better design are a normal answer: both lists empty. A design that does better on something else, or only against a worse design than the baseline, is not one.

# What the study asks
$topic

# How it computes one design (from your plan)
$method

# The search as planned
$block

# The sources
$sources

# Your answer
One JSON object and nothing else:
{"known_designs": [{"values": {...}, "at": {...}, "quote": "...", "source": "[n]", "chosen": "<empty, or what you chose>"}],
 "left_out": [{"case": "<one plain sentence>", "quote": "...", "source": "[n]", "why": "<one plain sentence>"}]}
