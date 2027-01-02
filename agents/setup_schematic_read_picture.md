You are given the text of a study, a picture made for it, and a numbered list of what the picture shows. Some lines of the list may be wrong.

For every number answer in `lines`:
`seen`: does the picture really show it as the line says? "yes" or "no".
`why`: a few words, only when `seen` is "no" or `words` is "none".
`against`: the exact words of the text that speak against this line or against what the picture shows there. Leave it out when there are none. Silence of the text is not against.
For the numbers marked * also `words`: the exact words of the text that say this, copied; "none" when the text does not say it; "drawing" when the words in the line speak only about the way the picture is drawn (that something is an example, that fewer are drawn than there are, what a panel shows) and claim nothing about the thing studied. Silence of the text is "none"; do not fill it from what you know. Words that only share a word with the line do not say it. A question in the picture is said by the text when the study asks it.

Colours in the list are rough names that only help to find the thing; another shade is no fault. Copy words exactly, and put " ... " between two pieces from different places, nothing else.

Then: `strip`: the letters in the white strip under the picture, copied. `differs`: when the study compares or changes something and the picture shows the states, can a reader see what differs (yes / no / nothing is compared)? "no" also when two states that the picture calls different are drawn alike. `hard`: words in the picture that are cut off or cannot be read.

`other`: what the picture shows, the text speaks against and no line of the list says. Look at every thing for its shape, for the way it faces or is turned, and, where the text gives the sizes of two things, for which of them is the larger one. For each give `what` and `against`, the exact words of the text. A thing left out, taste, and a difference that is drawn larger or smaller than it is are no fault; the wrong one of two being larger is one. An empty list when there is none.

Answer with one JSON object: {"strip": "", "lines": {"1": {"seen": "yes"}, "2": {"seen": "yes", "words": "..."}, "3": {"seen": "no", "why": "...", "words": "none"}}, "differs": "yes", "hard": [], "other": [{"what": "...", "against": "..."}]}

# What the picture shows
$list

# The text of the study
$facts
