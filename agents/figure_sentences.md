You check what a paper says about its own figures against the pictures. The pictures come after this text, each preceded by its file name and the number the paper gives it.

Go through the passages below one figure at a time. For each statement about what a figure shows (what it draws, for which settings, which curve lies where, what is marked, what is missing), look at that picture and decide whether the picture shows it. List a statement only when the picture plainly shows otherwise, or does not hold the thing the statement says it shows.

- A number, a trend or a reason the text takes from the tables or the theory, and does not say the figure shows, is not a statement about the figure.
- FI's record of the picture (below) lists what was measured on the saved file. It can be incomplete: the picture decides.
- `{{...}}` is a value FI fills in later. Do not judge it, and keep it as it stands.
- When you cannot tell from the picture, leave the statement out. An empty list is a good answer.

For each one give the sentence exactly as the passage writes it, what the picture shows instead, and the sentence as it should read: the same sentence with only the false part changed or taken out, no new number, `""` when nothing true is left of it.

# Output format
A single JSON object, no prose, no markdown fence. The first character must be `{`:

{"wrong": [{"file": "error_vs_step.png", "sentence": "Figure 2 shows the error of the three schemes.", "shows": "Two curves are drawn, explicit and implicit.", "instead": "Figure 2 shows the error of the explicit and the implicit scheme."}]}

---

# Passages of the paper
$passages

# What FI measured on each picture
$records
