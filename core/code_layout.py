"""The quest's ``code/`` as a small research tool: the default shape of a simulation's code.

Two scripts (``simulate.py``, ``experiment.py``; :mod:`core.split_run`, :mod:`core.trial_runner`) are what FI runs. By
default the code is also laid out the way a small research tool is:

- ``code/<package>/``: the model's equations and nothing else (no grid values, sizes, seeds or file paths), each function
  carrying its equation's label (``# E1``) from the plan's *The model behind the numbers*;
- ``code/simulate.py``: still the file FI imports and calls (``run_cell`` / ``run_trial`` / ``oracle``), now the scenario
  around the package: it reads one setting and computes it with the package's functions;
- ``code/experiment.py``: the analysis, as before;
- ``code/tests/test_oracles.py``: the plan's checks against known answers as unit tests, written by FI from the plan
  (the values they must agree with come from the plan, not from the code);
- ``code/METHODS.md``: each equation of the model and the function that computes it, written by FI from the labels;
- ``code/run.py`` (:mod:`core.code_project`): the sweep over every setting and the one command that runs it all.

The model writes the package and the scenario; FI writes the tests, the equation list and ``run.py``. The extra cost is
estimated at plan time (:func:`estimate`) and shown in ``plan.md`` (:func:`plan_lines`); over the limit set in
``execution.code_package_max_extra_lines`` the quest keeps the two scripts alone and says so (:func:`decide`), and
``code_package_max_extra_calls`` bounds the requests made to ask for a package a reply left out (:func:`calls_left`). After the code is written the engine checks the layout (:func:`check`): what is missing is a
warning, and a stop only under ``rigor_profile: research``.
"""

from __future__ import annotations

import ast
import io
import itertools
import json
import keyword
import re
import sys
import tokenize
from pathlib import Path
from typing import Any

from . import oracle_check as _oracle

PACKAGE = "package"
SINGLE = "single"
RECORD = Path(".fi") / "code_layout.json"
MODEL_NAME = "model.py"
TESTS_DIR = "tests"
TEST_NAME = "test_oracles.py"
TEST_PATH = f"{TESTS_DIR}/{TEST_NAME}"
#: What the checks of ``tests/test_oracles.py`` compare with (each check's expected value and tolerance): written by FI
#: into the quest's ``.fi/checks/`` (:func:`core.equation_tests.checks_dir`), outside ``code/``.
ORACLE_VALUES_NAME = "oracle_values.json"
METHODS_NAME = "METHODS.md"
HEADING = "How the code will be laid out"

# What a package name must not be: the scripts FI runs beside it, and names a reader would take for something else.
_TAKEN = {"simulate", "experiment", "run", "submit", "tests", "test", "raw", "figures", "fi", "core", "code", "model"}
_FILE_MARKER = re.compile(r"^\s*#\s*file\s*:\s*([\w.\-/\\]+)\s*$", re.IGNORECASE)

# The estimate's parts, in lines of code. What the model writes beyond two scripts: the package's own file, the imports
# and docstrings of the model module, and the calls simulate.py makes into it (the equations themselves move, they are
# not written twice). What FI writes: the tests (a header, then a few lines per check) and the equation list.
_MODEL_BASE_LINES = 20
_MODEL_LINES_PER_EQUATION = 5
_TEST_BASE_LINES = 45
_TEST_LINES_PER_CHECK = 4
_METHODS_BASE_LINES = 12
# Files beyond two scripts: <package>/__init__.py, <package>/model.py, tests/test_oracles.py, METHODS.md.
_EXTRA_FILES = 4


# --- the decision, at plan time --------------------------------------------------------------------------------------


def package_name(title: str) -> str:
    """A package name from the quest's title: lower case, words joined by ``_``, at most 30 characters, never a name
    Python or the scripts beside it already use. ``study_model`` when the title gives nothing usable."""
    words = re.findall(r"[a-z0-9]+", str(title or "").lower())
    name = ""
    for word in words:
        joined = f"{name}_{word}" if name else word
        if len(joined) > 30:
            break
        name = joined
    if name and name[0].isdigit():
        name = f"study_{name}"
    if not usable_name(name):
        return "study_model"
    return name


# Libraries a scientist's code commonly imports: a package of the same name beside simulate.py would hide them.
_LIBRARIES = {"numpy", "scipy", "pandas", "matplotlib", "sympy", "numba", "torch", "jax", "mesa", "networkx",
              "sklearn", "statsmodels", "seaborn", "tensorflow", "keras", "xarray", "astropy", "pymc", "simpy",
              "numpyro", "emcee", "lmfit", "pint", "tqdm", "yaml", "PIL", "cv2", "skimage"}


def usable_name(name: str) -> bool:
    """A package name that hides nothing: an identifier, not a keyword, not one of the scripts beside it, not a module of
    Python itself or an installed or common library (``code/`` is first on the import path when the code runs)."""
    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    if (not name or not name.isidentifier() or keyword.iskeyword(name) or name in _TAKEN or name in stdlib
            or name in _LIBRARIES):
        return False
    try:
        import importlib.util

        if importlib.util.find_spec(name) is not None:
            return False
    except (ImportError, ValueError, AttributeError):
        pass
    return True


def estimate(protocol: dict[str, Any] | None) -> dict[str, int]:
    """How much more the package layout costs than two scripts, from the plan: files and lines of code (the model's part
    and FI's part). The extra requests to the model are not estimated: they are made only when a reply leaves the
    package out, and never more than ``execution.code_package_max_extra_calls`` in the whole quest (:func:`spend_call`)."""
    equations = len(_oracle.generating_equations(protocol))
    checks = len([o for o in _oracle.declared(protocol) if _oracle.limit_of(o)[1] is not None])
    by_model = _MODEL_BASE_LINES + _MODEL_LINES_PER_EQUATION * equations
    by_fi = _TEST_BASE_LINES + _TEST_LINES_PER_CHECK * checks + _METHODS_BASE_LINES + equations
    return {
        "extra_files": _EXTRA_FILES,
        "extra_lines": by_model + by_fi,
        "extra_lines_by_model": by_model,
        "extra_lines_by_fi": by_fi,
        "equations": equations,
        "checks": checks,
    }


def decide(protocol: dict[str, Any] | None, *, enabled: bool, max_extra_lines: int, max_extra_calls: int,
           package: str, code_files: int | None = None) -> dict[str, Any]:
    """The shape of this quest's code: ``package`` (the default) or ``single`` (two scripts alone), with the estimate and,
    for ``single``, why, in plain words. The line limit decides at plan time; the request limit is a budget spent while
    the code is written (once it is spent, the quest keeps the code it has and says so).

    ``code_files``: how many files of code the topic asks for (:func:`core.topic_requirements.code_files`). It does not
    change the shape: FI's checks of the code (the step-by-step functions, the unit tests, the equation list) need the
    package and are never turned off by the topic. It is kept (``topic_code_files``) so plan.md and run.log say the
    code has more files than the topic asked for (:func:`files_note`), and the paper says it."""
    cost = estimate(protocol)
    decision: dict[str, Any] = {"shape": PACKAGE, "package": package, "estimate": cost,
                                "limits": {"extra_lines": int(max_extra_lines), "extra_calls": int(max_extra_calls)},
                                "reason": ""}
    if code_files is not None:
        decision["topic_code_files"] = int(code_files)
    if not enabled:
        decision.update(shape=SINGLE, reason="execution.code_package is off")
        return decision
    if cost["extra_lines"] > max_extra_lines:
        decision.update(shape=SINGLE, reason=(
            f"it would add about {cost['extra_lines']} lines of code, over the limit of {max_extra_lines} "
            "(execution.code_package_max_extra_lines)"))
    return decision


def files_note(decision: dict[str, Any] | None) -> str:
    """The sentence saying the code has more files than the topic asked for (``topic_code_files``), or ``""``. FI always
    runs the simulation and the analysis as two scripts (simulate.py and experiment.py), and with the package layout
    keeps the model's functions and their tests beside them."""
    asked = (decision or {}).get("topic_code_files")
    fewest = 4 if (decision or {}).get("shape") == PACKAGE else 2  # the two scripts, and the package and its tests
    if not isinstance(asked, int) or asked >= fewest:
        return ""
    files = ("the simulation (simulate.py), the analysis (experiment.py), the model's functions in a package and their "
             "unit tests" if decision.get("shape") == PACKAGE else
             "the simulation (simulate.py) and the analysis (experiment.py)")
    asked_text = "one file" if asked == 1 else f"{asked} files"
    return (f"The topic asks for the code in {asked_text}; FI keeps more: {files}, because it runs the simulation and "
            "the analysis apart and checks the code function by function. The paper says the code is not in "
            f"{asked_text}.")


def calls_left(quest_root: Path, limit: int) -> int:
    """How many more requests the layout may still make in this quest (``execution.code_package_max_extra_calls``)."""
    spent = int((load(quest_root) or {}).get("extra_calls_spent") or 0)
    return max(0, int(limit) - spent)


def spend_call(quest_root: Path) -> None:
    """Count one extra request the layout made (kept in ``.fi/code_layout.json``, so a resume goes on counting)."""
    record = load(quest_root) or {}
    record["extra_calls_spent"] = int(record.get("extra_calls_spent") or 0) + 1
    save(quest_root, record)


def summary(decision: dict[str, Any]) -> str:
    """One sentence for run.log."""
    cost = decision.get("estimate") or {}
    limits = decision.get("limits") or {}
    pkg = decision.get("package") or "the package"
    if decision.get("shape") == PACKAGE:
        return (f"the code is laid out as a small research tool (the model's equations in code/{pkg}/, unit tests, "
                f"an equation list): about {cost.get('extra_lines')} more lines of code than two scripts, and at most "
                f"{limits.get('extra_calls')} more requests to the model in the whole quest (only if a reply leaves the "
                "package out)")
    return (f"the code keeps two scripts (simulate.py and experiment.py) instead of a small research tool: "
            f"{decision.get('reason') or 'it is off'}")


def plan_lines(decision: dict[str, Any] | None) -> list[str]:
    """The plan.md section saying how the code will be laid out and what that costs. Nothing here is read back."""
    if not decision:
        return []
    cost = decision.get("estimate") or {}
    limits = decision.get("limits") or {}
    pkg = decision.get("package") or "the package"
    lines = [f"## {HEADING}", ""]
    what = (f"about {cost.get('extra_files')} more files and about {cost.get('extra_lines')} more lines of code than two "
            f"scripts ({cost.get('extra_lines_by_model')} written by the model, {cost.get('extra_lines_by_fi')} by FI)")
    if decision.get("shape") == PACKAGE:
        lines += [
            f"The code in `code/` will be a small research tool: the model's equations in the package `code/{pkg}/` "
            "(no scenario values there), `simulate.py` running one setting with it (the function FI calls), "
            "`experiment.py` for the analysis, `tests/test_oracles.py` with this plan's checks as unit tests, "
            "`METHODS.md` saying which function computes each equation, and `run.py` to run the whole study.",
            "",
            f"This costs {what}; the limit is {limits.get('extra_lines')} lines "
            "(`execution.code_package_max_extra_lines`). When a reply leaves the package out, the model is asked again: "
            f"at most {limits.get('extra_calls')} more requests to the model in the whole quest "
            "(`execution.code_package_max_extra_calls`), after which the quest keeps the code it has and says so. "
            "The package's text is also shown to the model each later time the simulation is changed or repaired.",
            "",
        ]
    else:
        lines += [
            f"The code will keep two scripts, `simulate.py` and `experiment.py`, not a small research tool: "
            f"{decision.get('reason') or 'it is off'}.",
            "",
        ]
        if "limit" in str(decision.get("reason") or ""):
            lines += [f"A small research tool would cost {what}. Raise the limit to get it.", ""]
    if files_note(decision):
        lines += [files_note(decision), ""]
    return lines


def load(quest_root: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((Path(quest_root) / RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def save(quest_root: Path, decision: dict[str, Any]) -> None:
    """Keep the decision; the count of extra requests already made carries over (it is a budget for the whole quest)."""
    path = Path(quest_root) / RECORD
    old = load(quest_root) or {}
    if "extra_calls_spent" in old and "extra_calls_spent" not in decision:
        decision = {**decision, "extra_calls_spent": old["extra_calls_spent"]}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(decision, indent=1), encoding="utf-8")
    except OSError:
        pass


# --- what the code-writing step is asked for, and what it returns ------------------------------------------------------


def _others(analysis: bool) -> str:
    """The sentence that keeps the model's other file apart from the package."""
    if analysis:
        return "The functions of derive.py never import the package: they read only the table FI hands them, as the contract above says."
    return "experiment.py never imports the package: it reads only the records FI hands it, as the contract above says."


def prompt_block(package: str, equations: list[str], frame: str = "", analysis: bool = False) -> str:
    """The layout the code-writing prompts ask for, after the two-script contract. ``frame``: ``"prompt"`` when
    FI writes the frame of simulate.py (core/skeleton.py): the request then names no entry point of simulate.py.
    ``analysis``: FI writes experiment.py too (core/analysis_frame.py), and the model's other file is derive.py."""
    labels = ", ".join(equations) if equations else "each equation of the plan's model"
    if frame:
        beside = "the function `trial` and the functions of derive.py" if analysis else "the function `trial` and experiment.py"
        sim = ("- `trial` reads the setting from `cell` and computes it by calling the package (`from {package} import model`).\n"
               "  The mathematics is in the package.\n").format(package=package)
        return f"""
THE CODE AS A SMALL RESEARCH TOOL. Besides {beside}, write the model as a package, each file its own
fenced Python block whose first line is `# file: <path>`:
- `# file: {package}/__init__.py`: one line saying what the package computes (it may import the model's functions).
- `# file: {package}/{MODEL_NAME}`: the model's equations and nothing else: one function per equation (or per small group),
  every parameter an argument. No scenario values in the package (no grid values, sizes, thresholds or file paths)
  and no loop over settings, no random generator created at module level (a function that draws random numbers takes
  the generator or the seed as an argument). Put each equation's id in a comment (`# E1`) on or above the function that
  computes it: {labels}.
{sim}- {_others(analysis)}
Do not write tests, a README or a command-line entry: FI writes the unit tests from the plan's checks
(`tests/{TEST_NAME}`), the equation list (`{METHODS_NAME}`) and `run.py` itself.
"""
    return f"""
THE CODE AS A SMALL RESEARCH TOOL. Besides simulate.py and experiment.py, write the model as a package, each file its own
fenced Python block whose first line is `# file: <path>`:
- `# file: {package}/__init__.py`: one line saying what the package computes (it may import the model's functions).
- `# file: {package}/{MODEL_NAME}`: the model's equations and nothing else: one function per equation (or per small group),
  every parameter an argument. No scenario values in the package (no grid values, sizes, seeds, thresholds or file paths)
  and no loop over settings, no random generator created at module level (a function that draws random numbers takes
  the generator or the seed as an argument). Put each equation's id in a comment (`# E1`) on or above the function that
  computes it: {labels}. With the package, these labels go in the package, not in simulate.py.
- simulate.py keeps run_trial / run_cell (and oracle) exactly as the contract above says: it reads the setting from
  `cell` and computes it by calling the package (`from {package} import model`). The scenario is in simulate.py, the
  mathematics in the package.
- experiment.py never imports the package: it reads only the records FI hands it, as the contract above says.
Do not write tests, a README or a command-line entry: FI writes the unit tests from the plan's checks
(`tests/{TEST_NAME}`), the equation list (`{METHODS_NAME}`) and `run.py` itself.
"""


def steps_block(steps: list[tuple[str, str, str]] | None) -> str:
    """Which functions of the package are steps of the plan's method (``(function, step id, name)``): simulate.py calls
    them and does not write the method again, not even in a shorter form of its own."""
    rows = [(f, i, n) for f, i, n in steps or [] if f]
    if not rows:
        return ""
    lines = "\n".join(f"  - `{f}` ({i}{': ' + n if n else ''})" for f, i, n in rows)
    return ("\nThe package already holds the steps of the plan's method as functions, written from the plan's step cards and "
            "the literature the plan cites. CALL them from simulate.py; do not rewrite them, and do not put a shorter or "
            "simpler version of a step into simulate.py:\n" + lines + "\n")


def prefilled_block(package: str, model_source: str, steps: list[tuple[str, str, str]] | None = None, frame: str = "",
                    analysis: bool = False) -> str:
    """The layout the code-writing prompts ask for when FI has already written and checked the package, function by
    function (:mod:`core.function_steps`): only the two scripts are asked for. ``steps``: the package's functions that are
    steps of the method, which the scripts call and do not write again. ``frame``: ``"prompt"`` when FI writes
    the frame of simulate.py (what is asked for is then ``trial`` and experiment.py). ``analysis``: FI writes experiment.py
    too, and the other file is derive.py."""
    if frame:
        only = ("Write only the function `trial` (with the helpers it needs) and the functions of derive.py." if analysis else
                "Write only the function `trial` (with the helpers it needs) and experiment.py.")
        sim = (f"- `trial` reads the setting from `cell` and computes it by calling the package (`from {package} import model`, "
               "then `model.<function>(...)`, with the signatures\n  below). The mathematics is in the package.\n")
        exp = f"- {_others(analysis)}\n"
        return f"""
THE CODE AS A SMALL RESEARCH TOOL. The model's package `{package}/` is ALREADY WRITTEN AND TESTED: FI wrote it one function
at a time, one function per equation, and checked each function against the plan's equation. Do NOT write any file of the
package and do not write its equations again: import them. {only}
{sim}{exp}Do not write tests, a README or a command-line entry: FI writes the unit tests, the equation list (`{METHODS_NAME}`) and `run.py`
itself. The package's `{package}/{MODEL_NAME}` as it is:

```python
{model_source.rstrip()}
```
{steps_block(steps)}"""
    return f"""
THE CODE AS A SMALL RESEARCH TOOL. The model's package `{package}/` is ALREADY WRITTEN AND TESTED: FI wrote it one function
at a time, one function per equation, and checked each function against the plan's equation. Do NOT write any file of the
package and do not write its equations again: import them. Write only simulate.py and experiment.py.
- simulate.py keeps run_trial / run_cell (and oracle) exactly as the contract above says: it reads the setting from `cell`
  and computes it by calling the package (`from {package} import model`, then `model.<function>(...)`, with the signatures
  below). The scenario (grid values, sizes, seeds, loops over settings) is in simulate.py, the mathematics in the package.
- experiment.py never imports the package: it reads only the records FI hands it, as the contract above says.
Do not write tests, a README or a command-line entry: FI writes the unit tests, the equation list (`{METHODS_NAME}`) and `run.py`
itself. The package's `{package}/{MODEL_NAME}` as it is:

```python
{model_source.rstrip()}
```
{steps_block(steps)}"""


def reminder(package: str, analysis: bool = False) -> str:
    """The request again for a reply that left out the package. ``analysis``: FI writes experiment.py (core/analysis_frame.py),
    so the reply's own files are simulate.py and the functions of derive.py the reply format lists."""
    if analysis:
        return (f"\n\nREMINDER: the reply did not hold the package. Give every block of the output format again, each in its "
                f"own fenced block (`# file: simulate.py`, and `# file: derive.py` when the format lists functions of it), "
                f"with `# file: {package}/__init__.py` and `# file: {package}/{MODEL_NAME}`.\n")
    return (f"\n\nREMINDER: the reply did not hold the package. Give every file again, each in its own fenced block: "
            f"`# file: simulate.py`, `# file: experiment.py`, `# file: {package}/__init__.py` and "
            f"`# file: {package}/{MODEL_NAME}`.\n")


def reply_files(text: str, fence: re.Pattern[str], package: str) -> dict[str, str]:
    """The package's files in a code-writing reply, ``{"<package>/model.py": text}``; only Python files directly inside
    the package are taken."""
    out: dict[str, str] = {}
    for match in fence.finditer(text or ""):
        block = match.group(1).strip("\n")
        lines = block.splitlines()
        first = next((i for i, line in enumerate(lines) if line.strip()), None)
        if first is None:
            continue
        marker = _FILE_MARKER.match(lines[first])
        if not marker:
            continue
        rel = _package_rel(marker.group(1), package)
        if rel is None:
            continue
        out[rel] = "\n".join(lines[first + 1:]).strip("\n") + "\n"
    return out


def _package_rel(path: str, package: str) -> str | None:
    """``"<package>/<module>.py"`` for a path naming a Python file directly inside the package, else ``None``."""
    rel = str(path or "").strip().replace("\\", "/").strip("/")
    if rel.startswith("code/"):
        rel = rel[len("code/"):]
    parts = rel.split("/")
    if len(parts) != 2 or parts[0] != package or not parts[1].endswith(".py") or not parts[1][:-3].isidentifier():
        return None
    if parts[1] in _SCRIPT_NAMES:  # a block named like a script FI runs would be taken for that script too
        return None
    return rel


_SCRIPT_NAMES = {"simulate.py", "experiment.py", "submit.py", "run.py"}


def packages_in_reply(text: str, fence: re.Pattern[str]) -> list[str]:
    """The package names a reply wrote a ``<name>/model.py`` block for (in the order they appear)."""
    names: list[str] = []
    for match in fence.finditer(text or ""):
        lines = match.group(1).strip("\n").splitlines()
        first = next((line for line in lines if line.strip()), "")
        marker = _FILE_MARKER.match(first)
        if not marker:
            continue
        rel = marker.group(1).replace("\\", "/").strip("/")
        rel = rel[len("code/"):] if rel.startswith("code/") else rel
        parts = rel.split("/")
        if len(parts) == 2 and parts[1] == MODEL_NAME and parts[0] not in names:
            names.append(parts[0])
    return names


def reply_folders(text: str, fence: re.Pattern[str]) -> list[str]:
    """The folders a reply wrote any Python file into (``# file: <folder>/<name>.py``), ``code/`` left out."""
    names: list[str] = []
    for match in fence.finditer(text or ""):
        lines = match.group(1).strip("\n").splitlines()
        marker = _FILE_MARKER.match(next((line for line in lines if line.strip()), ""))
        if not marker:
            continue
        rel = marker.group(1).replace("\\", "/").strip("/")
        rel = rel[len("code/"):] if rel.startswith("code/") else rel
        parts = rel.split("/")
        if len(parts) >= 2 and parts[-1].endswith(".py") and parts[0] not in names and parts[0] not in (".", ".."):
            names.append(parts[0])
    return names


def imports(source: str, package: str) -> bool:
    """Whether ``source`` imports ``package`` (absolutely)."""
    return _imports(source, package)


def repair_files(value: Any, package: str) -> tuple[dict[str, str], list[str]]:
    """The package files a repair reply gives back (its JSON ``package_files``: ``{"<package>/model.py": text}``) and the
    ones left out, each with why; only Python files directly inside the package that parse are taken."""
    out: dict[str, str] = {}
    dropped: list[str] = []
    if not isinstance(value, dict):
        return out, dropped
    for path, text in value.items():
        rel = _package_rel(str(path), package)
        if rel is None:
            dropped.append(f"{path} (not a file of code/{package}/)")
        elif not isinstance(text, str) or not text.strip():
            dropped.append(f"{path} (empty)")
        elif not _parses(text):
            dropped.append(f"{path} (not valid Python)")
        else:
            out[rel] = text.strip("\n") + "\n"
    return out, dropped


def _top_functions(source: str) -> set[str]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, ast.ImportFrom):
            names.update(a.asname or a.name for a in node.names if a.name != "*")
    return names


def dropped_functions(old: str, new: str) -> list[str]:
    """The names ``old`` defines at its top level (functions, classes, constants, names it imports from a module) that
    ``new`` no longer does: a file given back with some of them missing is a part of the file, not the whole of it."""
    from .finding_repair import mended

    old = mended(old, new)[0]  # a function of the old file that Python cannot read hides no name the others define
    return sorted(_top_functions(old) - _top_functions(new))


def sources_block(sources: dict[str, str]) -> str:
    """The package's files as the prompts show them."""
    return "\n\n".join(f"### code/{rel}\n```python\n{text}\n```" for rel, text in sorted(sources.items()))


def repair_note(package: str, sources: dict[str, str]) -> str:
    """What a repair of simulate.py is told about the package it imports: its files, and how to fix one of them."""
    if not sources:
        return ""
    return (
        f"\nTHE MODEL'S PACKAGE: simulate.py computes with the package code/{package}/, which holds the model's equations. "
        "Its files are below. If the fault is in an equation, fix it there: give one more ```python block whose first line is "
        f"`# file: {package}/{MODEL_NAME}`, with the whole corrected file (when only the package needed a fix, leave the "
        "blocks of simulate.py out and it is kept as it is). Keep the equations in the "
        "package (do not copy them into simulate.py) and keep every equation label (`# E1`). Give no such block "
        "when the package is right.\n\n"
        + sources_block(sources) + "\n"
    )


def extend_note(package: str) -> str:
    """What an extension is told about the package shown beside the scripts."""
    return (
        f"The model's package code/{package}/ is shown above too. Give each of its files back exactly as it is unless "
        "what is asked needs a change to an equation; a package file you change comes back whole (every function it has "
        "now, plus what you add), never only the new part."
    )


def complete(files: dict[str, str], package: str) -> bool:
    return f"{package}/{MODEL_NAME}" in files and bool(files[f"{package}/{MODEL_NAME}"].strip())


def write_package(code_dir: Path, files: dict[str, str], *, same: Any = None) -> list[str]:
    """Write the package's files into ``code/``; a file that came back the same (``same(old, new)``) is left as it is, so
    the trials already run against it stay in use. Returns the files written."""
    written = []
    for rel, text in sorted(files.items()):
        path = Path(code_dir) / rel
        old = path.read_text(encoding="utf-8") if path.is_file() else None
        if old is not None and (same(old, text) if same else old == text):
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written.append(rel)
    if files:
        init = Path(code_dir) / next(iter(files)).split("/")[0] / "__init__.py"
        if not init.is_file():
            init.write_text('"""The model\'s equations."""\n', encoding="utf-8")
            written.append(init.relative_to(code_dir).as_posix())
    return written


# --- reading the package back ------------------------------------------------------------------------------------------


def package_dirs(code_dir: Path) -> list[Path]:
    """The Python packages of the study's in ``code/`` (a folder with ``__init__.py``), not the tests and not FI's own formula
    calculator (:data:`FI_CORE_FOLDER`)."""
    code_dir = Path(code_dir)
    if not code_dir.is_dir():
        return []
    return sorted(p for p in code_dir.iterdir()
                  if p.is_dir() and (p / "__init__.py").is_file() and p.name not in (TESTS_DIR, "__pycache__", FI_CORE_FOLDER))


def package_sources(code_dir: Path) -> dict[str, str]:
    """``{"<package>/model.py": text}`` for every Python file of the packages in ``code/``."""
    out: dict[str, str] = {}
    for pkg in package_dirs(code_dir):
        for path in sorted(pkg.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            try:
                out[path.relative_to(code_dir).as_posix()] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
    return out


#: Folders a run writes into (caches, results, figures). They are never a simulation's input: a key that covered them
#: would change with every run and never be reused.
GENERATED_FOLDERS = ("cache", "results", "figures", "raw", "__pycache__")
#: Tool caches that are left out of the key by their exact name: nothing the simulation computes comes from them. Every
#: other hidden file or folder in ``code/`` (a ``.config/`` of parameters, a ``.env``) is a file the run can see.
TOOL_CACHES = ("__pycache__", ".git", ".pytest_cache", ".venv")
#: The notes FI writes and rewrites itself at the top of ``code/`` (core/code_project.py, core/code_layout.py; the same
#: project files :data:`core.changelog.DOCUMENTATION` names as never read by FI's own runs). ``CHANGELOG.md`` is filled in
#: after a run finishes, so a key that covered it would no longer match the run it was made for. A note the coding agent
#: writes (``model/parameters.md``) is not here: the agent's changes to these three are discarded (``FI_OWNED_FILES``).
FI_NOTES = ("README.md", "CHANGELOG.md", "METHODS.md")
#: The analysis script, which reads what the simulation wrote and changes nothing the simulation computes.
ANALYSIS_SCRIPT = "experiment.py"
#: FI's reader of the trial record (core/frame_table.py, written beside the frame's runtime): the analysis uses it, the trials do not.
TABLE_SCRIPT = "fi_table.py"
#: FI's drawing calls of a figure (core/frame_figure.py, written beside the runtime of a version 5 frame): the analysis uses them.
FIGURE_CALLS_SCRIPT = "fi_figure_calls.py"
#: FI's own copies of its helpers under ``code/``, not the quest's code.
SKILLS_FOLDER = "skills"
#: FI's formula calculator, copied beside the analysis FI writes (core/analysis_frame.py ``CORE_DIR``): like the reader of the
#: record, FI's by its name, never a package of the study's, an input of the trials, or code the reader is shown.
FI_CORE_FOLDER = "fi_core"


#: FI's value of each result the plan declares largest or smallest (core/extremes.py, written beside the analysis): the
#: analysis draws it, the trials never read it. FI's only when it holds FI's text: today's, or the one an earlier version of
#: FI wrote there and recorded (a study that goes on under a newer FI kept its runs' key only while the text was the same, and
#: its whole main run was made again).
_EXTREMES_HELPER = "fi_extremes.py"


def _is_extremes_helper(path: Path, quest_root: Path) -> bool:
    from . import code_project as _project, extremes as _extremes

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    return _extremes.is_helper(text) or (path.parent == quest_root / "code" and _project.written_by_fi(quest_root, path.name))


#: The names under ``code/`` the analysis FI writes may use (core/analysis_frame.py); only a file that holds FI's text is its.
_ANALYSIS_PARTS = ("derive.py", "fi_figures.py", "fi_core")


def _analysis_part(code_dir: Path, rel: str) -> bool:
    from . import analysis_frame as _analysis

    return _analysis.analysis_file(code_dir, rel)


def simulation_inputs(quest_root: Path | str, code: Path | None = None) -> list[Path]:
    """Every file the simulation may depend on, in a stable sorted order (by path relative to ``quest_root``).

    Under ``code/`` (or ``code``, when given): every file, whatever its suffix (a helper module beside ``simulate.py``,
    a model package, a parameter table, a pickled lookup, a binary array: the simulation may read any of them), except
    the analysis script (:data:`ANALYSIS_SCRIPT`), FI's reader of the record (:data:`TABLE_SCRIPT`), the rest of the analysis FI
    writes (``derive.py`` with FI's frame and ``fi_figures.py`` with FI's text; FI's calculator ``fi_core/`` by its name), the tests (``tests/``, ``test_*.py``), FI's copies under ``skills/``,
    the three notes FI writes itself (:data:`FI_NOTES`), tool caches by their exact name (:data:`TOOL_CACHES`), and what a run writes (:data:`GENERATED_FOLDERS`) except a
    ``.py`` file, which is code wherever it sits. Every other note (``.md``) and hidden file or folder is listed: a run can read
    them, and a key that left one out would reuse a result its change should have made again; a recompute is the only
    cost of listing too much. FI's drawing calls (:data:`FIGURE_CALLS_SCRIPT`) are listed though only the analysis draws
    with them: FI's frame runtime imports them when it loads, so every trial reads the file, and a file a trial reads that
    the key does not compare keeps its record from being reused (:func:`core.reuse_key.left_out`).
    Under ``<quest_root>/inputs/``: every file, since a simulation may read any of the person's files there. A change to
    any listed file is a change to the simulation, so a cached result of the old version must not be reused (:func:`core.outside_run.code_version`,
    :func:`core.trial_runner._run_key`, :func:`core.optimise._run_key` all hash these files)."""
    root = Path(quest_root)
    code_dir = Path(code) if code is not None else root / "code"
    out: list[Path] = []
    if code_dir.is_dir():
        for path in code_dir.rglob("*"):
            if not path.is_file():
                continue
            parts = path.relative_to(code_dir).parts
            if any(p in TOOL_CACHES for p in parts):
                continue
            if path.suffix != ".py" and any(p in GENERATED_FOLDERS for p in parts):
                continue
            if parts[0] in (TESTS_DIR, SKILLS_FOLDER, FI_CORE_FOLDER) or (path.name.startswith("test_") and path.suffix == ".py"):
                continue
            if parts in ((ANALYSIS_SCRIPT,), (TABLE_SCRIPT,)) or (len(parts) == 1 and parts[0] in FI_NOTES):
                continue
            if parts == (_EXTREMES_HELPER,) and _is_extremes_helper(path, root):
                continue  # FI's value of a declared largest or smallest, read by the analysis only (core/extremes.py)
            if path.suffix == ".py" and parts[0] in _ANALYSIS_PARTS and _analysis_part(code_dir, "/".join(parts)):
                continue  # the analysis FI writes (derive.py, its figure step, its formula calculator): a repair of it runs no trial again
            out.append(path)
    inputs = root / "inputs"
    if inputs.is_dir():
        out.extend(p for p in inputs.rglob("*") if p.is_file())
    return sorted(out, key=lambda p: input_label(p, root))


def input_label(path: Path, quest_root: Path | str) -> str:
    """A listed file's name in a key: its path relative to the quest's folder, in forward slashes."""
    try:
        return Path(path).relative_to(Path(quest_root)).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _functions(tree: ast.AST) -> list[tuple[int, int, str]]:
    """``(first line, last line, qualified name)`` of every function, decorators included."""
    out: list[tuple[int, int, str]] = []

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                if not isinstance(child, ast.ClassDef):
                    start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                    out.append((start, getattr(child, "end_lineno", child.lineno) or child.lineno, name))
                walk(child, f"{name}.")

    walk(tree, "")
    return out


def _labels(source: str) -> list[tuple[int, str, str | None]]:
    """``(line, text, function it names)`` for every comment and function docstring of ``source``: a comment inside a
    function, or on the lines right above one, names that function; a docstring names its own."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    functions = _functions(tree)
    found: list[tuple[int, str, str | None]] = []
    try:
        comments = [(tok.start[0], tok.string) for tok in tokenize.generate_tokens(io.StringIO(source).readline)
                    if tok.type == tokenize.COMMENT]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        comments = []
    for line, text in comments:
        inside = [f for f in functions if f[0] <= line <= f[1]]
        if inside:
            found.append((line, text, max(inside, key=lambda f: f[0])[2]))
            continue
        below = [f for f in functions if 0 < f[0] - line <= 3]
        found.append((line, text, min(below, key=lambda f: f[0])[2] if below else None))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                name = next((f[2] for f in functions if f[0] <= node.lineno <= f[1] and f[2].split(".")[-1] == node.name),
                            node.name)
                found.append((node.lineno, doc, name))
    return found


def equation_map(protocol: dict[str, Any] | None, sources: dict[str, str],
                 names: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """For each ``generates`` equation of the plan: where the package computes it, the function the code outline names
    for it when that function is there (``names``, as :func:`core.equation_tests.locate` reads it), else from its label.
    ``file`` and ``function`` are ``None`` when neither finds one."""
    from . import function_steps as _steps

    equations = {str(e.get("id") or "").strip(): e for e in
                 (((protocol or {}).get("model") or {}).get("equations") or []) if isinstance(e, dict)}
    labelled = {rel: _labels(text) for rel, text in sorted(sources.items())}
    by_outline = {str(k).strip().upper(): str(v).strip() for k, v in (names or {}).items() if str(v or "").strip()}
    rows = []
    for eid in _oracle.generating_equations(protocol):
        name = by_outline.get(eid.upper())
        node = next(((rel, n) for rel, text in sorted(sources.items())
                     for n in [_steps._find(text, name) if name else None] if n is not None), None)
        # The outline's function is the one source when it names one (as in core.equation_tests.locate): a label is read
        # only for an equation the outline names no function for.
        where = (node[0], name, node[1].lineno) if node else None if name else next(
            ((rel, fn, line) for rel, found in labelled.items() for line, text, fn in found
             if fn and _oracle._labelled_in(eid, text)), None)
        rows.append({"id": eid, "formula": str((equations.get(eid) or {}).get("formula") or ""),
                     "file": where[0] if where else None, "function": where[1] if where else None,
                     "line": where[2] if where else None})
    return rows


# --- what FI writes itself -------------------------------------------------------------------------------------------


def methods_text(protocol: dict[str, Any] | None, rows: list[dict[str, Any]], package: str) -> str:
    """``METHODS.md``: the model and the function that computes each of its equations."""
    model = (protocol or {}).get("model")
    summary_text = model.get("summary") if isinstance(model, dict) else model if isinstance(model, str) else ""
    lines = ["# Methods: where each equation is computed", "",
             "Written by Frontier Insight from the plan's model, the code's outline and the equation labels in the code "
             "(`# E1`). It follows "
             "the code each time the code changes.", ""]
    if summary_text:
        lines += [f"**The model:** {' '.join(str(summary_text).split())}", ""]
    if rows:
        lines += ["| Equation | What it says | Where the code computes it |", "|---|---|---|"]
        for row in rows:
            formula = " ".join(row["formula"].split()).replace("|", "\\|") or "(not written)"
            where = (f"`{row['file']}`, `{row['function']}()` (line {row['line']})" if row["function"]
                     else f"not labelled in `{package}/`")
            lines.append(f"| {row['id']} | {formula} | {where} |")
        lines.append("")
    else:
        lines += ["The plan's model lists no equation that the simulation computes its data with.", ""]
    lines += ["## How the files fit together", "",
              f"- `{package}/`: the model's equations, one function each; no scenario values.",
              "- `simulate.py`: one setting of the study, computed with the package (the function Frontier Insight calls).",
              "- `experiment.py`: reads the results of every setting, computes the numbers and draws the figures.",
              f"- `{TEST_PATH}`: the plan's checks against known answers, as unit tests.",
              "- `run.py`: runs every setting, then the analysis (`python run.py`).", ""]
    return "\n".join(lines)


def _test_name(name: str, taken: set[str]) -> str:
    base = "test_" + ("_".join(re.findall(r"[a-z0-9]+", name.lower())) or "check")[:60]
    out, n = base, 2
    while out in taken:
        out, n = f"{base}_{n}", n + 1
    taken.add(out)
    return out


_TEST_HEADER = '''"""The plan's checks against known answers, as unit tests. Written by Frontier Insight from the plan; it follows the
plan each time the code changes.

    python -m pytest tests          (or, without pytest: python tests/{test_name})

Each test runs the simulation on the check's small case the way Frontier Insight does before the main run (a check of a
random simulation on as many trials as Frontier Insight ran for it, with the same seeds, so it can take as long), and compares
the number with the value the plan fixed (and the tolerance it allows). Those values are not in this folder: Frontier
Insight writes them into the quest's `.fi/checks/{values_name}` (next to `code/`) once the quest's code has run for the
last time. Run the tests inside the quest folder, or name the folder that holds that file: python tests/{test_name} --checks <folder>.
"""
import ast
import hashlib
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("FI_THRESHOLDS", {thresholds!r})

import simulate  # noqa: E402

CHECKS = json.loads({checks!r})
VALUES_NAME = {values_name!r}


def _values():
    if "--checks" in sys.argv[:-1]:
        folder = sys.argv[sys.argv.index("--checks") + 1]
    else:
        folder = str(Path(__file__).resolve().parent.parent.parent / ".fi" / "checks")
    try:
        data = json.loads((Path(folder) / VALUES_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {{}}
    return data if isinstance(data, dict) else {{}}


VALUES = _values()


def _seed(key, trial=0):
    base = int(os.environ.get("FI_REPLICATE_SEED") or 0)
    return int(hashlib.sha256(f"{{base}}|{{key}}|{{trial}}".encode("utf-8")).hexdigest()[:8], 16)


def _named(text):
    # The values a result is named by ("a=1, b=0.5"), however the numbers and the spaces are written.
    def number(v):
        try:
            return float(v)
        except ValueError:
            return v.strip()

    return {{k.strip(): number(v) for k, _, v in (("=" + p if "=" not in p else p).rpartition("=") for p in str(text).split(","))}}


def _plain(value, one=None):
    # One number for each value a run compares inside it: the one this reading is of (``one``: its place in the run's list and
    # its keys), that number when there is one, else the list of them.
    value = value.tolist() if hasattr(value, "tolist") else value
    if one and isinstance(value, dict):
        keys = [_named(k) for k in one["keys"]]
        key = next((k for k in value if _named(k) in keys), None)
        return None if key is None else value[key]  # a name for other values says nothing about this one
    value = list(value.values()) if isinstance(value, dict) else value
    if one and isinstance(value, list) and len(value) == one["of"]:
        return value[one["index"]]
    return value[0] if isinstance(value, list) and len(value) == 1 else value


def _has_value(value):
    # A trial can have no value of a result (left out, None, not a number), as the result can by its definition: it is not
    # a failed trial, and the check is on the trials that have one. An infinite number is a failure.
    if isinstance(value, (list, dict)):
        return bool(value) and all(_has_value(v) for v in (value.values() if isinstance(value, dict) else value))
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value):
        return False
    assert math.isfinite(value), "the simulation gave an infinite number"
    return True


def _spread(function):
    return lambda *values: function([v for x in values for v in (x if isinstance(x, list) else [x])])


FUNCTIONS = {{"abs": abs, "min": _spread(min), "max": _spread(max), "sum": _spread(math.fsum), "round": round, "ln": math.log,
             "pi": math.pi, **{{name: getattr(math, name) for name in (
                 "sqrt exp log log10 log2 sin cos tan asin acos atan atan2 sinh cosh tanh hypot floor ceil").split()}}}}


def _formula(text, values):
    """The number of a check's formula on what one trial returned; None when the trial has no value of a name in it."""
    if text in values:  # one returned name
        return float(values[text]) if _has_value(values[text]) else None
    used = [n.id for n in ast.walk(ast.parse(text, mode="eval")) if isinstance(n, ast.Name)
            and (n.id in values or n.id not in FUNCTIONS)]
    if not all(_has_value(values.get(n)) for n in used):
        return None
    return float(eval(text, {{"__builtins__": {{}}, **FUNCTIONS}}, {{n: values[n] for n in used}}))


def _returned(check, at):
    """What each trial of the check at one setting returned: the trials Frontier Insight ran for it, with their seeds."""
    os.environ["FI_CELL_KIND"] = "check"  # as FI calls the function for a case of a check
    case, one = at["case"], at.get("one")
    named = {{**case, **(one or {{}}).get("at", {{}})}}

    def rows(function, trials):
        for t in trials:
            yield {{**named, **{{k: _plain(v, one) for k, v in function(dict(case), t, _seed(at["key"], t)).items()}}}}

    if not hasattr(simulate, "run_trial"):
        return [{{**named, **{{k: _plain(v, one) for k, v in simulate.run_cell(dict(case)).items()}}}}]
    # With both functions the study runs only run_trial: a check that holds in every single trial runs on it, and so does any
    # other check unless run_cell really calls run_trial (its mean then comes from the study's own trials), as Frontier
    # Insight does.
    if hasattr(simulate, "run_cell") and not check["per_trial"]:
        # Counted at run time, as Frontier Insight does: run_cell counts only if it really called run_trial.
        real, calls, sums = simulate.run_trial, [0], {{}}

        def counted(*args, **kwargs):
            calls[0] += 1
            got = real(*args, **kwargs)
            for key, v in (got.items() if isinstance(got, dict) else ()):
                if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(v):
                    total, n = sums.get(key, (0.0, 0))
                    sums[key] = (total + v, n + 1)
            return got

        simulate.run_trial = counted
        try:
            got = simulate.run_cell(dict(case))
        finally:
            simulate.run_trial = real
        # ... and what it returns agrees, within the check's limit, with the mean of what those trials returned.
        if calls[0] and all(abs(v - sums[k][0] / sums[k][1]) <= check["limit"]
                            for k, v in got.items() if k in sums and isinstance(v, (int, float))):
            return [{{**named, **{{k: _plain(v, one) for k, v in got.items()}}}}]
    return list(rows(simulate.run_trial, range(check["trials"])))


def _numbers(check, at):
    """The numbers the check is judged on at one setting: one, or for a rule of every trial one for each trial."""
    if at is None:
        found = simulate.oracle()
        want = check["name"].strip().lower()
        value = next((v for k, v in found.items() if str(k).strip().lower() == want), None)
        assert value is not None, f"{{check['name']}}: simulate.oracle() does not return this check"
        return [float(value)]
    rows = _returned(check, at)
    none = f"{{check['name']}}: none of the {{len(rows)}} trial(s) has a value of {{check['measure']}}"

    def over(text):
        values = [v for v in (_formula(text, r) for r in rows) if v is not None]
        assert values, none
        return values

    if check["measure"] not in rows[0] and check.get("over_trials"):  # mean(), sd() and totals in the formula: over the trials
        got = {{}}
        keys = {{k for r in rows for k in r}}

        def adds(text, r):  # to a total: a product with a 0 in it adds 0, whatever number the trial lacks
            tried = {{_formula(text, {{**dict.fromkeys(keys, x), **{{k: v for k, v in r.items() if _has_value(v)}}}}) for x in (1.0, 2.0)}}
            return tried.pop() if len(tried) == 1 else None

        for name, (operator, text) in check["over_trials"].items():
            # the totals of one ratio are over the trials that have all of them
            beside = [check["over_trials"][other][1] for ratio in check["ratios"] if name in ratio for other in ratio]
            values = [adds(text, r) for r in rows if all(adds(t, r) is not None for t in beside)] if beside else over(text)
            assert values, none
            mean = math.fsum(values) / len(values)
            got[name] = (mean if operator == "mean" else math.fsum(values) if operator == "sum" else
                         math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1)))
        for name in check["other_names"]:
            values = over(name)
            got[name] = math.fsum(values) / len(values)
        return [_formula(check["over_text"], got)]
    if check["per_trial"]:
        return over(check["measure"])
    if check["on_means"]:
        return [_formula(check["measure"], {{n: math.fsum(over(n)) / len(over(n)) for n in check["other_names"]}})]
    values = over(check["measure"])
    return [math.fsum(values) / len(values)]


def _check(index):
    check = CHECKS[index]
    values = VALUES.get(check["name"])
    assert isinstance(values, dict) and "expected" in values and "limit" in values, (
        f"{{check['name']}}: the value this check compares with is not here (Frontier Insight keeps it in the quest's "
        f".fi/checks/{{VALUES_NAME}}, outside code/); run the tests inside the quest folder")
    check = {{**check, "expected": values["expected"], "limit": values["limit"], "trials": int(values.get("trials") or 1)}}
    for at in check["settings"] or [None]:  # a check at several settings holds at every one
        for value in _numbers(check, at):
            assert math.isfinite(value) and abs(value - check["expected"]) <= check["limit"], (
                f"{{check['name']}}: measured {{value}}, the plan expects {{check['expected']}} within {{check['limit']}}"
                + (f" (at {{at['named']}})" if len(check["settings"]) > 1 else ""))
'''


def _settings(protocol: dict[str, Any] | None, case: dict[str, Any], measure: str, paired: bool) -> list[dict[str, Any]]:
    """One setting of a check as FI calls the simulation at it (:func:`core.trial_runner.run_case_trials`): the settings the
    plan names (``named``), the whole ``case`` with those the study holds and the values each run compares inside it, and
    the ``key`` its trials' seeds come from. One entry for each of the values the case lists for what the run compares
    (:func:`core.trial_runner.readings`), with which of the run's numbers per value it reads (``one``)."""
    from . import in_run as _in_run
    from . import trial_runner as _trials
    from .optimise import complete_case

    full = complete_case(protocol, case)
    inside = {str(k): list(v) for k, v in (_in_run.of_study(protocol) or {}).items()}
    held = {k: v for k, v in full.items() if k not in inside}
    given = _trials.narrowed_to_case(_trials.case_inside(inside, full), {k: v for k, v in full.items() if k in inside})
    setting = {"named": case, "case": {**held, **given}, "key": "" if paired else _trials.cell_key(held)}
    at = _trials.readings(inside, full, measure)
    if at == [{}]:
        return [setting]

    def keys(one: dict[str, Any]) -> list[str]:
        # A number may be keyed by every factor the run is given one value of at this reading, or by those it varies over only.
        fixed = {k: one.get(k, given[k][0]) for k in given if k in one or len(given[k]) == 1}
        of_some = [c for n in range(len(fixed), 0, -1) for c in itertools.combinations(fixed, n) if set(c) & set(one)]
        return [*(_in_run.level_key({k: fixed[k] for k in c}) for c in of_some), *(str(v) for v in one.values() if len(one) == 1)]

    return [{**setting, "named": {**case, **one}, "one": {"at": one, "index": i, "of": len(at), "keys": keys(one)}}
            for i, one in enumerate(at)]


def _oracle_checks(protocol: dict[str, Any] | None, quest_root: Path | None = None) -> list[dict[str, Any]]:
    """Each check of the plan that has a number to agree with: its public part (name, settings, measure) and, under
    ``expected`` / ``limit``, the values the test compares with. ``on_means``: a formula FI reads on the names' means over
    the trials, not trial by trial (:func:`core.mc_error.statistic`); ``over_trials``: the mean(), sd() and totals a formula
    takes over the trials."""
    from . import mc_error as _mc
    from . import oracle_forms as _forms
    from .trial_runner import is_per_trial

    out = []
    means, paired = _mc.mean_names(protocol), _mc.paired(protocol, quest_root)
    for oracle in _oracle.declared(protocol):
        expected, limit, _mode = _oracle.limit_of(oracle)
        if expected is None or limit is None:
            continue
        own = _oracle.case_of(oracle)
        measure = own[1] if own else None
        form = _forms.across_form(measure) if own and _mc.reads_a_mean(oracle) else None
        names = _forms.names(form.text if form else measure) if own else []
        out.append({"name": str(oracle["name"]).strip(), "measure": measure,
                    "settings": [s for case in _oracle.settings_of(oracle, protocol) or [own[0]]
                                 for s in _settings(protocol, case, own[1], paired)] if own else [],
                    "per_trial": is_per_trial(oracle), "expected": expected, "limit": limit,
                    "other_names": [n for n in names if form is None or n not in form.aliases],
                    "on_means": bool(names) and (set(names) <= set(means) or bool(expected == 0 and _mc.shortfall_of(measure))),
                    **({"over_trials": form.aliases, "over_text": form.text, "ratios": form.ratios} if form else {})})
    return out


def _trials_run(quest_root: Path) -> dict[str, int]:
    """How many trials FI ran for each check it decided on trials, from its record of the checks (``needs/ORACLE_CHECK.json``);
    a check not in it was decided on one run."""
    try:
        judged = json.loads((quest_root / "needs" / "ORACLE_CHECK.json").read_text(encoding="utf-8"))["attempts"][-1]["judged"]
        return {str(j["name"]).strip(): int(j["mc"]["started"]) for j in judged if (j.get("mc") or {}).get("started")}
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return {}


def oracle_values(protocol: dict[str, Any] | None, trials: dict[str, int] | None = None) -> dict[str, dict[str, Any]] | None:
    """What ``tests/test_oracles.py`` compares with, by check name: ``{"expected", "limit"}``, and the number of ``trials``
    a check of a random simulation runs (:func:`_trials_run`). FI writes it outside
    ``code/`` (:func:`write_check_values`), never into the test file, and only once the quest's code has run for the
    last time.
    ``None`` when the plan has no check with a number."""
    checks = _oracle_checks(protocol)
    if not checks:
        return None
    return {c["name"]: {"expected": c["expected"], "limit": c["limit"],
                        **({"trials": n} if (n := (trials or {}).get(c["name"])) else {})} for c in checks}


def oracle_tests(protocol: dict[str, Any] | None, quest_root: Path | None = None) -> str | None:
    """``tests/test_oracles.py``: one test per check of the plan that has a number to agree with; ``None`` when there is
    none. The file names each check, its case and its measure; the values it compares with are read when it runs from
    the quest's ``.fi/checks/`` (:func:`oracle_values`), never written into it."""
    checks, names = [], []
    taken: set[str] = set()
    for check in _oracle_checks(protocol, quest_root):
        checks.append({k: v for k, v in check.items() if k not in ("expected", "limit")})
        names.append(_test_name(check["name"], taken))
    if not checks:
        return None
    thresholds = (protocol or {}).get("thresholds")
    text = _TEST_HEADER.format(test_name=TEST_NAME,
                               thresholds=json.dumps(thresholds if isinstance(thresholds, dict) else {}, sort_keys=True),
                               checks=json.dumps(checks, default=str), values_name=ORACLE_VALUES_NAME)
    for i, (name, check) in enumerate(zip(names, checks)):
        text += f"\n\ndef {name}():\n    {check['name']!r}\n    _check({i})\n"  # the check's name, as a literal
    text += ("\n\nif __name__ == \"__main__\":\n    failed = 0\n    for name, fn in [" +
             ", ".join(f"({n!r}, {n})" for n in names) + "]:\n"
             "        try:\n            fn()\n            print(\"ok  \", name)\n"
             "        except Exception as e:  # noqa: BLE001\n            failed += 1\n            print(\"FAIL\", name, e)\n"
             "    sys.exit(1 if failed else 0)\n")
    return text


def _equation_cases(code_dir: Path, protocol: dict[str, Any] | None,
                    names: dict[str, str] | None = None) -> list[dict[str, Any]]:
    from . import equation_tests as _eqt

    sources = dict(package_sources(code_dir))
    if (Path(code_dir) / "simulate.py").is_file():
        sources["simulate.py"] = (Path(code_dir) / "simulate.py").read_text(encoding="utf-8")
    return _eqt.cases(_eqt.example_rows(protocol), _eqt.locate(protocol, sources, names))


def project_files(code_dir: Path, protocol: dict[str, Any] | None, package: str,
                  names: dict[str, str] | None = None) -> dict[str, str]:
    """What FI writes into ``code/`` for the package layout: the equation list and the checks as unit tests. The values
    the tests compare with are not among them: :func:`write_check_values` writes those outside ``code/``. ``names``:
    the function the code outline names for each equation (:func:`core.equation_tests.locate`)."""
    rows = equation_map(protocol, package_sources(code_dir), names)
    files = {METHODS_NAME: methods_text(protocol, rows, package)}
    tests = oracle_tests(protocol, Path(code_dir).parent)
    if tests:
        files[TEST_PATH] = tests
    # One small test per equation, from the plan's own worked example (core/equation_tests.py).
    from . import equation_tests as _eqt

    cases = _equation_cases(code_dir, protocol, names)
    if cases:
        files[_eqt.TEST_PATH] = _eqt.test_source(cases)
    return files


def write_check_values(code_dir: Path, protocol: dict[str, Any] | None,
                       names: dict[str, str] | None = None) -> list[Path]:
    """Write what the tests of :func:`project_files` compare with (the checks' expected values and tolerances, the worked
    examples' inputs and outputs) into the quest's ``.fi/checks/``, beside ``code/`` and outside it; a file with nothing
    to hold is removed. Called once the quest's code has run for the last time (``Engine._deliver_check_values``): a
    person's copy, never what FI judges with. The files written."""
    from . import equation_tests as _eqt

    folder = _eqt.checks_dir(code_dir)
    written: list[Path] = []
    values = oracle_values(protocol, _trials_run(Path(code_dir).parent))
    path = folder / ORACLE_VALUES_NAME
    if values:
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(values, default=str, indent=1) + "\n", encoding="utf-8")
        written.append(path)
    else:
        path.unlink(missing_ok=True)
    cases = _equation_cases(code_dir, protocol, names)
    eq = _eqt.write_values(code_dir, cases)
    if eq is not None:
        written.append(eq)
    return written


def remove_check_values(code_dir: Path) -> list[Path]:
    """Remove what :func:`write_check_values` wrote: before the quest's code runs, so the expected values are not in a
    file of the quest that code can open by any path (FI judges with the values it holds in memory). The files
    removed."""
    from . import equation_tests as _eqt

    folder = _eqt.checks_dir(code_dir)
    removed = []
    for name in (ORACLE_VALUES_NAME, _eqt.VALUES_NAME):
        path = folder / name
        if path.is_file():
            path.unlink(missing_ok=True)
            removed.append(path)
    return removed


def readme_lines(package: str) -> list[str]:
    return [f"- `{package}/`: the model's equations, one function each (no scenario values); `simulate.py` uses it.",
            f"- `{TEST_PATH}`: the plan's checks against known answers, as unit tests (`python -m pytest tests`). The "
            "values they compare with are kept by Frontier Insight in the quest's `.fi/checks/`, next to this folder, so "
            "the tests run inside the quest folder (or with `--checks <that folder>`).",
            f"- `{METHODS_NAME}`: which function computes each equation of the model."]


# --- the check after the code is written -------------------------------------------------------------------------------


def _imports(source: str, package: str) -> bool:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == package for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] == package:
            return True
    return False


def check(code_dir: Path, protocol: dict[str, Any] | None, package: str,
          names: dict[str, str] | None = None) -> list[str]:
    """What the research-tool layout is missing, one plain sentence each (empty when nothing is): the package and its
    use by simulate.py, the unit tests, and the equation list with a function for every equation. ``names``: the
    function the code outline names for each equation (a function the outline names is not also asked to carry a label)."""
    code_dir = Path(code_dir)
    problems: list[str] = []
    pkg = code_dir / package
    sources = {rel: text for rel, text in package_sources(code_dir).items() if rel.startswith(f"{package}/")}
    has_function = any(_functions(ast.parse(text)) for text in sources.values() if _parses(text))
    if not (pkg / "__init__.py").is_file() or not has_function:
        problems.append(f"the model's package code/{package}/ is missing (or holds no function), so the equations are "
                        "not kept apart from the scenario")
    else:
        try:
            simulate = (code_dir / "simulate.py").read_text(encoding="utf-8")
        except OSError:
            simulate = ""
        if not _imports(simulate, package):
            problems.append(f"code/simulate.py does not use the package code/{package}/, so the equations it runs are "
                            "not the ones in the package")
    # FI writes the unit tests from the plan's checks with a number to agree with; a plan with none has none to write,
    # and that is not something the code is missing.
    tests = [p for p in (code_dir / TESTS_DIR).glob("test_*.py")] if (code_dir / TESTS_DIR).is_dir() else []
    if oracle_tests(protocol) is not None and not any(
            re.search(r"^def test_", p.read_text(encoding="utf-8", errors="replace"), re.MULTILINE) for p in tests):
        problems.append(f"there are no unit tests in code/{TESTS_DIR}/ for the plan's checks")
    if not (code_dir / METHODS_NAME).is_file():
        problems.append(f"code/{METHODS_NAME}, which says which function computes each equation, is missing")
    try:
        analysis = (code_dir / "experiment.py").read_text(encoding="utf-8")
    except OSError:
        analysis = ""
    if _imports(analysis, package):
        problems.append(f"code/experiment.py imports the model's package code/{package}/: the analysis must read only "
                        "FI's record of the trials, not compute them again")
    for rel, text in sorted(sources.items()):
        made = module_level_randomness(text)
        if made:
            problems.append(f"code/{rel} makes random numbers when it is loaded (line {', '.join(map(str, made))}), so "
                            "the seed FI gives each trial does not reach them: take the generator or the seed as an "
                            "argument instead")
    unmapped = [row["id"] for row in equation_map(protocol, sources, names) if not row["function"]]
    if unmapped:
        planned = {str(k).strip().upper() for k, v in (names or {}).items() if str(v or "").strip()}
        unlabelled = [u for u in unmapped if u.upper() not in planned]
        absent = [u for u in unmapped if u.upper() in planned]
        if unlabelled:
            problems.append(f"equation{'s' if len(unlabelled) > 1 else ''} {', '.join(unlabelled)} of the model "
                            f"{'are' if len(unlabelled) > 1 else 'is'} not labelled on a function of code/{package}/ "
                            f"(a comment such as `# {unlabelled[0]}` on or above it), so {METHODS_NAME} cannot say where "
                            f"{'they are' if len(unlabelled) > 1 else 'it is'} computed")
        if absent:
            problems.append(f"the function{'s' if len(absent) > 1 else ''} planned for equation{'s' if len(absent) > 1 else ''} "
                            f"{', '.join(absent)} of the model {'are' if len(absent) > 1 else 'is'} not in code/{package}/, "
                            f"so {METHODS_NAME} cannot say where {'they are' if len(absent) > 1 else 'it is'} computed")
    return problems


_RNG_MAKERS = {"default_rng", "RandomState", "Generator", "seed", "Random", "PRNGKey", "manual_seed", "SeedSequence"}
_RNG_OWNERS = {"random", "np.random", "numpy.random", "jax.random", "torch", "rng"}


def module_level_randomness(source: str) -> list[int]:
    """Lines of ``source`` that make or seed a random generator when the module is imported (outside every function):
    such a generator is not the one FI's per-trial seed reaches."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    lines: list[int] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
            # A default argument is made when the module is loaded, too.
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defaults = [d for d in [*stmt.args.defaults, *stmt.args.kw_defaults] if d is not None]
                lines += [n.lineno for d in defaults for n in ast.walk(d) if _makes_rng(n)]
            continue
        if _is_main_guard(stmt):
            # The guarded block runs only when the file is run by itself, not when simulate.py imports it; its else does.
            lines += [node.lineno for other in stmt.orelse for node in ast.walk(other) if _makes_rng(node)]
            continue
        lines += [node.lineno for node in ast.walk(stmt) if _makes_rng(node)]
    return sorted(set(lines))


def _is_main_guard(stmt: ast.AST) -> bool:
    """``if __name__ == "__main__":``."""
    if not isinstance(stmt, ast.If) or not isinstance(stmt.test, ast.Compare) or len(stmt.test.ops) != 1:
        return False
    sides = [stmt.test.left, *stmt.test.comparators]
    return (isinstance(stmt.test.ops[0], ast.Eq) and any(isinstance(x, ast.Name) and x.id == "__name__" for x in sides)
            and any(isinstance(x, ast.Constant) and x.value == "__main__" for x in sides))


def insert_before_main_guard(source: str, text: str) -> str:
    """``source`` with the top-level unit(s) ``text`` added where a script can still find them: just above the first
    ``if __name__ == "__main__":`` block (and the comment lines directly above it), because the guarded call runs while the
    module is being read and a ``def`` that comes after it does not exist yet. A file without such a block, or one that does
    not parse, gets ``text`` at the end."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source.rstrip("\n") + "\n\n\n" + text
    index = next((i for i, n in enumerate(tree.body) if _is_main_guard(n)), None)
    if index is None:
        return source.rstrip("\n") + "\n\n\n" + text
    lines = source.splitlines(keepends=True)
    at = tree.body[index].lineno - 1
    floor = (tree.body[index - 1].end_lineno or 0) if index else 0  # a '#' line inside the statement before is not a comment
    while at > floor and lines[at - 1].lstrip().startswith("#"):
        at -= 1
    head = "".join(lines[:at]).rstrip("\n")
    return (head + "\n\n\n" if head else "") + text.rstrip("\n") + "\n\n\n" + "".join(lines[at:])


def _makes_rng(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
    owner = ast.unparse(func.value) if isinstance(func, ast.Attribute) else ""
    return name in _RNG_MAKERS and (owner in _RNG_OWNERS or (not owner and name in {"default_rng", "RandomState"}))


_RNG_PARAMS = {"rng", "seed", "generator", "random_state", "prng"}


def fallback_rng_lines(source: str) -> set[int]:
    """Lines where a function that takes the generator or the seed as an argument (``rng``, ``seed``, ...) makes a
    generator only as the fallback for a caller that passed none: inside an ``or`` or a conditional expression that also
    reads that argument (``rng or np.random.default_rng()``, ``rng if rng is not None else ...``,
    ``default_rng(seed) if seed is not None else default_rng()``), or in the body of ``if <argument> is None:``. That is
    the shape the package is asked for, not a generator that ignores FI's seed; a generator made anywhere else in such a
    function (one that takes a seed and never uses it) is still reported. Nested functions are judged on their own."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    out: set[int] = set()

    def span(node: ast.AST) -> range:
        return range(node.lineno, (getattr(node, "end_lineno", None) or node.lineno) + 1)

    def reads(node: ast.AST, params: set[str]) -> bool:
        return any(isinstance(n, ast.Name) and n.id in params for n in ast.walk(node))

    def own_nodes(fn: ast.AST):
        """The nodes of ``fn``'s body, not those of a function (or class) defined inside it."""
        stack = list(ast.iter_child_nodes(fn))
        while stack:
            node = stack.pop()
            yield node
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                stack.extend(ast.iter_child_nodes(node))

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = {a.arg for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]} & _RNG_PARAMS
        if not params:
            continue
        for node in own_nodes(fn):
            if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) and reads(node, params):
                out.update(span(node))
            elif isinstance(node, ast.IfExp) and reads(node.test, params):
                out.update(span(node))
            elif (isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and reads(node.test, params)
                  and any(isinstance(op, (ast.Is, ast.Eq)) for op in node.test.ops)):
                for stmt in node.body:
                    out.update(span(stmt))
    return out


def _parses(text: str) -> bool:
    try:
        ast.parse(text)
    except (SyntaxError, ValueError):
        return False
    return True
