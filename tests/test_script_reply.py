"""A repair of a script is asked for the functions to change; FI splices them in and keeps every other byte."""
from __future__ import annotations

import asyncio
import json
import logging
import string
import types
from pathlib import Path

import pytest

from core import code_layout
from core import finding_repair as fr
from core import script_reply as sr
from core import trial_runner as tr

OLD = '''import math

LIMIT = 3


def helper(x):
    return x + 1


def run_cell(cell, seed):
    return {"value": helper(cell["x"]) * LIMIT}


def run_trial(cell, trial_id, seed):
    return {"value": helper(cell["x"])}
'''


def test_a_reply_of_one_function_is_spliced_and_the_rest_is_byte_identical() -> None:
    new_fn = "def run_trial(cell, trial_id, seed):\n    return {'value': helper(cell['x']) * 2}\n"
    made = sr.resolve(OLD, "", new_fn)
    assert made.kind == "functions" and made.replaced == ["run_trial"]
    head = OLD[:OLD.index("def run_trial")]
    assert made.code.startswith(head), "everything before the function is untouched"
    assert made.code[len(head):].strip() == new_fn.strip()
    assert tr.repair_breaks_contract(OLD, made.code, "simulate.py") == ""


def test_a_new_helper_in_the_reply_is_added_and_a_stand_in_is_refused() -> None:
    made = sr.resolve(OLD, "", "def extra(a):\n    return a\n\ndef helper(x):\n    return x + 2\n")
    assert made.kind == "functions" and "extra" in made.replaced and "def extra" in made.code
    assert "LIMIT = 3" in made.code and "def run_cell" in made.code
    assert sr.resolve(OLD, "", "PLACEHOLDER").why, "no function: nothing is made"
    whole = sr.resolve(OLD, "PLACEHOLDER", "")
    assert whole.kind == "whole" and tr.repair_breaks_contract(OLD, whole.code, "simulate.py")


def test_a_whole_script_is_still_taken_whole_and_the_contract_judges_it() -> None:
    made = sr.resolve(OLD, OLD.replace("LIMIT = 3", "LIMIT = 4"), "")
    assert made.kind == "whole" and "LIMIT = 4" in made.code


def test_a_whole_reply_that_drops_a_helper_it_still_calls_is_refused() -> None:
    # The old failure: a reply cut short kept the entry points and lost the helper they call.
    cut = "def run_cell(cell, seed):\n    return {'value': helper(cell['x'])}\n\ndef run_trial(cell, trial_id, seed):\n    return {}\n"
    why = tr.repair_breaks_contract(OLD, cut, "simulate.py")
    assert "helper" in why
    assert tr.repair_breaks_contract(OLD, cut.replace("helper(cell['x'])", "cell['x']"), "simulate.py") == ""


@pytest.mark.asyncio
async def test_an_oracle_repair_with_one_function_changes_only_that_function(tmp_path: Path, monkeypatch) -> None:
    from tests.test_code_layout import ORACLE, _engine_with_tool

    engine, code, state = _engine_with_tool(tmp_path)
    engine._trial_mode = True
    before = (code / "simulate.py").read_text(encoding="utf-8")
    import re

    name = re.search(r"^def (run_cell|run_trial)\(", before, re.M).group(1)
    node = __import__("ast").parse(before)
    fn = next(n for n in node.body if getattr(n, "name", "") == name)
    src = "\n".join(before.splitlines()[fn.lineno - 1:fn.end_lineno]) + "\n"
    changed = src.rstrip("\n") + "\n    _repaired = 1\n"

    async def answer(prompt, **kw):  # noqa: ANN001
        return json.dumps({"functions": changed, "patch_summary": "one function"})

    monkeypatch.setattr(engine, "_chat", answer)
    new, failed, outcome = await engine._repair_script_for_oracle(state, code / "simulate.py", [ORACLE], ["off"], passing=[])
    assert outcome == "applied" and not failed
    assert new == before.replace(src, changed)
    assert (code / "simulate.py").read_text(encoding="utf-8") == before.replace(src, changed)


def test_a_reply_with_functions_and_a_script_keeps_the_imports_and_constants_of_both() -> None:
    old = "import os\n\nX = 1\n\n\ndef a(p):\n    return 1\n\n\ndef b():\n    return 2\n"
    made = sr.resolve(old, "import math\nY = 5\n\ndef b():\n    return math.pi\n", "def b():\n    return math.pi\n")
    assert made.kind == "functions" and "import math" in made.code and "Y = 5" in made.code
    assert "def a(p):\n    return 1" in made.code and made.code.count("def b") == 1
    clash = sr.resolve(old, "def b():\n    return 1\n", "def b():\n    return 3\n")
    assert clash.code == "" and "`b`" in clash.why and "differ" in clash.why


def test_a_dropped_helper_is_found_though_another_function_defines_a_name_like_it() -> None:
    old = "def helper(x):\n    return x\n\n\ndef run_cell(cell, seed):\n    return helper(cell)\n"
    # `helper` is a nested def and a parameter in OTHER functions; the one the call reaches is gone
    new = ("def other(helper):\n    return helper\n\n\ndef third():\n    def helper(y):\n        return y\n    return helper\n\n\n"
           "def run_cell(cell, seed):\n    return helper(cell)\n")
    assert "helper" in tr.repair_breaks_contract(old, new, "simulate.py")
    own = "def run_cell(cell, seed):\n    def helper(y):\n        return y\n    return helper(cell)\n"
    assert tr.repair_breaks_contract(old, own, "simulate.py") == "", "a helper bound in its own scope is fine"


def test_a_reply_with_functions_and_a_script_keeps_its_classes_constants_and_main_block() -> None:
    old = "import os\n\nX = 1\n\n\ndef a(p):\n    return 1\n\n\ndef b():\n    return 2\n\n\nif __name__ == '__main__':\n    a(1)\n"
    code = ("import math\nX = 2\n\n\n@register\nclass Box:\n    size = 3\n\n\ndef b():\n    return math.pi\n\n\n"
            "if __name__ == '__main__':\n    a(2)\n")
    made = sr.resolve(old, code, "def b():\n    return math.pi\n")
    assert made.kind == "functions"
    assert "@register\nclass Box:\n    size = 3" in made.code, "a class with its decorator"
    assert "X = 2" in made.code and "X = 1" not in made.code, "an updated constant replaces the old one"
    assert "a(2)" in made.code and "a(1)" not in made.code and made.code.count("__main__") == 1
    compile(made.code, "x", "exec")


def test_a_dropped_helper_is_judged_by_pythons_own_scopes() -> None:
    old = "def helper(x):\n    return x\n\n\ndef run_cell(cell, seed):\n    return helper(cell)\n"
    imported = "from helper_mod import helper\n\n\ndef run_cell(cell, seed):\n    return helper(cell)\n"
    assert tr.repair_breaks_contract(old, imported, "simulate.py") == "", "a name imported at the top is bound"
    shadowed = "def run_cell(cell, seed):\n    xs = [helper for helper in cell]\n    return helper(0)\n"
    assert "helper" in tr.repair_breaks_contract(old, shadowed, "simulate.py"), "a comprehension's variable binds only inside it"
    in_class = "class K:\n    value = helper(1)\n\n\ndef run_cell(cell, seed):\n    return 0\n"
    assert "helper" in tr.repair_breaks_contract(old, in_class, "simulate.py")
GUARDED_SCRIPT = """import math


def main():
    return math.sqrt(helper(4))


if __name__ == "__main__":
    main()
"""

def _runs_without_name_error(tmp_path: Path, code: str) -> None:
    import runpy

    path = tmp_path / "script_under_test.py"
    path.write_text(code, encoding="utf-8")
    runpy.run_path(str(path), run_name="__main__")  # a NameError here is the failure


def test_a_constant_the_reply_adds_goes_before_the_main_block(tmp_path: Path) -> None:
    script = "SCALE = 3\n\n\ndef main():\n    return SCALE * 2\n\n\nif __name__ == \"__main__\":\n    main()\n"
    old = GUARDED_SCRIPT.replace("math.sqrt(helper(4))", "math.sqrt(4)")
    made = sr.resolve(old, script, "def main():\n    return SCALE * 2\n")
    assert made.why == "" and "SCALE = 3" in made.code
    assert made.code.index("SCALE = 3") < made.code.index('if __name__ == "__main__":')
    _runs_without_name_error(tmp_path, made.code)


BROKEN = OLD.replace("    return x + 1\n", "    if all(v:\n        = None) else None:\n        pass\n    return x + 1\n")
MENDED = "def helper(x):\n    return x + 2\n"


def test_a_function_python_cannot_read_is_replaced_by_the_replys_and_the_rest_stays() -> None:
    made = sr.resolve(BROKEN, "", MENDED)
    assert made.kind == "functions" and "helper" in made.replaced
    assert made.code == OLD.replace("return x + 1", "return x + 2")


def test_a_reply_that_leaves_the_unreadable_function_out_is_told_which_one_to_give() -> None:
    made = sr.resolve(BROKEN, "", "def run_trial(cell, trial_id, seed):\n    return {}\n")
    assert made.kind == "none" and "give `helper` whole as well" in made.why


def test_an_unreadable_function_keeps_its_parameters() -> None:
    made = sr.resolve(BROKEN, "", "def helper(y):\n    return y\n")
    assert made.kind == "none" and "must keep its parameters (x)" in made.why


def test_a_fault_outside_every_function_asks_for_the_whole_file() -> None:
    made = sr.resolve(OLD.replace("LIMIT = 3", "LIMIT = = 3"), "", MENDED)
    assert made.kind == "none" and made.why.endswith("give the whole file")


def test_a_repair_of_a_file_python_cannot_read_is_judged_on_what_else_it_changes() -> None:
    issue = {"id": "F-1", "quantity": "value", "headline": "the run returns no value"}
    whole = OLD.replace("return x + 1", "return x + 2").replace('helper(cell["x"])}', 'helper(cell["x"]) + 1}')
    old = fr.mended(BROKEN, whole)[0]
    assert fr.outside_scope(old, whole, issue) == ""  # the mended function is no change of the finding's
    wide = whole.replace("* LIMIT", "/ LIMIT").replace("LIMIT = 3", "LIMIT = 4")
    assert fr.outside_scope(fr.mended(BROKEN, wide)[0], wide, issue)  # what else it changes is still held to the rules


def test_the_later_checks_still_hold_a_repair_of_a_file_python_cannot_read() -> None:
    fine = BROKEN.replace("    if all(v:\n        = None) else None:\n        pass\n", "")
    assert tr.repair_breaks_contract(BROKEN, fine, "simulate.py") == ""
    # a function the old file had, gone from the reply: seen as it is when the old file can be read
    whole = BROKEN.replace("def run_trial", "def spare():\n    return 0\n\n\ndef run_trial")
    lost = fine.replace('helper(cell["x"])}', "spare()}")
    assert "calls spare" in tr.repair_breaks_contract(whole, lost, "simulate.py")
    assert code_layout.dropped_functions(whole, fine) == ["spare"]


def test_a_reply_is_cut_at_the_lines_python_counts() -> None:
    reply = 'NOTE = "p\u2028q\x0c"\n\n' + "def helper(x):\n    y = x * 2\n    return y\n"
    assert "    y = x * 2\n    return y\n" in sr.resolve(BROKEN, "", reply).code
    assert "    y = x * 2\n    return y\n" in sr.resolve(OLD, "", reply).code


@pytest.mark.parametrize("line, why", [("def helper(x): return x +", "must keep its parameters (x)"),
                                       ("def helper(x, y=):\n    return x", "cannot be read: give the whole file")])
def test_parameters_are_held_when_the_def_line_itself_is_broken(line: str, why: str) -> None:
    broken = OLD.replace("def helper(x):\n    return x + 1", line)
    assert why in sr.resolve(broken, "", "def helper(a, b, c):\n    return a\n").why


def test_a_whole_script_that_leaves_out_the_unreadable_helper_it_still_calls_is_refused() -> None:
    lost = OLD.replace("def helper(x):\n    return x + 1\n\n\n", "")
    assert "calls helper" in tr.repair_breaks_contract(BROKEN, lost, "simulate.py")


BEGUN_TWICE = OLD.replace("    return x + 1\n", "    if all(x:\n        = None) else None:\n        pass\n    return x + 1\n")


def _mend(source: str, *replies: str) -> tuple[str, str, list[str]]:
    asked: list[str] = []

    async def ask(prompt: str) -> str:
        asked.append(prompt)
        return replies[min(len(asked), len(replies)) - 1]

    template = string.Template((Path(__file__).parent.parent / "agents" / "unreadable_code.md").read_text(encoding="utf-8"))
    made, why = asyncio.run(sr.mend(source, "experiment.py", ask, template))
    return made, why, asked


def test_a_function_python_cannot_read_is_asked_for_alone_and_the_rest_stays() -> None:
    made, why, asked = _mend(BEGUN_TWICE, "```python\ndef helper(x):\n    return x + 1\n```")
    assert (made, why, len(asked)) == (OLD, "", 1)
    assert "= None) else None:" in asked[0] and "line 7" in asked[0] and "`run_cell`" in asked[0]
    assert "helper(cell" not in asked[0], "only the broken function is shown"


def test_a_script_python_can_read_costs_no_request() -> None:
    assert _mend(OLD, "") == (OLD, "", [])


@pytest.mark.parametrize("reply", ["no code", "```python\ndef helper(x:\n    return\n```",
                                   "```python\ndef helper(x, y):\n    return x + 1\n```"])
def test_a_reply_that_does_not_mend_it_leaves_the_script_and_says_why(reply: str) -> None:
    made, why, asked = _mend(BEGUN_TWICE, reply)
    assert made == BEGUN_TWICE and "line 7" in why and len(asked) == sr.MEND_ASKS


def test_the_engine_mends_the_scripts_on_disk_before_they_are_read(tmp_path: Path) -> None:
    from core.engine_code import CodeStageMixin

    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "simulate.py").write_text(OLD, encoding="utf-8")
    (tmp_path / "code" / "experiment.py").write_text(BEGUN_TWICE, encoding="utf-8")

    async def chat(prompt: str, node: str) -> str:
        return "```python\ndef helper(x):\n    return x + 1\n```"

    engine = types.SimpleNamespace(quest_root=tmp_path, _chat=chat, _log=logging.getLogger("t"),
                                   _prompts={"unreadable_code": string.Template("$script $problem $function_block $others")})
    assert asyncio.run(CodeStageMixin._mend_unreadable(engine, "execute")) == ["experiment.py"]
    assert (tmp_path / "code" / "experiment.py").read_text(encoding="utf-8") == OLD


def test_two_broken_functions_are_asked_for_together_and_the_line_ends_of_the_file_stay(tmp_path: Path) -> None:
    from core.engine_code import CodeStageMixin

    two = BEGUN_TWICE.replace('    return {"value": helper(cell["x"]) * LIMIT}\n', '    return {"value": helper(cell["x"] * LIMIT}\n')
    (tmp_path / "code").mkdir()
    path = tmp_path / "code" / "simulate.py"
    path.write_bytes(two.replace("\n", "\r\n").encode())
    asked: list[str] = []

    async def chat(prompt: str, node: str) -> str:
        asked.append(prompt)
        return ('```python\ndef helper(x):\n    return x + 1\n\n\ndef run_cell(cell, seed):\n'
                '    return {"value": helper(cell["x"]) * LIMIT}\n```')

    engine = types.SimpleNamespace(quest_root=tmp_path, _chat=chat, _log=logging.getLogger("t"),
                                   _prompts={"unreadable_code": string.Template("$script $problem $function_block $others")})
    assert asyncio.run(CodeStageMixin._mend_unreadable(engine, "execute")) == ["simulate.py"]
    assert path.read_bytes() == OLD.replace("\n", "\r\n").encode() and len(asked) == 1
    assert "def helper" in asked[0] and "def run_cell" in asked[0]


def test_a_file_fi_writes_itself_is_never_sent_to_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from core import analysis_frame
    from core.engine_code import CodeStageMixin

    (tmp_path / "code").mkdir()
    path = tmp_path / "code" / "experiment.py"
    path.write_text(BEGUN_TWICE, encoding="utf-8")
    monkeypatch.setattr(analysis_frame, "is_fis", lambda text: True)
    engine = types.SimpleNamespace(quest_root=tmp_path, _log=logging.getLogger("t"))  # it has no model to ask
    assert asyncio.run(CodeStageMixin._mend_unreadable(engine, "execute")) == []
    assert path.read_text(encoding="utf-8") == BEGUN_TWICE
