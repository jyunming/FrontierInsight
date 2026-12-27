"""A repair's code stands beside its JSON object, in Python blocks that say what they are; the older form, code inside the
object, is still read."""

from __future__ import annotations

import json
from pathlib import Path

from core import script_reply, skeleton
from core.engine_base import PROMPTS_DIR, _repair_reply_json, _repair_script_given

OBJECT = '```json\n{"deps": ["numpy"], "patch_summary": "adds the missing step", "give_up_reason": null}\n```\n'
FUNCTION = 'def area(r):\n    """\n    The area of a disc of radius "r".\n    """\n    return 3.0 * r ** 2'
OLD = "import math\n\n\ndef area(r):\n    return r\n\n\ndef run_cell(cell):\n    return {'a': area(cell['r'])}\n"


def test_functions_written_as_plain_source_beside_the_object_are_the_repair() -> None:
    reply = f"{OBJECT}\n```python\n# functions\n{FUNCTION}\n```\n"
    for text in (reply, reply.replace("```json\n", "", 1).replace("}\n```\n", "}\n", 1), "I looked at the error.\n\n" + reply,
                 reply.replace("# functions", "# functions:"), reply.replace("# functions\n", ""), reply.rstrip().removesuffix("```")):
        got = _repair_reply_json(text, node="t")
        assert got["functions"] == FUNCTION, text
        assert got["patch_summary"] == "adds the missing step" and got["deps"] == ["numpy"], text
        made = script_reply.resolve(OLD, got.get("code"), got["functions"])
        assert made.kind == "functions" and "3.0 * r ** 2" in made.code and "import math" in made.code


def test_a_docstring_opened_with_two_quotes_inside_the_object_was_lost_and_is_not_beside_it() -> None:
    inside = json.dumps({"functions": FUNCTION, "patch_summary": "x"}).replace('\\"\\"\\"\\n    The', '\\"\\"\\n    The')
    assert script_reply.resolve(OLD, "", _repair_reply_json(inside, node="t")["functions"]).kind == "none"
    assert _repair_reply_json(json.dumps({"functions": FUNCTION, "patch_summary": "x"}), node="t")["functions"] == FUNCTION


def test_a_whole_script_and_a_package_file_have_their_own_blocks() -> None:
    reply = (f"{OBJECT}```python\n# functions\n{FUNCTION}\n```\n```python\n# code\n{OLD}```\n"
             "```python\n# file: code/disc/model.py\ndef k():  # E1\n    return 1\n```\n")
    got = _repair_reply_json(reply, node="t")
    assert got["functions"] == FUNCTION and got["code"] == OLD.strip("\n")
    assert got["package_files"] == {"disc/model.py": "def k():  # E1\n    return 1"}
    only = _repair_reply_json(OBJECT + "```python\n# file: disc/model.py\nK = 1\n```", node="t")
    assert only["package_files"] == {"disc/model.py": "K = 1"} and not only.get("functions") and not only.get("code")


def test_what_is_not_the_repair_s_code_is_not_taken() -> None:
    script = f"```python\n{OLD}```"
    assert _repair_reply_json(script, node="t") == {}  # a script with no object: the caller reads it
    two = f"{OBJECT}```python\n{FUNCTION}\n```\n```python\ndef other():\n    return 1\n```"
    assert not _repair_reply_json(two, node="t").get("functions")  # two blocks that say nothing: which one is not known
    cut = f"{OBJECT}```python\n# functions\n{FUNCTION[:-6]}("
    assert not _repair_reply_json(cut, node="t").get("functions")
    quoted = f"{OBJECT}```python\n# file: disc/model.py\nK = 1\n```\nThe old code:\n```python\n{OLD}```"
    assert not _repair_reply_json(quoted, node="t").get("functions")
    disputed = '{"oracle_change": [{"name": "a", "expected": 2}]}\n```python\n# functions\n' + FUNCTION + '\n```\n{"patch_summary": "e"}'
    assert _repair_reply_json(disputed, node="t")["oracle_change"] == [{"name": "a", "expected": 2}]
    inside = json.dumps({"functions": FUNCTION, "patch_summary": "x"}) + "\nIt was:\n```python\ndef area(r):\n    return r\n```"
    assert _repair_reply_json(inside, node="t")["functions"] == FUNCTION
    give_up = '{"patch_summary": "", "give_up_reason": "no such library"}'
    assert _repair_reply_json(give_up, node="t")["give_up_reason"] == "no such library"
    change = '{"oracle_change": [{"name": "a", "expected": 1}], "patch_summary": "the check is wrong"}'
    assert _repair_reply_json(change, node="t")["oracle_change"][0]["name"] == "a"


def test_only_a_reply_with_nothing_of_the_format_is_read_as_a_whole_script() -> None:
    def script(reply: str) -> tuple[str, list[str]]:
        return _repair_script_given(reply, _repair_reply_json(reply, node="t"))

    assert script(f"```python\n{OLD}```\nDEPS: numpy") == (OLD.strip("\n"), ["numpy"])
    # neither the functions nor a file of the package is the script, and the deps named in the object are kept
    assert script(f"{OBJECT}```python\n# functions\n{FUNCTION}\n```") == ("", ["numpy"])
    assert script(f"{OBJECT}```python\n# file: disc/model.py\n{FUNCTION}\n```") == ("", ["numpy"])
    assert script(f"{OBJECT}```python\n# code\n{OLD}```") == (OLD.strip("\n"), ["numpy"])


def test_the_request_shows_no_code_inside_the_object_and_a_derive_repair_asks_for_functions_only() -> None:
    text = (Path(PROMPTS_DIR) / "execute_reflect.md").read_text(encoding="utf-8")
    shown = json.loads(text.split("```json\n")[1].split("```")[0].replace(", ...]", "]"))
    assert not {"functions", "code"} & set(shown) and "- `# functions`:" in text and "- `# code`:" in text
    for old, _new in skeleton._REFLECT_SWAPS:
        assert old in text, old
