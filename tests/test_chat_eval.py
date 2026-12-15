"""The evaluation tool, without a model: its cases, and whether its judging
tells a right answer from a wrong one."""

import pytest

import chat_eval
from ncchat._host import script


def answered(case, text) -> dict:
    """What `attempt` gives when `text` is the script written for a case."""
    meta = chat_eval.META[case["ctx"]]
    shown = script.resolve(script.parse(case["view"]), meta).get("var")
    written, state = script.read(text, meta, shown)
    return {"status": "script", "script": written, "state": state}


def test_every_case_can_be_asked():
    """Each has its own name, a view its file allows, and is in the list."""
    names = [case["id"] for case in chat_eval.CASES]
    assert len(set(names)) == len(names)
    for case in chat_eval.CASES:
        meta = chat_eval.META[case["ctx"]]
        assert case["ask"].strip() and len(case["ask"]) <= 500, case["id"]
        try:
            script.resolve(script.parse(case["view"]), meta)
        except script.ScriptError as exc:
            pytest.fail(f"the view of {case['id']} is refused: {exc}")
    assert chat_eval.chosen(everything=True) == chat_eval.CASES


def test_a_right_answer_is_told_from_a_wrong_one():
    """Judged by what is left on screen. Each wrong answer is close to right."""
    for ask, right, wrong in (
            ("show me ohio", "view(region=(-85, -80.5, 38.4, 42))",
             "view(region=(60, 100, 5, 35))"),
            ("temperature at 850 hPa", "level = 5", "level = 4"),
            ("where is the maximum snow", "snow.max()", "var = snow"),
            ("move the colorbar to the right",
             'figure(colorbar="right")\npcolormesh(sst)\ncontour(skintemp, labels=True)',
             'figure(colorbar="right")\npcolormesh(sst)')):
        (case,) = [c for c in chat_eval.CASES if c["ask"] == ask]
        assert chat_eval.judge(case, answered(case, right)) == [], ask
        assert chat_eval.judge(case, answered(case, wrong)), ask
    # for what the file does not hold, the right answer is to say so
    (case,) = [c for c in chat_eval.CASES if c["ask"] == "show rainfall"]
    assert chat_eval.judge(case, {"status": "said", "error": "no rain here"}) == []
    assert chat_eval.judge(case, answered(case, "var = snow"))
