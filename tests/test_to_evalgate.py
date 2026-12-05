import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from to_evalgate import convert, main  # noqa: E402


def _write(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def _row(system, qid, answerable, label):
    return {"system": system, "id": qid, "answerable": answerable, "label": label, "latency_s": 1.0}


def test_correct_means_right_answer_or_declining_a_trick_question(tmp_path):
    run = _write(tmp_path, "run0.jsonl", [
        _row("docpilot", "a", True, "correct"), _row("docpilot", "b", True, "abstained"),
        _row("docpilot", "c", False, "abstained"), _row("docpilot", "d", False, "incorrect"),
    ])
    got = {r["question_id"]: (r["correct"], r["category"]) for r in convert([run])}
    assert got == {"a": (True, "answerable"), "b": (False, "answerable"),
                   "c": (True, "unanswerable"), "d": (False, "unanswerable")}


def test_each_file_is_one_run(tmp_path):
    r0 = _write(tmp_path, "r0.jsonl", [_row("plain_rag", "a", True, "correct")])
    r1 = _write(tmp_path, "r1.jsonl", [_row("plain_rag", "a", True, "incorrect")])
    out = tmp_path / "eg.jsonl"
    main([r0, r1, "--out", str(out)])
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [(r["run"], r["correct"]) for r in rows] == [(0, True), (1, False)]


def test_rejects_duplicate_answers_in_one_run(tmp_path):
    run = _write(tmp_path, "r.jsonl", [_row("docpilot", "a", True, "correct")] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        convert([run])
