from types import SimpleNamespace

import pytest

from kcc.decisions import KEEP_BOTH, load_decisions, pair_key, record_decision, usable_sections


def test_no_file_means_no_decisions(tmp_path):
    assert load_decisions(tmp_path / "none.json") == {}


def test_new_decision_replaces_the_old_one(tmp_path):
    path = tmp_path / "review" / "decisions.json"
    record_decision(path, "old#x", "new#x", "new#x", "Sam")
    record_decision(path, "new#x", "old#x", KEEP_BOTH, "Lee")
    saved = load_decisions(path)
    assert list(saved) == [pair_key("old#x", "new#x")]
    assert saved[pair_key("old#x", "new#x")]["keep"] == KEEP_BOTH


@pytest.mark.parametrize("keep,reviewer", [("other#x", "Sam"), ("a#x", " ")])
def test_bad_input_is_rejected(tmp_path, keep, reviewer):
    with pytest.raises(ValueError):
        record_decision(tmp_path / "d.json", "a#x", "b#x", keep, reviewer)


@pytest.mark.parametrize("present,keep,expected", [
    (["a#x", "b#x", "c#x"], "b#x", ["b#x", "c#x"]),
    (["a#x", "b#x", "c#x"], "a#x", ["a#x", "c#x"]),
    (["a#x", "b#x", "c#x"], KEEP_BOTH, ["a#x", "b#x", "c#x"]),
    (["a#x", "c#x"], "b#x", ["a#x", "c#x"]),  # the kept version was deleted
])
def test_rejected_version_is_removed(tmp_path, present, keep, expected):
    path = tmp_path / "d.json"
    record_decision(path, "a#x", "b#x", keep, "Sam")
    sections = [SimpleNamespace(id=i) for i in present]
    assert [s.id for s in usable_sections(sections, load_decisions(path))] == expected
