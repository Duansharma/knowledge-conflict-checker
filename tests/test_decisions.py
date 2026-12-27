import pytest

from kcc.decisions import KEEP_BOTH, load_decisions, pair_key, record_decision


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
