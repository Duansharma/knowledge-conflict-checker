from datetime import date

from kcc.compare import simulate_owner
from kcc.decisions import KEEP_BOTH, pair_key, usable_sections
from kcc.ingest import Section


def section(id, year):
    return Section(id, id, id, "Drive", "Ops", date(year, 1, 1), "Rule", "Text")


def test_owner_keeps_the_newer_version_and_ignores_false_alarms():
    sections = [section("old", 2023), section("new", 2026), section("c", 2024), section("d", 2025)]
    truth = [{"label": "outdated", "a": "new", "b": "old"}, {"label": "agree", "a": "c", "b": "d"}]
    decisions = simulate_owner([("old", "new"), ("c", "d")], sections, truth)
    assert decisions[pair_key("old", "new")]["keep"] == "new"
    assert decisions[pair_key("c", "d")]["keep"] == KEEP_BOTH
    assert [s.id for s in usable_sections(sections, decisions)] == ["new", "c", "d"]
