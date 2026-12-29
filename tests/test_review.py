import json
import re
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pytest

from kcc.decisions import load_decisions, pair_key
from kcc.review import make_server, render_card


def side(id, updated, text="Some rule."):
    return {"id": id, "title": f"Title {id}", "heading": "Rule", "source": "Drive",
            "owner": "Ops", "updated": updated, "text": text}


@pytest.fixture
def url(tmp_path):
    path = tmp_path / "findings.json"
    path.write_text(json.dumps([
        {"label": "outdated", "reason": "Different numbers", "similarity": 0.9,
         "a": side("old", "2024-01-01", "<script>alert(1)</script>"), "b": side("new", "2026-01-01")},
        {"label": "agree", "reason": "Same", "similarity": 0.8,
         "a": side("same1", "2026-01-01"), "b": side("same2", "2026-01-01")},
    ]))
    server = make_server(path, tmp_path / "decisions.json", "Sam", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_page_shows_only_problems_newest_first(url):
    page = urlopen(url).read().decode()
    assert "0 of 1 decided" in page and "Title same1" not in page
    assert page.index("Title new") < page.index("Title old")
    assert "Drive, Ops, updated 2024-01-01" in page


def test_document_text_is_escaped(url):
    page = urlopen(url).read().decode()
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_unknown_path_is_404(url):
    with pytest.raises(HTTPError, match="404"):
        urlopen(url + "/other")


def post(url, **changes):
    token = re.search("name='token' value='([^']+)'", urlopen(url).read().decode()).group(1)
    form = {"token": token, "a": "old", "b": "new", "keep": "new", **changes}
    return urlopen(url + "/decide", urlencode(form).encode()).read().decode()


def test_choice_is_saved_and_shown(url, tmp_path):
    page = post(url)
    assert "1 of 1 decided" in page and "Keeping Title new. Decided by Sam" in page
    assert load_decisions(tmp_path / "decisions.json")[pair_key("old", "new")]["keep"] == "new"
    assert "Keeping both versions" in post(url, keep="both")


@pytest.mark.parametrize("changes,code", [
    ({"token": "wrong"}, "403"),
    ({"a": "same1", "b": "same2", "keep": "same1"}, "400"),  # a real pair, but not a problem
    ({"keep": "something else"}, "400"),
])
def test_bad_submissions_are_refused(url, tmp_path, changes, code):
    with pytest.raises(HTTPError, match=code):
        post(url, **changes)
    assert load_decisions(tmp_path / "decisions.json") == {}


def test_other_host_names_are_refused(url):
    with pytest.raises(HTTPError, match="403"):
        urlopen(Request(url, headers={"Host": "evil.example"}))


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="needs time.tzset")
def test_decision_date_is_shown_in_local_time(monkeypatch):
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    finding = {"label": "conflict", "reason": "", "a": side("x", "2026-01-01"), "b": side("y", "2026-01-02")}
    decision = {"keep": "x", "reviewer": "Sam", "decided_at": "2026-12-29T03:45:00+00:00"}
    try:
        assert "on 2026-12-28." in render_card(1, finding, decision, "token")
    finally:
        monkeypatch.undo()
        time.tzset()
