import json
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from kcc.review import make_server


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
    server = make_server(path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_page_shows_only_problems_newest_first(url):
    page = urlopen(url).read().decode()
    assert "1 to review" in page and "Title same1" not in page
    assert page.index("Title new") < page.index("Title old")
    assert "Drive, Ops, updated 2024-01-01" in page


def test_document_text_is_escaped(url):
    page = urlopen(url).read().decode()
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_unknown_path_is_404(url):
    with pytest.raises(HTTPError, match="404"):
        urlopen(url + "/other")
