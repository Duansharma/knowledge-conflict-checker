"""Local page that shows each flagged pair side by side: python -m kcc.review"""
import argparse
import getpass
import json
import secrets
from datetime import datetime
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from .decisions import KEEP_BOTH, load_decisions, pair_key, record_decision
from .evaluate import PROBLEMS

MAX_FORM_BYTES = 10_000

STYLE = """
body { font: 16px/1.5 system-ui, sans-serif; color: #1c2430; background: #f5f6f8; margin: 0; }
main { max-width: 960px; margin: 0 auto; padding: 32px 20px; }
h1 { font-size: 26px; margin: 0; }
.pair { background: #fff; border: 1px solid #d9dde3; border-radius: 8px; padding: 20px; margin-top: 20px; }
.pair h2 { font-size: 18px; margin: 0 0 12px; }
.label { font-size: 13px; font-weight: 600; padding: 2px 8px; border-radius: 4px; margin-right: 8px; }
.conflict { background: #fde3e0; color: #8c1d13; }
.outdated { background: #fcedc8; color: #6b4700; }
.sides { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
.sides h3 { font-size: 16px; margin: 0; }
.meta, .reason { font-size: 14px; color: #566070; margin: 4px 0; }
button { font: inherit; font-size: 14px; padding: 6px 12px; border: 1px solid #8a94a3; border-radius: 6px;
  background: #fff; color: #1c2430; cursor: pointer; }
button:hover { background: #eef1f5; }
button.chosen { background: #1d5c3f; border-color: #1d5c3f; color: #fff; }
.reason { margin: 16px 0 12px; }
.decided { font-size: 14px; font-weight: 600; color: #1d5c3f; }
@media (max-width: 640px) { .sides { grid-template-columns: 1fr; } }
"""


def load_problems(path: str | Path) -> list[dict]:
    findings = json.loads(Path(path).read_text("utf-8"))
    return [f for f in findings if f["label"] in PROBLEMS]


def render_button(value: str, text: str, decision: dict | None) -> str:
    chosen = " class='chosen'" if decision and decision["keep"] == value else ""
    return f"<button name='keep' value='{escape(value)}'{chosen}>{escape(text)}</button>"


def render_side(side: dict, decision: dict | None) -> str:
    s = {key: escape(str(value)) for key, value in side.items()}
    return (f"<div><h3>{s['title']}</h3>"
            f"<p class='meta'>{s['source']}, {s['owner']}, updated {s['updated']}</p>"
            f"<p>{s['text']}</p>{render_button(side['id'], 'Keep this version', decision)}</div>")


def render_card(n: int, f: dict, decision: dict | None, token: str) -> str:
    newest_first = sorted((f["a"], f["b"]), key=lambda s: s["updated"], reverse=True)
    status = ""
    if decision:
        day = datetime.fromisoformat(decision["decided_at"]).astimezone().date()  # saved in UTC, shown in local time
        kept = {s["id"]: s["title"] for s in newest_first}.get(decision["keep"], "both versions")
        status = (f"<p class='decided'>Keeping {escape(kept)}. Decided by {escape(decision['reviewer'])} "
                  f"on {day}.</p>")
    return (f"<form class='pair' id='pair-{n}' method='post' action='/decide'>"
            f"<input type='hidden' name='token' value='{escape(token)}'>"
            f"<input type='hidden' name='a' value='{escape(f['a']['id'])}'>"
            f"<input type='hidden' name='b' value='{escape(f['b']['id'])}'>"
            f"<h2><span class='label {escape(f['label'])}'>{escape(f['label'].capitalize())}</span>"
            f"{escape(newest_first[0]['heading'])}</h2>"
            f"<div class='sides'>{''.join(render_side(s, decision) for s in newest_first)}</div>"
            f"<p class='reason'>Why it was flagged: {escape(f['reason'])}</p>"
            f"{render_button(KEEP_BOTH, 'Keep both', decision)}{status}</form>")


def render_page(problems: list[dict], decisions: dict[str, dict], token: str) -> str:
    chosen = [decisions.get(pair_key(f["a"]["id"], f["b"]["id"])) for f in problems]
    cards = [render_card(n, f, d, token) for n, (f, d) in enumerate(zip(problems, chosen), 1)]
    done = sum(d is not None for d in chosen)
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>Document conflicts</title><style>{STYLE}</style></head><body><main>"
            f"<h1>Document conflicts</h1><p>{done} of {len(problems)} decided. "
            "The newest version is on the left.</p>"
            f"{''.join(cards)}</main></body></html>")


def make_server(findings: str | Path, decisions: str | Path, reviewer: str, port: int = 8000) -> HTTPServer:
    token = secrets.token_urlsafe(32)  # other websites cannot read this, so they cannot submit the form

    class Handler(BaseHTTPRequestHandler):
        def host_is_local(self) -> bool:
            port = self.server.server_port
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self):
            if not self.host_is_local():
                return self.send_error(403)
            if self.path != "/":
                return self.send_error(404)
            body = render_page(load_problems(findings), load_decisions(decisions), token).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if not self.host_is_local():
                return self.send_error(403)
            if self.path != "/decide":
                return self.send_error(404)
            length = self.headers.get("Content-Length", "")
            if not length.isdecimal() or int(length) > MAX_FORM_BYTES:
                return self.send_error(400)
            raw = parse_qs(self.rfile.read(int(length)).decode("utf-8", "replace"))
            form = {key: values[0] for key, values in raw.items()}
            if not secrets.compare_digest(form.get("token", "").encode(), token.encode()):
                return self.send_error(403)
            a, b = form.get("a", ""), form.get("b", "")
            keys = [pair_key(f["a"]["id"], f["b"]["id"]) for f in load_problems(findings)]
            if pair_key(a, b) not in keys:
                return self.send_error(400, "Unknown pair")
            try:
                record_decision(decisions, a, b, form.get("keep", ""), reviewer)
            except ValueError:
                return self.send_error(400, "Unknown choice")
            self.send_response(303)
            self.send_header("Location", f"/#pair-{keys.index(pair_key(a, b)) + 1}")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    return HTTPServer(("127.0.0.1", port), Handler)  # this computer only


def main() -> None:
    p = argparse.ArgumentParser(prog="kcc.review", description="Review flagged documents in a browser.")
    p.add_argument("--findings", default="output/findings.json")
    p.add_argument("--decisions", default="output/decisions.json")
    p.add_argument("--reviewer", default=getpass.getuser(), help="name saved with each decision")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    if not Path(args.findings).exists():
        p.error(f"{args.findings} not found. Run python -m kcc first.")
    server = make_server(args.findings, args.decisions, args.reviewer, args.port)
    print(f"Open http://127.0.0.1:{server.server_port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
