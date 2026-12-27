"""Local page that shows each flagged pair side by side: python -m kcc.review"""
import argparse
import json
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .evaluate import PROBLEMS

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
@media (max-width: 640px) { .sides { grid-template-columns: 1fr; } }
"""


def load_problems(path: str | Path) -> list[dict]:
    findings = json.loads(Path(path).read_text("utf-8"))
    return [f for f in findings if f["label"] in PROBLEMS]


def render_side(side: dict) -> str:
    s = {key: escape(str(value)) for key, value in side.items()}
    return (f"<div><h3>{s['title']}</h3>"
            f"<p class='meta'>{s['source']}, {s['owner']}, updated {s['updated']}</p>"
            f"<p>{s['text']}</p></div>")


def render_page(problems: list[dict]) -> str:
    cards = []
    for f in problems:
        newest_first = sorted((f["a"], f["b"]), key=lambda s: s["updated"], reverse=True)
        cards.append(
            f"<section class='pair'><h2><span class='label {escape(f['label'])}'>"
            f"{escape(f['label'].capitalize())}</span>{escape(newest_first[0]['heading'])}</h2>"
            f"<div class='sides'>{''.join(map(render_side, newest_first))}</div>"
            f"<p class='reason'>Why it was flagged: {escape(f['reason'])}</p></section>")
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>Document conflicts</title><style>{STYLE}</style></head><body><main>"
            f"<h1>Document conflicts</h1><p>{len(problems)} to review. The newest version is on the left.</p>"
            f"{''.join(cards)}</main></body></html>")


def make_server(findings: str | Path, port: int = 8000) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                return self.send_error(404)
            body = render_page(load_problems(findings)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return HTTPServer(("127.0.0.1", port), Handler)  # this computer only


def main() -> None:
    p = argparse.ArgumentParser(prog="kcc.review", description="Review flagged documents in a browser.")
    p.add_argument("--findings", default="output/findings.json")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    if not Path(args.findings).exists():
        p.error(f"{args.findings} not found. Run python -m kcc first.")
    server = make_server(args.findings, args.port)
    print(f"Open http://127.0.0.1:{server.server_port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
