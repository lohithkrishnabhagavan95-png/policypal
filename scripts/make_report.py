"""Turn logs/queries.jsonl into a single self-contained HTML report.

    python -m scripts.make_report
    # writes reports/report.html
"""
import os
import textwrap
from collections import Counter
from datetime import datetime
from html import escape

from src.reporting import read_log, summarize

OUT_DIR = os.getenv("REPORT_DIR", "reports")
OUT_FILE = os.path.join(OUT_DIR, "report.html")


def _pct(n, d):
    return f"{(100 * n / d):.0f}%" if d else "—"


def _status(r):
    if r.get("error"):
        return "error"
    return "ok" if r.get("grounded", True) else "ungrounded"


def build():
    rows = read_log()
    os.makedirs(OUT_DIR, exist_ok=True)
    if not rows:
        with open(OUT_FILE, "w", encoding="utf-8") as fh:
            fh.write("<h1>PolicyPal report</h1><p>No queries logged yet.</p>")
        print(f"No data yet. Wrote empty report to {OUT_FILE}.")
        return OUT_FILE

    s = summarize(rows)
    n = s["count"]
    node_counts = Counter(node for r in rows for node in r.get("path", []))

    def card(label, value):
        return (
            f"<div class='card'><div class='v'>{value}</div>"
            f"<div class='l'>{label}</div></div>"
        )

    cards = "".join(
        [
            card("Queries", n),
            card("Median latency", f"{s['median_ms'] / 1000:.1f} s"),
            card("p95 latency", f"{s['p95_ms'] / 1000:.1f} s"),
            card("Triggered a rewrite", _pct(s["rewrites"], n)),
            card("Used web fallback", _pct(s["web"], n)),
            card("Flagged ungrounded", _pct(s["ungrounded"], n)),
            card("Errors", s["errors"]),
        ]
    )

    node_rows = "".join(
        f"<tr><td>{node}</td><td>{cnt}</td><td>{cnt/n:.2f}</td></tr>"
        for node, cnt in node_counts.most_common()
    )

    recent = "".join(
        f"<tr><td>{r['ts'][:19].replace('T',' ')}</td>"
        f"<td>{escape(textwrap.shorten(r['question'], 90, placeholder='…'))}</td>"
        f"<td>{r.get('latency_ms','')}</td>"
        f"<td>{'yes' if r.get('retries',0)>0 else ''}</td>"
        f"<td>{'yes' if r.get('web_used') else ''}</td>"
        f"<td>{_status(r)}</td></tr>"
        for r in rows[-20:][::-1]
    )

    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PolicyPal — LLMOps report</title>
<style>
 body{{font-family:system-ui,Segoe UI,Roboto,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1a1a1a;background:#fafafa}}
 h1{{margin-bottom:.2rem}} .sub{{color:#666;margin-top:0}}
 .cards{{display:flex;flex-wrap:wrap;gap:1rem;margin:1.5rem 0}}
 .card{{background:#fff;border:1px solid #e5e5e5;border-radius:12px;padding:1rem 1.2rem;min-width:140px}}
 .card .v{{font-size:1.6rem;font-weight:700}} .card .l{{color:#666;font-size:.85rem}}
 table{{border-collapse:collapse;width:100%;background:#fff;margin:1rem 0}}
 th,td{{border:1px solid #e5e5e5;padding:.5rem .7rem;text-align:left;font-size:.9rem}}
 th{{background:#f0f0f0}}
</style></head><body>
<h1>PolicyPal — LLMOps report</h1>
<p class="sub">Generated {datetime.now():%Y-%m-%d %H:%M} · {n} queries from logs/queries.jsonl</p>
<div class="cards">{cards}</div>
<h2>Graph node frequency</h2>
<table><tr><th>Node</th><th>Total calls</th><th>Avg per query</th></tr>{node_rows}</table>
<h2>Last 20 queries</h2>
<table><tr><th>Time (UTC)</th><th>Question</th><th>Latency (ms)</th><th>Rewrote</th>
<th>Web</th><th>Status</th></tr>{recent}</table>
</body></html>"""

    with open(OUT_FILE, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"Wrote {OUT_FILE} ({n} queries).")
    return OUT_FILE


if __name__ == "__main__":
    build()
