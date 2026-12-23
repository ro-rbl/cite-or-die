from __future__ import annotations

import html
from pathlib import Path

from .models import AttemptRecord, Document, PageChunk, ResearchConfig


def render_terminal_summary(
    query: str,
    attempts: list[AttemptRecord],
    best: AttemptRecord,
    docs: list[Document],
) -> str:
    v = best.verification
    status_badge = "PASS (ZERO HALLUCINATIONS)" if v.passed else "PARTIAL (STRICT FILTER APPLIED)"
    total_wall = sum(a.wall_seconds for a in attempts)
    lines = [
        "=" * 78,
        "cite-or-die :: verified local research dossier",
        "=" * 78,
        f"Query    : {query}",
        f"Corpus   : {len(docs)} doc(s), {sum(d.page_count for d in docs)} page(s)",
        f"Result   : {status_badge}",
        f"Best try : #{best.attempt} ({best.mode})  |  Verified: {v.verified_claims}/{v.total_claims} "
        f"({v.precision * 100:.1f}%)  |  Score: {v.score:.3f}  |  Wall: {total_wall:.1f}s",
        "-" * 78,
        "Attempt Progression:",
    ]
    for a in attempts:
        av = a.verification
        flags = []
        if a.critic_used:
            flags.append("CRITIC")
        if a.duplicate:
            flags.append("DUP")
        if a.is_new_best:
            flags.append("BEST")
        if av.passed:
            flags.append("PASS")
        flag_str = " [" + ",".join(flags) + "]" if flags else ""
        lines.append(
            f"  try {a.attempt} ({a.mode:<13}) -> {av.verified_claims}/{av.total_claims} verified "
            f"({av.precision * 100:5.1f}%)  score={av.score:.3f}  wall={a.wall_seconds:5.1f}s{flag_str}"
        )
    lines.append("-" * 78)
    lines.append("Verified Claims:")
    verified_checks = [c for c in v.checks if c.verified]
    if not verified_checks:
        lines.append("  (none)")
    for chk in verified_checks:
        lines.append(f"  [OK] {chk.claim.statement}")
        lines.append(f'       [{chk.claim.doc_id}#p{chk.claim.page}] "{chk.claim.quote}"')
    rejected_checks = [c for c in v.checks if not c.verified]
    if rejected_checks:
        lines.append("-" * 78)
        lines.append(f"Rejected / Filtered Claims ({len(rejected_checks)}):")
        for chk in rejected_checks:
            lines.append(f"  [{chk.status}] {chk.claim.statement} ({chk.claim.doc_id}#p{chk.claim.page})")
    lines.append("=" * 78)
    return "\n".join(lines)


def render_progress_svg(query: str, attempts: list[AttemptRecord], best: AttemptRecord) -> str:
    width = 760
    height = 310
    pad_l, pad_r, pad_t, pad_b = 64, 30, 56, 56
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    n = max(1, len(attempts))
    bar_slot = plot_w / n
    bar_w = min(68.0, bar_slot * 0.52)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0d1117" rx="10"/>',
        '<text x="24" y="28" fill="#f0f6fc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="15" font-weight="bold">'
        "cite-or-die :: Verification Precision &amp; Score by Attempt</text>",
        f'<text x="24" y="45" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">'
        f"Best: try #{best.attempt} ({best.verification.verified_claims}/{best.verification.total_claims} verified, "
        f"{best.verification.precision * 100:.1f}% precision) — {html.escape(query[:64])}</text>",
    ]

    # Grid lines at 0%, 25%, 50%, 75%, 100%
    for pct in (0, 25, 50, 75, 100):
        y = pad_t + plot_h * (1.0 - pct / 100.0)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#8b949e" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">{pct}%</text>'
        )

    score_points: list[str] = []
    for idx, a in enumerate(attempts):
        cx = pad_l + bar_slot * (idx + 0.5)
        prec = a.verification.precision
        bar_h = plot_h * prec
        y_bar = pad_t + plot_h - bar_h
        fill = "#2ea043" if a.verification.passed else ("#d29922" if prec >= 0.5 else "#f85149")
        parts.append(
            f'<rect x="{cx - bar_w / 2:.1f}" y="{y_bar:.1f}" width="{bar_w:.1f}" height="{max(2.0, bar_h):.1f}" '
            f'fill="{fill}" rx="4" opacity="0.88"/>'
        )
        label = f"{a.verification.verified_claims}/{a.verification.total_claims}"
        parts.append(
            f'<text x="{cx:.1f}" y="{max(pad_t + 12, y_bar - 6):.1f}" text-anchor="middle" fill="#e6edf3" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11" font-weight="bold">{label}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 26}" text-anchor="middle" fill="#c9d1d9" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">Try {a.attempt}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 12}" text-anchor="middle" fill="#8b949e" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="9">{html.escape(a.mode)}</text>'
        )
        sy = pad_t + plot_h * (1.0 - max(0.0, min(1.0, a.verification.score)))
        score_points.append(f"{cx:.1f},{sy:.1f}")

    if len(score_points) >= 2:
        parts.append(
            f'<polyline fill="none" stroke="#58a6ff" stroke-width="2.5" points="{" ".join(score_points)}"/>'
        )
    for pt in score_points:
        x_s, y_s = pt.split(",")
        parts.append(f'<circle cx="{x_s}" cy="{y_s}" r="4" fill="#58a6ff" stroke="#0d1117" stroke-width="1.5"/>')

    # Legend
    parts.append(
        '<text x="515" y="28" fill="#2ea043" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">■ Verified Precision</text>'
    )
    parts.append(
        '<text x="645" y="28" fill="#58a6ff" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">● Score</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_markdown_dossier(
    query: str,
    attempts: list[AttemptRecord],
    best: AttemptRecord,
    docs: list[Document],
    config: ResearchConfig,
) -> str:
    v = best.verification
    verified = [c for c in v.checks if c.verified]
    rejected = [c for c in v.checks if not c.verified]
    lines = [
        "# Verified Research Dossier (`cite-or-die`)",
        "",
        f"**Query:** {query}",
        f"**Status:** {'PASS — 100% Deterministically Verified' if v.passed else 'PARTIAL — Unverified Claims Filtered Out'}",
        f"**Best Attempt:** #{best.attempt} (`{best.mode}`) — **{v.verified_claims}/{v.total_claims}** verified ({v.precision * 100:.1f}% precision, score `{v.score:.3f}`)",
        f"**Models:** drafter=`{config.model}`, critic=`{config.critic_model or config.model}`",
        f"**Corpus:** {len(docs)} doc(s), {sum(d.page_count for d in docs)} page(s)",
        "",
    ]
    if v.summary:
        lines.extend(["## Executive Summary", "", v.summary, ""])

    lines.extend(["## Deterministically Verified Claims", ""])
    if not verified:
        lines.append("_No claims passed strict verbatim quote verification._")
    else:
        for idx, chk in enumerate(verified, start=1):
            lines.append(f"{idx}. **{chk.claim.statement}** `[{chk.claim.doc_id}#p{chk.claim.page}]`")
            lines.append(f'   > "{chk.claim.quote}"')
            lines.append("")

    if rejected:
        lines.extend(["## Audit Appendix: Rejected Claims (Filtered Out)", ""])
        for chk in rejected:
            lines.append(
                f"- **[{chk.status}]** {chk.claim.statement} (`{chk.claim.doc_id}#p{chk.claim.page}`) — {chk.detail}"
            )
        lines.append("")

    lines.extend([
        "## Attempt Progression",
        "",
        "| Try | Mode | Verified | Precision | Score | Critic | Dup | Wall (s) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for a in attempts:
        av = a.verification
        lines.append(
            f"| {a.attempt} | `{a.mode}` | {av.verified_claims}/{av.total_claims} | "
            f"{av.precision * 100:.1f}% | {av.score:.3f} | {'yes' if a.critic_used else 'no'} | "
            f"{'yes' if a.duplicate else 'no'} | {a.wall_seconds:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_html_dossier(
    query: str,
    attempts: list[AttemptRecord],
    best: AttemptRecord,
    docs: list[Document],
    svg_chart: str,
) -> str:
    v = best.verification
    verified_html = []
    for chk in v.checks:
        if chk.verified:
            verified_html.append(
                f'<div class="claim ok">'
                f'<div class="badge ok">VERIFIED · {html.escape(chk.claim.doc_id)}#p{chk.claim.page}</div>'
                f'<div class="stmt">{html.escape(chk.claim.statement)}</div>'
                f'<blockquote>"{html.escape(chk.claim.quote)}"</blockquote>'
                f"</div>"
            )
        else:
            verified_html.append(
                f'<div class="claim bad">'
                f'<div class="badge bad">{html.escape(chk.status)} · {html.escape(chk.claim.doc_id)}#p{chk.claim.page}</div>'
                f'<div class="stmt">{html.escape(chk.claim.statement)}</div>'
                f'<div class="detail">{html.escape(chk.detail)}</div>'
                f"</div>"
            )

    rows = []
    for a in attempts:
        av = a.verification
        rows.append(
            f"<tr><td>{a.attempt}</td><td><code>{html.escape(a.mode)}</code></td>"
            f"<td>{av.verified_claims}/{av.total_claims}</td><td>{av.precision * 100:.1f}%</td>"
            f"<td>{av.score:.3f}</td><td>{'yes' if a.critic_used else 'no'}</td>"
            f"<td>{a.wall_seconds:.1f}s</td></tr>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>cite-or-die Dossier</title>
<style>
  body {{ background:#0d1117; color:#e6edf3; font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif; max-width:900px; margin:32px auto; padding:0 20px; line-height:1.5; }}
  h1,h2 {{ color:#f0f6fc; }}
  .meta {{ color:#8b949e; font-family:ui-monospace,Menlo,monospace; font-size:13px; margin-bottom:20px; }}
  .summary {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:16px; margin-bottom:20px; }}
  .claim {{ background:#161b22; border:1px solid #30363d; border-left:4px solid #2ea043; border-radius:8px; padding:14px 16px; margin-bottom:12px; }}
  .claim.bad {{ border-left-color:#f85149; opacity:0.85; }}
  .badge {{ display:inline-block; font-family:ui-monospace,Menlo,monospace; font-size:11px; padding:2px 8px; border-radius:99px; margin-bottom:6px; }}
  .badge.ok {{ background:#1b4721; color:#56d364; }}
  .badge.bad {{ background:#491b1d; color:#ff7b72; }}
  .stmt {{ font-weight:600; margin-bottom:6px; }}
  blockquote {{ margin:6px 0 0 0; padding:8px 12px; background:#0d1117; border-left:2px solid #58a6ff; color:#c9d1d9; font-family:ui-monospace,Menlo,monospace; font-size:12px; }}
  .detail {{ color:#ffa198; font-size:13px; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:12px; font-family:ui-monospace,Menlo,monospace; font-size:12px; }}
  th,td {{ border:1px solid #30363d; padding:8px; text-align:left; }}
  th {{ background:#161b22; }}
  .chart {{ margin:18px 0; }}
</style>
</head>
<body>
<h1>cite-or-die :: Verified Research Dossier</h1>
<div class="meta">Query: {html.escape(query)}<br>Corpus: {len(docs)} doc(s), {sum(d.page_count for d in docs)} page(s) · Best: try #{best.attempt} ({v.verified_claims}/{v.total_claims} verified, {v.precision * 100:.1f}%)</div>
<div class="summary"><strong>Summary:</strong> {html.escape(v.summary or 'N/A')}</div>
<div class="chart">{svg_chart}</div>
<h2>Claims &amp; Verbatim Evidence</h2>
{"".join(verified_html) or "<p>No claims parsed.</p>"}
<h2>Attempt Progression</h2>
<table>
<thead><tr><th>Try</th><th>Mode</th><th>Verified</th><th>Precision</th><th>Score</th><th>Critic</th><th>Wall</th></tr></thead>
<tbody>{"".join(rows)}</tbody>
</table>
</body>
</html>
"""


def write_all_reports(
    *,
    query: str,
    attempts: list[AttemptRecord],
    best: AttemptRecord,
    docs: list[Document],
    config: ResearchConfig,
    out_dir: Path,
) -> dict[str, Path | str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg = render_progress_svg(query, attempts, best)
    md = render_markdown_dossier(query, attempts, best, docs, config)
    html_doc = render_html_dossier(query, attempts, best, docs, svg)
    term = render_terminal_summary(query, attempts, best, docs)

    svg_path = out_dir / "chart_progress.svg"
    md_path = out_dir / "dossier.md"
    html_path = out_dir / "dossier.html"
    svg_path.write_text(svg, encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    html_path.write_text(html_doc, encoding="utf-8")

    return {
        "terminal_summary": term,
        "dossier_md": md_path,
        "dossier_html": html_path,
        "chart_svg": svg_path,
    }
