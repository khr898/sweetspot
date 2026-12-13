"""Self-contained HTML report, built only from saved results."""
from html import escape
from urllib.parse import quote

import plotly.graph_objects as go
from plotly.io import to_html
from plotly.offline import get_plotlyjs

from . import __version__, encoders
from .estimate import command_note, comparisons, optimum_point
from .models import VideoResult
from .terminal import COMPARISON_COLUMNS, comparison_rows, fmt_bytes, verification_line

_BG, _CARD, _GRID, _TEXT = "#0f0f1a", "#1a1a2e", "#2d4a6e", "#e0e0e0"
_BLUE, _AMBER, _PINK, _GREEN = "#7ec8e3", "#e8a838", "#e88ec0", "#4ac464"
_WHY_NOT = {
    "unreachable": "even the best quality setting did not reach the target",
    "failed": "no trustworthy measurement was possible",
}
_STYLE = f"""
body {{ background: {_BG}; color: {_TEXT}; margin: auto; max-width: 1200px; padding: 1.5rem;
       font-family: system-ui, -apple-system, 'Segoe UI', sans-serif; line-height: 1.45; }}
h1 {{ color: {_BLUE}; font-size: 1.5rem; margin: 0 0 1rem; }}
h2 {{ font-size: 1.1rem; border-bottom: 1px solid {_GRID}; padding-bottom: .3rem; }}
.card {{ background: {_CARD}; border: 1px solid {_GRID}; border-radius: 12px; padding: 1rem 1.2rem;
        margin-bottom: 1.2rem; }}
a {{ color: {_BLUE}; }}
.file {{ color: #9aa; font-size: .9rem; overflow-wrap: anywhere; }}
.verdict {{ font-size: 1.35rem; margin: .3rem 0; }}
.high {{ color: {_GREEN}; }} .medium {{ color: {_AMBER}; }} .low {{ color: #ff6b6b; }}
.banner {{ background: #5a1d1d; border: 1px solid #ff6b6b; border-radius: 8px; padding: .5rem .8rem;
          margin: .6rem 0; font-weight: 600; }}
pre {{ background: {_BG}; border-radius: 8px; padding: .8rem; white-space: pre-wrap;
      overflow-wrap: anywhere; }}
button {{ background: {_GRID}; color: {_TEXT}; border: 0; border-radius: 6px; padding: .35rem .9rem;
         cursor: pointer; }}
.scroll {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border-bottom: 1px solid {_GRID}; padding: .4rem .8rem; text-align: left; }}
footer {{ color: #889; font-size: .8rem; margin-top: 2rem; }}
"""
_COPY = ("navigator.clipboard.writeText(this.previousElementSibling.textContent)"
         ".then(()=>{this.textContent='Copied'})")


def _saving_words(result: VideoResult) -> str:
    if result.est_full_bytes is None or not result.video.video_bytes:
        return "The final size cannot be estimated for this file."
    change = 1 - result.est_full_bytes / result.video.video_bytes
    words = f"{change:.0%} smaller" if change >= 0 else f"{-change:.0%} larger than the source"
    return f"About {fmt_bytes(result.est_full_bytes)} ({words}), video only."


def _verdict(result: VideoResult, stale: bool) -> str:
    spec = encoders.get(result.encoder_key)
    decision = result.decision
    parts = [f'<div class="file">{escape(result.video.path.name)} &middot; '
             f"{escape(spec.label)}</div>"]
    if decision.optimal_q is None:
        why = _WHY_NOT.get(decision.status, decision.status)
        parts.append(f'<div class="verdict low">No recommendation: {escape(why)}.</div>')
    else:
        preset = f" with preset {escape(result.preset)}" if result.preset else ""
        parts.append(
            f'<div class="verdict">Use {spec.q_label} {escape(str(decision.optimal_q))}{preset}. '
            f'<span class="{escape(decision.confidence)}">Confidence: '
            f"{escape(decision.confidence.title())}.</span></div>"
            f"<div>{_saving_words(result)}</div>"
            f"<div>{verification_line(result)}</div>"
            "<div>Before encoding a whole library, compare source and result side by side "
            "once.</div>")
    if stale:
        parts.append('<div class="banner">The source file has changed or moved since this was '
                     "measured. These readings belong to the earlier file; run the analysis "
                     "again.</div>")
    if result.metric == "ssim":
        parts.append('<div class="banner">Low confidence: VMAF was not available, so these '
                     "readings are SSIM only.</div>")
    elif decision.optimal_q is not None and decision.confidence == "low":
        parts.append('<div class="banner">Low confidence: check this result by eye before using '
                     "it.</div>")
    if decision.warnings:
        items = "".join(f"<li>{escape(warning)}</li>" for warning in decision.warnings)
        parts.append(f"<ul>{items}</ul>")
    if result.settings.get("grain_files"):
        links = " and ".join(f'<a href="{quote(name)}">{escape(name)}</a>'
                             for name in result.settings["grain_files"])
        parts.append(f"<div>Compare by eye: {links}.</div>")
    if result.recommended_cmd and not stale:
        parts.append(f"<pre>{escape(result.recommended_cmd)}</pre>"
                     f'<button onclick="{_COPY}">Copy command</button>'
                     f'<div class="file">{command_note(result)}</div>')
    return f'<section class="card">{"".join(parts)}</section>'


def _layout(figure: go.Figure, x_title: str, y_title: str) -> go.Figure:
    figure.update_layout(template="plotly_dark", paper_bgcolor=_CARD, plot_bgcolor=_CARD,
                         height=360, margin=dict(t=30, b=50, l=60, r=30),
                         legend=dict(orientation="h", y=1.12))
    figure.update_xaxes(title_text=x_title, gridcolor=_GRID, zeroline=False)
    figure.update_yaxes(title_text=y_title, gridcolor=_GRID, zeroline=False)
    return figure


def _line(points, x, y, name, color, dash="solid") -> go.Scatter:
    # Hollow markers mark the points that did not pass.
    return go.Scatter(
        x=[x(p) for p in points], y=[y(p) for p in points], name=name, mode="lines+markers",
        line=dict(color=color, dash=dash),
        marker=dict(size=9, color=color,
                    symbol=["circle" if p.passed else "circle-open" for p in points]))


def _charts(result: VideoResult, number: int) -> str:
    spec = encoders.get(result.encoder_key)
    valid = sorted((p for p in result.points if p.valid), key=lambda p: p.q)
    ssim = result.metric == "ssim"
    unit = "SSIM x 100" if ssim else "VMAF"
    settings = result.settings
    best = optimum_point(result)

    quality = go.Figure([
        _line(valid, lambda p: p.q, lambda p: p.mean, "mean", _BLUE),
        _line(valid, lambda p: p.q, lambda p: p.worst_clip_mean, "worst clip mean", _AMBER, "dash"),
        _line(valid, lambda p: p.q, lambda p: p.worst_p5, "worst 5th percentile", _PINK, "dot")])
    if ssim and "ssim_target" in settings:
        quality.add_hline(y=settings["ssim_target"] * 100, line_color=_GREEN, line_dash="dash",
                          annotation_text=f"target {settings['ssim_target'] * 100:g}")
    elif "target_vmaf" in settings:
        target, margin = settings["target_vmaf"], settings["low_margin"]
        quality.add_hline(y=target, line_color=_GREEN, line_dash="dash",
                          annotation_text=f"target {target:g}")
        quality.add_hline(y=target - margin, line_color=_PINK, line_dash="dashdot",
                          annotation_text=f"floor {target - margin:g}")
    bitrate = go.Figure([_line(valid, lambda p: p.q, lambda p: p.bitrate_kbps, "kbps", _AMBER)])
    by_rate = sorted(valid, key=lambda p: p.bitrate_kbps)
    trade = go.Figure([_line(by_rate, lambda p: p.bitrate_kbps, lambda p: p.mean, unit, _BLUE)])
    if best:
        for figure in (quality, bitrate):
            figure.add_vline(x=best.q, line_color=_GREEN, line_dash="dot",
                             annotation_text=f"optimum {best.q}",
                             annotation_position="bottom right")
        trade.add_trace(go.Scatter(x=[best.bitrate_kbps], y=[best.mean], name="optimum",
                                   mode="markers", marker=dict(size=16, color=_GREEN,
                                                               symbol="star")))
    for point in result.points:
        if not point.valid:                   # no value to draw, only where it was tried
            quality.add_vline(x=point.q, line_color="#888", line_dash="dot",
                              annotation_text=f"q={point.q}: no reading")

    figures = (_layout(quality, spec.q_label, unit), _layout(bitrate, spec.q_label, "kbps"),
               _layout(trade, "kbps", unit))
    return "".join(
        to_html(figure, include_plotlyjs=False, full_html=False, div_id=f"chart-{number}-{i}")
        for i, figure in enumerate(figures))


def _clip_table(result: VideoResult) -> str:
    best = optimum_point(result)
    if best is None:
        return ""
    rows = "".join(
        f"<tr><td>{int(w.start // 60)}:{int(w.start % 60):02d}</td><td>{escape(w.kind)}</td>"
        f"<td>{c.mean:.2f}</td><td>{c.p5:.2f}</td><td>{c.minimum:.2f}</td>"
        f"<td>{'-' if c.psnr is None else f'{c.psnr:.1f}'}</td></tr>"
        for w, c in zip(result.windows, best.clips))
    return ('<div class="scroll"><table><tr><th>Clip starts</th><th>Kind</th><th>Mean</th>'
            "<th>5th percentile</th><th>Minimum</th><th>PSNR (dB)</th></tr>"
            f"{rows}</table></div>")


def _footer_line(result: VideoResult) -> str:
    s = result.settings
    if not s:
        return ""
    target = (f"target SSIM {s['ssim_target']:g}" if result.metric == "ssim"
              else f"target VMAF {s['target_vmaf']:g}, floor margin {s['low_margin']:g}")
    upscaled = ", upscaled-source mode" if s["upscaled_source"] else ""
    return (f"{escape(result.video.path.name)} ({escape(result.encoder_key)}): "
            f"{target}, {s['num_clips']} clips of {s['clip_duration']:g} s{upscaled}; "
            f"backend {escape(s['backend'])}, model {escape(result.model or 'none')}.")


def _comparison(group: list[VideoResult]) -> str:
    head = "".join(f"<th>{escape(name)}</th>" for name in COMPARISON_COLUMNS)
    rows = "".join("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>"
                   for row in comparison_rows(group))
    return (f'<section class="card"><h2>Preset comparison</h2><div class="file">'
            f"{escape(group[0].video.path.name)} &middot; "
            f"{escape(encoders.get(group[0].encoder_key).label)}</div>"
            f'<div class="scroll"><table><tr>{head}</tr>{rows}</table></div></section>')


def build_report(results: list[VideoResult], written: str,
                 stale: set[str] = frozenset()) -> str:
    details = "".join(
        f"<h2>{escape(r.video.path.name)} &middot; {escape(encoders.get(r.encoder_key).label)}</h2>"
        f'<section class="card">{_charts(r, number)}{_clip_table(r)}</section>'
        for number, r in enumerate(results) if r.points)
    footer = "<br>".join(_footer_line(r) for r in results)
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Video quality report</title><style>{_STYLE}</style>"
        f"<script>{get_plotlyjs()}</script></head><body><h1>Video quality report</h1>"
        f"{''.join(_comparison(g) for g in comparisons(results))}"
        f"{''.join(_verdict(r, r.fingerprint in stale) for r in results)}{details}"
        f"<footer>vqa {__version__}. Results saved {escape(written)}.<br>{footer}</footer>"
        "</body></html>")
