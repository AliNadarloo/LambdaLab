"""Vector export of the Λ-chart with rulers, and the PDF report (Matplotlib, light print style)."""

from __future__ import annotations

import math
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import numpy as np  # noqa: E402

from .. import APP_AUTHOR, CITATION, __version__  # noqa: E402
from .. import scene as sc  # noqa: E402
from ..core import rulers as ru  # noqa: E402
from .theme import LIGHT  # noqa: E402

_LS = {None: "-", "dash": (0, (4, 3)), "dot": (0, (1, 2))}
_MK = {"o": "o", "s": "s", "^": "^", "+": "+"}
FIG_W, CHART_IN, FIG_H = 7.2, 4.6, 7.7   # inches; chart radius = CHART_IN/2.44 in per unit
CHART_BOTTOM, LEGEND_BOTTOM = 2.75, 2.1


def _col(role, t):
    return t.get(role, t["text"])


def draw_chart(fig, build, transform=None, extras=None, theme=LIGHT, title=""):
    """Draw the scene into a square axes at the top of ``fig``; returns (axes, scene)."""
    h = fig.get_figheight()
    ax = fig.add_axes([(FIG_W - CHART_IN) / 2 / FIG_W, CHART_BOTTOM / h, CHART_IN / FIG_W, CHART_IN / h])
    ax.set_xlim(-1.26, 1.26)
    ax.set_ylim(-1.26, 1.26)
    ax.set_aspect("equal")
    ax.axis("off")
    pt = 2.52 / (CHART_IN * 72)                 # data units per point
    s = sc.render_scene(build, pt, transform, extras)
    for c in s.curves:
        ax.plot(np.real(c.pts), np.imag(c.pts), color=_col(c.role, theme), lw=c.width * 0.75,
                ls=_LS[c.dash], zorder=c.z * 10, solid_capstyle="round")
    for mk in s.markers:
        col = _col(mk.role, theme)
        ax.plot([mk.pos.real], [mk.pos.imag], marker=_MK.get(mk.symbol, "o"), ms=mk.size * 0.8,
                mfc=col if mk.filled else "white", mec=col, mew=1.0, ls="none", zorder=mk.z * 10)
    for lab in s.labels:
        kw = dict(color=_col(lab.role, theme), fontsize=lab.size, ha=lab.halign,
                  va={"top": "top", "center": "center", "bottom": "bottom"}[lab.valign],
                  zorder=lab.z * 10 + (5 if lab.box else 0))
        if lab.box:
            kw["bbox"] = dict(boxstyle="square,pad=0.15", fc="white", ec="none")
        ax.text(lab.pos.real, lab.pos.imag, lab.text, **kw)
    if title:
        ax.set_title(title, fontsize=9)
    legend = [(c.name, _col(c.role, theme), _LS[c.dash]) for c in s.curves if c.name]
    if legend:   # own band between chart and rulers: never on data or ruler labels
        lg = fig.add_axes([0.05, LEGEND_BOTTOM / h, 0.9, 0.55 / h])
        lg.set_xlim(0, 2)
        lg.set_ylim(0, 3)
        lg.axis("off")
        for i, (name, col, ls) in enumerate(legend[:6]):
            x0, y = (i % 2), 2.5 - (i // 2)
            lg.plot([x0 + 0.02, x0 + 0.12], [y, y], color=col, ls=ls, lw=1.4)
            lg.text(x0 + 0.15, y, name, fontsize=7, va="center")
    return ax, s


def draw_rulers(fig, bottom_in, plotted, divider=None, keys=None, d=None, theme=LIGHT):
    """Rulers of Table S1: left ones exactly as long as the chart radius; right ones linear in d."""
    h = fig.get_figheight()
    ax = fig.add_axes([0, bottom_in / h, 1, 1.9 / h])
    unit = FIG_W / (CHART_IN / 2.52)      # figure width in chart units
    ax.set_xlim(-unit / 2, unit / 2)
    ax.set_ylim(0, 6)
    ax.axis("off")
    q = ru.PlottedQuantity.MATCH if "match" in plotted else ru.PlottedQuantity.OUTPUT
    order = ru.left_layout(q)
    xl, xr = -1.30, 0.42

    def row(key, label, x0, y, col):
        r = ru.ruler(key)
        ax.plot([x0, x0 + 1], [y, y], color=col, lw=0.9)
        ax.text(x0 - 0.03, y, label, ha="right", va="center", fontsize=7, color=col)
        last_right = -1e9
        for v in r.major:
            u = float(ru.position(key, v))
            if 0 <= u <= 1:
                ax.plot([x0 + u] * 2, [y, y + 0.13], color=col, lw=0.8)
                txt = (f"$10^{{{int(round(math.log10(v)))}}}$" if key == "K" and v >= 100 else f"{v:g}")
                half = 0.5 * 0.024 * max(2, len(f"{v:g}"))       # label half-width in chart units at 6 pt
                if x0 + u - half < last_right + 0.01:              # tick labels never overlap
                    continue
                last_right = x0 + u + half
                ax.text(x0 + u, y + 0.18, txt, ha="center", va="bottom", fontsize=6, color=col)
        for v in r.minor:
            u = float(ru.position(key, v))
            if 0 <= u <= 1:
                ax.plot([x0 + u] * 2, [y, y + 0.08], color=col, lw=0.6)

    ys = [5.2 - 1.2 * i for i in range(5)]
    for i, key in enumerate(order):
        r = ru.ruler(key)
        ok = r.applies(q)
        row(key, ru.left_label(key, q), xl, ys[i], theme["ruler"][key] if ok else theme["grey"])
    for i, r in enumerate(ru.RIGHT_RULERS):
        row(r.key, r.label, xr, ys[i], theme["ruler"][r.key])
    if divider is not None:
        keys = keys or (["loss", "l360"] if q is ru.PlottedQuantity.OUTPUT else ["vswr", "loss"])
        crossed = ru.reading_line_extent(keys, q)
        top = order.index(crossed[0])
        x = xl + divider
        ax.plot([x, x], [ys[len(order) - 1] - 0.35, ys[top] + 0.1], color=theme["spec"], lw=1.0, ls=(0, (3, 2)))
        ya = ys[len(order) - 1] - 0.55
        ax.annotate("", xy=(x, ya), xytext=(xl, ya),
                    arrowprops=dict(arrowstyle="<->", color=theme["spec"], lw=1.0))
        for k in crossed:
            if k in keys:
                v = float(ru.value_at(k, divider))
                txt = f"{v:.3g} dB" if k == "loss" else f"{v:.3g}"
                ax.text(x + 0.02, ys[order.index(k)] - 0.38, txt, fontsize=6.5, color=theme["spec"],
                        bbox=dict(boxstyle="square,pad=0.2", fc="white", ec=theme["spec"], lw=0.6))
    if d is not None and math.isfinite(d):
        x = xr + min(d / ru.D_MAX, 1)
        ax.plot([x, x], [ys[-1] - 0.2, ys[0] + 0.5], color=theme["contrast"], lw=0.9, ls=(0, (3, 2)))
    return ax


def export_chart(path, build, plotted, transform=None, extras=None, divider=None, keys=None, d=None, dpi=600, title="",
                 divider_angle=-55.0, divider_circle=False):
    """PDF / SVG (vector) or PNG (600 dpi) in the light print style."""
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    if divider is not None and extras is None:
        from .chart import add_divider
        extras = lambda s: add_divider(s, divider, divider_angle, divider_circle)
    draw_chart(fig, build, transform, extras, LIGHT, title)
    draw_rulers(fig, 0.15, plotted, divider, keys, d)
    fig.savefig(path, dpi=dpi if str(path).lower().endswith(".png") else None, facecolor="white")
    plt.close(fig)


def _wrap(text, width=110):
    return "\n".join(textwrap.fill(line, width) for line in text.splitlines())


def export_report(path, state, an, input_lines, build, plotted, transform=None, extras=None, divider=None, d=None):
    """One-click report: inputs, verdict, every result with its equation, notes, chart, citation."""
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        y = 0.95
        fig.text(0.07, y, "Λ-Lab analysis", fontsize=18, weight="bold")
        fig.text(0.07, y - 0.025, f"Λ-Lab {__version__} · App made by {APP_AUTHOR}", fontsize=8, color="#555")
        y -= 0.06
        fig.text(0.07, y, "Inputs", fontsize=12, weight="bold")
        y -= 0.02
        for ln in input_lines:
            fig.text(0.09, y, ln, fontsize=8.5, family="monospace")
            y -= 0.016
        y -= 0.012
        fig.text(0.07, y, "Verdict", fontsize=12, weight="bold")
        y -= 0.022
        verdict = an.report.verdict if an.report else "check inputs"
        fig.text(0.09, y, verdict.upper(), fontsize=11, weight="bold",
                 color={"Not excluded": "#0a9a50"}.get(verdict, "#d7263d" if "Excluded" in verdict else "#c77700"))
        y -= 0.02
        fig.text(0.09, y, _wrap(an.summary, 105), fontsize=9, va="top")
        y -= 0.04
        fig.text(0.07, y, "Results (necessary conditions)", fontsize=12, weight="bold")
        y -= 0.02
        if an.report:
            for r in an.report.results:
                req = f"{r.required:.4g}" if r.required is not None and math.isfinite(r.required) else "—"
                av = f"{r.available:.4g}" if r.available is not None else "—"
                fig.text(0.09, y, f"{r.rule}: required {req} {r.unit}, element/spec {av} → {r.verdict}", fontsize=8.5)
                y -= 0.015
                fig.text(0.11, y, r.equation, fontsize=8, color="#444", family="monospace")
                y -= 0.019
            y -= 0.008
            fig.text(0.07, y, "Notes", fontsize=12, weight="bold")
            y -= 0.018
            for n in an.report.notes:
                t = _wrap("• " + n, 115)
                fig.text(0.09, y, t, fontsize=8, va="top")
                y -= 0.0135 * (t.count("\n") + 1) + 0.004
        y = max(y - 0.02, 0.1)
        fig.text(0.07, 0.07, _wrap("Each rule is a necessary condition for a fixed, linear, time-invariant passive network in "
                                   "the small-signal regime; passing does not guarantee a circuit (Paper §V, §X). "
                                   "Cite: " + CITATION, 120), fontsize=7.5, color="#333", va="top")
        pdf.savefig(fig)
        plt.close(fig)
        fig = plt.figure(figsize=(FIG_W, FIG_H))
        draw_chart(fig, build, transform, extras, LIGHT)
        draw_rulers(fig, 0.15, plotted, divider, None, d)
        pdf.savefig(fig)
        plt.close(fig)
