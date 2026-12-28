"""Line and marker plots written as plain TikZ pictures.

The papers include these pictures as LaTeX fragments, so the figures use
the fonts of the text and need nothing beyond TikZ itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, floor, log10

# Categorical colors in fixed order, then the inks.
COLORS = {
    "seriesA": "257DE0",
    "seriesB": "F47230",
    "seriesC": "00B894",
    "seriesD": "6A4CE2",
    "ink": "191919",
    "muted": "666666",
    "rule": "D9D9D9",
}


@dataclass
class Series:
    points: list[tuple[float, float]]
    color: str = "ink"
    mark: str | None = None  # "o", "s", "t" or "d"
    line: bool = True
    dashed: bool = False
    label: str | None = None  # entry of the legend
    end_label: str | None = None  # text next to the last point
    width: float = 0.9


@dataclass
class Panel:
    series: list[Series]
    xlabel: str = ""
    ylabel: str = ""
    title: str = ""
    xlog: bool = False
    ylog: bool = False
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    xticks: list[float] | None = None
    yticks: list[float] | None = None
    width: float = 6.0
    height: float = 4.4
    plain_xticks: bool = False  # plain numbers on a logarithmic x axis
    notes: list[tuple[float, float, str, str]] = field(default_factory=list)  # x, y, text, anchor


def nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round tick positions covering [low, high]."""
    span = high - low
    raw = span / count
    magnitude = 10.0 ** floor(log10(raw))
    step = next(m * magnitude for m in (1.0, 2.0, 2.5, 5.0, 10.0) if raw <= m * magnitude * (1 + 1e-12))
    ticks = []
    value = ceil(low / step - 1e-9) * step
    while value <= high + 1e-9 * span:
        ticks.append(round(value, 12) + 0.0)
        value += step
    return ticks


def _limits(values: list[float], log: bool) -> tuple[float, float]:
    low, high = min(values), max(values)
    if log:
        return 10.0 ** floor(log10(low) + 1e-9), 10.0 ** ceil(log10(high) - 1e-9)
    if high == low:
        high = low + 1.0
    pad = 0.06 * (high - low)
    return low - pad, high + pad


def _log_ticks(low: float, high: float) -> list[float]:
    first, last = round(log10(low)), round(log10(high))
    step = 1 if last - first <= 6 else 2
    return [10.0**k for k in range(first, last + 1, step)]


def _tick_text(value: float, log: bool) -> str:
    if log:
        return f"$10^{{{round(log10(value))}}}$"
    return f"${value:g}$"


def _mark(kind: str, x: float, y: float, color: str) -> str:
    """A filled marker with a thin white ring, so that overlapping markers stay apart."""
    ring = "draw=white, line width=0.4pt"
    if kind == "o":
        return f"\\path[fill={color}, {ring}] ({x:.3f},{y:.3f}) circle (1.9pt);"
    if kind == "s":
        return f"\\path[fill={color}, {ring}] ({x:.3f},{y:.3f}) ++(-1.7pt,-1.7pt) rectangle ++(3.4pt,3.4pt);"
    if kind == "t":
        return f"\\path[fill={color}, {ring}] ({x:.3f},{y:.3f}) ++(0,2.4pt) -- ++(-2.2pt,-3.9pt) -- ++(4.4pt,0) -- cycle;"
    if kind == "d":
        return f"\\path[fill={color}, {ring}] ({x:.3f},{y:.3f}) ++(0,2.2pt) -- ++(-1.9pt,-2.2pt) -- ++(1.9pt,-2.2pt) -- ++(1.9pt,2.2pt) -- cycle;"
    raise ValueError(kind)


def _panel(panel: Panel, x0: float, y0: float) -> list[str]:
    xs = [p[0] for s in panel.series for p in s.points]
    ys = [p[1] for s in panel.series for p in s.points]
    xlow, xhigh = panel.xlim or _limits(xs, panel.xlog)
    ylow, yhigh = panel.ylim or _limits(ys, panel.ylog)

    def to_x(value: float) -> float:
        if panel.xlog:
            return x0 + panel.width * (log10(value) - log10(xlow)) / (log10(xhigh) - log10(xlow))
        return x0 + panel.width * (value - xlow) / (xhigh - xlow)

    def to_y(value: float) -> float:
        if panel.ylog:
            return y0 + panel.height * (log10(value) - log10(ylow)) / (log10(yhigh) - log10(ylow))
        return y0 + panel.height * (value - ylow) / (yhigh - ylow)

    def inside(x: float, y: float) -> bool:
        if (panel.xlog and x <= 0.0) or (panel.ylog and y <= 0.0):
            return False
        return x0 - 1e-6 <= to_x(x) <= x0 + panel.width + 1e-6 and y0 - 1e-6 <= to_y(y) <= y0 + panel.height + 1e-6

    out = []
    xticks = panel.xticks or (_log_ticks(xlow, xhigh) if panel.xlog else [t for t in nice_ticks(xlow, xhigh) if xlow <= t <= xhigh])
    yticks = panel.yticks or (_log_ticks(ylow, yhigh) if panel.ylog else [t for t in nice_ticks(ylow, yhigh, 4) if ylow <= t <= yhigh])
    x1, y1 = x0 + panel.width, y0 + panel.height
    for tick in yticks:
        y = to_y(tick)
        out.append(f"\\draw[rule, line width=0.3pt] ({x0:.3f},{y:.3f}) -- ({x1:.3f},{y:.3f});")
        out.append(f"\\node[left, font=\\footnotesize, text=muted] at ({x0:.3f},{y:.3f}) {{{_tick_text(tick, panel.ylog)}}};")
    for tick in xticks:
        x = to_x(tick)
        out.append(f"\\draw[muted, line width=0.3pt] ({x:.3f},{y0:.3f}) -- ({x:.3f},{y0 - 0.08:.3f});")
        out.append(f"\\node[below, font=\\footnotesize, text=muted] at ({x:.3f},{y0 - 0.06:.3f}) {{{_tick_text(tick, panel.xlog and not panel.plain_xticks)}}};")
    out.append(f"\\draw[muted, line width=0.4pt] ({x0:.3f},{y0:.3f}) -- ({x1:.3f},{y0:.3f});")
    if panel.xlabel:
        out.append(f"\\node[below, font=\\small] at ({x0 + panel.width / 2:.3f},{y0 - 0.5:.3f}) {{{panel.xlabel}}};")
    if panel.ylabel:
        out.append(f"\\node[above right, font=\\small, inner xsep=0pt] at ({x0 - 0.75:.3f},{y1 + 0.05:.3f}) {{{panel.ylabel}}};")
    if panel.title:
        out.append(f"\\node[above left, font=\\small, text=muted, inner xsep=0pt] at ({x1:.3f},{y1 + 0.05:.3f}) {{{panel.title}}};")
    out.append("\\begin{scope}")
    out.append(f"\\clip ({x0 - 0.1:.3f},{y0 - 0.1:.3f}) rectangle ({x1 + 0.1:.3f},{y1 + 0.1:.3f});")
    for series in panel.series:
        points = [(to_x(x), to_y(y)) for x, y in series.points if inside(x, y)]
        if series.line and len(points) > 1:
            style = f"{series.color}, line width={series.width}pt, line join=round" + (", dash pattern=on 3pt off 2pt" if series.dashed else "")
            path = " -- ".join(f"({x:.3f},{y:.3f})" for x, y in points)
            out.append(f"\\draw[{style}] {path};")
    for series in panel.series:
        if series.mark:
            for x, y in series.points:
                if inside(x, y):
                    out.append(_mark(series.mark, to_x(x), to_y(y), series.color))
    out.append("\\end{scope}")
    for series in panel.series:
        if series.end_label:
            x, y = series.points[-1]
            out.append(f"\\node[right, font=\\footnotesize, inner xsep=3pt] at ({to_x(x):.3f},{to_y(y):.3f}) {{{series.end_label}}};")
    for x, y, text, anchor in panel.notes:
        out.append(f"\\node[{anchor}, font=\\footnotesize, text=muted] at ({to_x(x):.3f},{to_y(y):.3f}) {{{text}}};")
    return out


def picture(panels: list[Panel], columns: int = 2, spacing: tuple[float, float] = (1.7, 1.9), legend_columns: int = 3) -> str:
    """A TikZ picture with the panels on a grid and one legend below for all labeled series."""
    lines = ["\\begin{tikzpicture}[x=1cm, y=1cm]"]
    for name, code in COLORS.items():
        lines.append(f"\\definecolor{{{name}}}{{HTML}}{{{code}}}")
    rows = ceil(len(panels) / columns)
    y = 0.0
    bottoms = []
    for row in range(rows - 1, -1, -1):
        bottoms.append((row, y))
        members = panels[row * columns : (row + 1) * columns]
        y += max(p.height for p in members) + spacing[1]
    for row, bottom in bottoms:
        x = 0.0
        for panel in panels[row * columns : (row + 1) * columns]:
            lines.extend(_panel(panel, x, bottom))
            x += panel.width + spacing[0]
    entries = []
    for panel in panels:
        for series in panel.series:
            if series.label and all(series.label != e.label for e in entries):
                entries.append(series)
    column_width = (sum(p.width for p in panels[:columns]) + spacing[0] * (min(columns, len(panels)) - 1)) / legend_columns
    for index, series in enumerate(entries):
        x = (index % legend_columns) * column_width
        y = -1.35 - 0.45 * (index // legend_columns)
        if series.line:
            style = f"{series.color}, line width={series.width}pt" + (", dash pattern=on 3pt off 2pt" if series.dashed else "")
            lines.append(f"\\draw[{style}] ({x:.3f},{y:.3f}) -- ({x + 0.6:.3f},{y:.3f});")
        if series.mark:
            lines.append(_mark(series.mark, x + 0.3, y, series.color))
        lines.append(f"\\node[right, font=\\footnotesize, inner xsep=2pt] at ({x + 0.68:.3f},{y:.3f}) {{{series.label}}};")
    lines.append("\\end{tikzpicture}")
    return "\n".join(lines) + "\n"
