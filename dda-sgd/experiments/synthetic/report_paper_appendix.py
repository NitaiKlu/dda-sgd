"""Emit the LaTeX picture-environment figures and tables for the paper's experiments appendix.

The paper preambles load xcolor and amssymb but no graphics package, so the
figures are drawn with the kernel picture environment and \\qbezier segments.
Run from experiments/: python synthetic/report_paper_appendix.py > appendix.tex
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
WORKERS = (4, 9, 25, 49, 100)
GRAPHS = (("ring", "Ring"), ("torus_unique", "Torus"), ("exponential", "One-peer exponential"))
WORKER_STYLES = {
    4: ("black!75", r"\bullet"),
    9: ("blue!80!black", r"\blacksquare"),
    25: ("green!50!black", r"\blacktriangle"),
    49: ("orange!90!black", r"\blacklozenge"),
    100: ("red!80!black", r"\star"),
}
LOG_MIN, LOG_MAX = -10.0, 2.0
PANEL_WIDTH, PANEL_HEIGHT, PANEL_LEFT, PANEL_STEP = 82, 58, 22, 94


def key(row: dict) -> tuple[int, str, float, float]:
    return (int(row["workers"]), row["topology"], float(row["noise_variance"]),
            float(row["heterogeneity_variance"]))


def read(path: str) -> list[dict]:
    with open(RESULTS / path) as handle:
        return list(csv.DictReader(handle))


def curves(path: str) -> dict[tuple[str, int], dict[int, float]]:
    result: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)
    for row in read(path):
        workers, topology, noise, heterogeneity = key(row)
        if noise == 1 and heterogeneity == 1:
            result[topology, workers][int(row["block_length"])] = float(row["mean_final_error"])
    return result


def fmt(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def y_of(error: float, bottom: float) -> float:
    return bottom + (math.log10(error) - LOG_MIN) / (LOG_MAX - LOG_MIN) * PANEL_HEIGHT


def inside(error: float) -> bool:
    return math.isfinite(error) and math.log10(error) <= LOG_MAX


def runs(points: list[tuple[float, float]], bottom: float) -> list[list[tuple[float, float]]]:
    """Polylines through (x, error); finite values above the axis are cut at the top edge."""
    pieces: list[list[tuple[float, float]]] = []
    for (xa, ea), (xb, eb) in zip(points, points[1:]):
        if not (math.isfinite(ea) and math.isfinite(eb)) or not (inside(ea) or inside(eb)):
            continue
        la, lb = math.log10(ea), math.log10(eb)
        start, end = (xa, min(la, LOG_MAX)), (xb, min(lb, LOG_MAX))
        if la > LOG_MAX:
            start = (xa + (LOG_MAX - la) / (lb - la) * (xb - xa), LOG_MAX)
        if lb > LOG_MAX:
            end = (xa + (LOG_MAX - la) / (lb - la) * (xb - xa), LOG_MAX)
        start, end = [(x, y_of(10 ** value, bottom)) for x, value in (start, end)]
        if pieces and pieces[-1][-1] == start:
            pieces[-1].append(end)
        else:
            pieces.append([start, end])
    return pieces


def polyline(piece: list[tuple[float, float]], dashed: bool = False) -> str:
    if not dashed:
        return r"\ddapl" + "".join(f"({fmt(x)},{fmt(y)})" for x, y in piece)
    segments = []
    for (x0, y0), (x1, y1) in zip(piece, piece[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        count = max(1, int(length / 2.4))
        for index in range(0, count, 2):
            s, t = index / count, min(1, (index + 1) / count)
            segments.append(rf"\ddapl({fmt(x0 + s * (x1 - x0))},{fmt(y0 + s * (y1 - y0))})"
                            rf"({fmt(x0 + t * (x1 - x0))},{fmt(y0 + t * (y1 - y0))})")
    return "".join(segments)


def markers(symbol: str, points: list[tuple[float, float]], bottom: float) -> str:
    shown = [(x, y_of(e, bottom)) for x, e in points if inside(e)]
    return rf"\def\ddasym{{{symbol}}}\ddamk" + "".join(f"({fmt(x)},{fmt(y)})" for x, y in shown)


def axes(left: float, bottom: float, xticks: list[tuple[float, str]], minor: list[float],
         show_y: bool, title: str) -> list[str]:
    decade = PANEL_HEIGHT / (LOG_MAX - LOG_MIN)
    frame = (rf"\put({fmt(left)},{fmt(bottom)}){{\framebox({PANEL_WIDTH},{PANEL_HEIGHT}){{}}}}"
             rf"\multiput({fmt(left)},{fmt(bottom)})(0,{fmt(decade)}){{{int(LOG_MAX - LOG_MIN) + 1}}}{{\line(1,0){{1.5}}}}"
             rf"\put({fmt(left + PANEL_WIDTH / 2)},{fmt(bottom + PANEL_HEIGHT + 4)}){{\makebox(0,0){{\scriptsize {title}}}}}")
    ticks = "".join(rf"\put({fmt(x)},{fmt(bottom)}){{\line(0,1){{2}}}}"
                    rf"\put({fmt(x)},{fmt(bottom - 4)}){{\makebox(0,0){{\scriptsize${label}$}}}}" for x, label in xticks)
    ticks += "".join(rf"\put({fmt(x)},{fmt(bottom)}){{\line(0,1){{1}}}}" for x in minor)
    labels = "".join(rf"\put({fmt(left - 1.5)},{fmt(y_of(10.0 ** e, bottom))}){{\makebox(0,0)[r]{{\scriptsize$10^{{{e}}}$}}}}"
                     for e in range(int(LOG_MIN), int(LOG_MAX) + 1) if show_y and e % 4 == 2)
    return [frame, ticks + labels]


def block_x(block: int, left: float) -> float:
    return left + (math.log10(block) + 0.1) / 3.9 * PANEL_WIDTH


def worker_x(workers: int, left: float) -> float:
    return left + (math.log10(workers) - 0.5) / 1.6 * PANEL_WIDTH


def block_figure() -> str:
    schedules = (("Practical constant momenta", curves("dda_b_dense/best_per_block.csv")),
                 (r"Theorem~1 momenta", curves("dda_b_paper/best_per_block.csv")))
    row_height = PANEL_HEIGHT + 28
    height = 2 * row_height
    lines = [rf"\begin{{picture}}(300,{height})"]
    for row, (heading, data) in enumerate(schedules):
        bottom = (1 - row) * row_height + 8
        lines.append(rf"\put({fmt(PANEL_LEFT + (2 * PANEL_STEP + PANEL_WIDTH) / 2)},{fmt(bottom + PANEL_HEIGHT + 13)})"
                     rf"{{\makebox(0,0){{\small {heading}}}}}")
        for column, (topology, title) in enumerate(GRAPHS):
            left = PANEL_LEFT + column * PANEL_STEP
            xticks = [(block_x(b, left), label) for b, label in ((1, "1"), (10, "10"), (100, "10^2"), (1000, "10^3"))]
            minor = [block_x(m * 10 ** d, left) for d in range(4) for m in range(2, 10) if m * 10 ** d <= 5000]
            lines += axes(left, bottom, xticks, minor, column == 0, title)
            for workers in WORKERS:
                color, symbol = WORKER_STYLES[workers]
                curve = data[topology, workers]
                points = [(block_x(b, left), curve[b]) for b in sorted(curve)]
                body = "".join(polyline(piece) for piece in runs(points, bottom))
                lines.append(rf"{{\color{{{color}}}\linethickness{{.7pt}}{body}{markers(symbol, points, bottom)}}}")
    lines.append(r"\end{picture}")
    return "%\n".join(lines[:-1]) + "%\n" + lines[-1]


def comparison_series() -> dict[str, dict[tuple[str, int], float]]:
    series: dict[str, dict[tuple[str, int], float]] = defaultdict(dict)
    for row in read("dda_b_dense/comparison.csv"):
        workers, topology, noise, heterogeneity = key(row)
        if noise == 1 and heterogeneity == 1:
            series["dsgd"][topology, workers] = float(row["dsgd_error"])
            series["dat"][topology, workers] = float(row["dat_error"])
            series["constant"][topology, workers] = float(row["dda_dense_error"])
            series["constant_block"][topology, workers] = int(row["dda_dense_block_length"])
    for row in read("dda_b_paper/best_per_block.csv"):
        workers, topology, noise, heterogeneity = key(row)
        if noise == 1 and heterogeneity == 1:
            series["theorem"][topology, workers] = float(row["selected_error"])
            series["theorem_block"][topology, workers] = int(row["selected_block_length"])
    return series


COMPARISON_STYLES = (
    ("dsgd", "black!55", r"\blacksquare", False),
    ("dat", "orange!90!black", r"\blacktriangle", False),
    ("constant", "blue!80!black", r"\bullet", False),
    ("theorem", "red!75!black", r"\blacklozenge", True),
)


def comparison_figure(series: dict) -> str:
    bottom = 8
    lines = [rf"\begin{{picture}}(300,{PANEL_HEIGHT + 16})"]
    for column, (topology, title) in enumerate(GRAPHS):
        left = PANEL_LEFT + column * PANEL_STEP
        xticks = [(worker_x(m, left), str(m)) for m in WORKERS]
        lines += axes(left, bottom, xticks, [], column == 0, title)
        for name, color, symbol, dashed in COMPARISON_STYLES:
            points = [(worker_x(m, left), series[name][topology, m]) for m in WORKERS]
            body = "".join(polyline(piece, dashed) for piece in runs(points, bottom))
            lines.append(rf"{{\color{{{color}}}\linethickness{{.7pt}}{body}{markers(symbol, points, bottom)}}}")
    lines.append(r"\end{picture}")
    return "%\n".join(lines[:-1]) + "%\n" + lines[-1]


def sci(value: float) -> str:
    mantissa, exponent = f"{value:.1e}".split("e")
    if int(exponent) in (0, 1):
        return f"{value:.2g}"
    return rf"{mantissa}\cdot 10^{{{int(exponent)}}}"


def comparison_table(series: dict) -> str:
    lines = []
    for topology, title in GRAPHS:
        for index, m in enumerate(WORKERS):
            values = [series[name][topology, m] for name in ("dsgd", "dat", "constant", "theorem")]
            best = min(values)
            cells = [(rf"$\mathbf{{{sci(v)}}}$" if v == best else rf"${sci(v)}$") for v in values]
            if topology == "exponential" and m >= 49:
                cells[2] = cells[2][:-1] + r"^\dagger$"
                cells[3] = cells[3][:-1] + r"^\dagger$"
            else:
                cells[2] += rf" ({series['constant_block'][topology, m]})"
                cells[3] += rf" ({series['theorem_block'][topology, m]})"
            label = {"ring": "Ring", "torus_unique": "Torus", "exponential": "Exp."}[topology] if index == 0 else ""
            lines.append(f"{label} & {m} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1])


if __name__ == "__main__":
    series = comparison_series()
    print("% ---- block figure ----")
    print(block_figure())
    print("% ---- comparison figure ----")
    print(comparison_figure(series))
    print("% ---- comparison table ----")
    print(comparison_table(series))
