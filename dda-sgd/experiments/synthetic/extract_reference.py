"""Extract DSGD or DAT-SGD paths from the original vector PDFs in the arXiv source archive.

Requires optional pymupdf; this is independent of the experiment dependencies.
The figures are published plotted data, not the authors' raw logs.
"""

import argparse
from pathlib import Path

import numpy as np
import pymupdf

from .run import write_csv


SCENARIOS = ((1, 1), (1, 10), (10, 1), (10, 10))
TOPOLOGY_COLORS = {
    "ring": np.array([0.2980392, 0.4470588, 0.6901961]),
    "torus": np.array([0.3333333, 0.6588235, 0.4078431]),
    "exponential": np.array([0.7686275, 0.3058824, 0.3215686]),
}


def axes_rectangles(drawings):
    axes = [drawing["rect"] for drawing in drawings
            if len(drawing["items"]) == 1 and drawing["items"][0][0] == "re"
            and 150 < drawing["rect"].width < 250 and 100 < drawing["rect"].height < 200
            and drawing["fill"] == (1, 1, 1)]
    if len(axes) != 4:
        raise ValueError(f"Expected four axes, found {len(axes)}")
    return sorted(axes, key=lambda axis: (round(axis.y0), axis.x0))


def grid_coordinates(drawings, axis):
    horizontal, vertical = [], []
    for drawing in drawings:
        color = drawing["color"]
        if not color or max(color) - min(color) > 0.01 or not 0.6 < color[0] < 0.8:
            continue
        if len(drawing["items"]) != 1 or drawing["items"][0][0] != "l":
            continue
        start, end = drawing["items"][0][1:]
        if abs(start.y - end.y) < 0.001 and abs(start.x - axis.x0) < 1 and abs(end.x - axis.x1) < 1:
            if axis.y0 - 0.01 <= start.y <= axis.y1 + 0.01:
                horizontal.append(start.y)
        if abs(start.x - end.x) < 0.001 and abs(min(start.y, end.y) - axis.y0) < 1:
            if axis.x0 - 0.01 <= start.x <= axis.x1 + 0.01:
                vertical.append(start.x)
    return np.asarray(sorted(horizontal)), np.asarray(sorted(vertical))


def path_points(drawing):
    items = drawing["items"]
    if any(item[0] != "l" for item in items):
        raise ValueError("Expected a polyline")
    return np.asarray([tuple(items[0][1]), *[tuple(item[2]) for item in items]])


def extract(figures: Path, output: Path, algorithm: str = "dsgd") -> None:
    if algorithm not in ("dsgd", "dat_sgd"):
        raise ValueError("unknown algorithm")
    output.mkdir(parents=True, exist_ok=True)
    final_rows, curve_rows = [], []
    with pymupdf.open(figures / "plot_n_nodes_ablation.pdf") as document:
        drawings = document[0].get_drawings()
        for axis, (noise, heterogeneity) in zip(axes_rectangles(drawings), SCENARIOS):
            ygrid, xgrid = grid_coordinates(drawings, axis)
            top_exponent = -1 if heterogeneity == 10 else -2
            coefficients = np.polyfit(ygrid, top_exponent - np.arange(len(ygrid)), 1)
            if len(xgrid) != 5 or len(ygrid) != (6 if heterogeneity == 10 else 5):
                raise ValueError("Unexpected Figure 1 tick layout")
            for topology, color in TOPOLOGY_COLORS.items():
                matching = [drawing for drawing in drawings if drawing["color"]
                            and np.linalg.norm(np.asarray(drawing["color"]) - color) < 1e-5
                            and (drawing["dashes"] != "[] 0") == (algorithm == "dsgd") and len(drawing["items"]) == 4
                            and drawing["rect"].width > 180 and axis.contains(drawing["rect"])]
                if len(matching) != 1:
                    raise ValueError(f"Expected one {algorithm} line for {topology}, {noise}, {heterogeneity}")
                points = path_points(matching[0])
                np.testing.assert_allclose(points[:, 0], xgrid, atol=1e-3)
                for workers, point in zip((4, 9, 25, 49, 100), points):
                    final_rows.append({"workers": workers, "topology": topology, "noise_variance": noise,
                                       "heterogeneity_variance": heterogeneity,
                                       "paper_error": 10 ** np.polyval(coefficients, point[1])})
    write_csv(output / f"figure1_{algorithm}.csv", final_rows)
    for topology, color in TOPOLOGY_COLORS.items():
        with pymupdf.open(figures / f"least_squares_curves_{topology}.pdf") as document:
            drawings = document[0].get_drawings()
            for axis, (noise, heterogeneity) in zip(axes_rectangles(drawings), SCENARIOS):
                ygrid, xgrid = grid_coordinates(drawings, axis)
                if len(ygrid) != 8 or len(xgrid) != 6:
                    raise ValueError("Unexpected Appendix E tick layout")
                ycoeff = np.polyfit(ygrid, 1 - np.arange(8), 1)
                xcoeff = np.polyfit(xgrid, np.arange(6), 1)
                matching = [drawing for drawing in drawings if drawing["color"]
                            and max(drawing["color"]) - min(drawing["color"]) > 0.2
                            and (drawing["dashes"] != "[] 0") == (algorithm == "dsgd") and drawing["width"] == 2
                            and drawing["rect"].width > 180 and axis.contains(drawing["rect"])]
                matching.sort(key=lambda drawing: max(drawing["color"]), reverse=True)
                if len(matching) != 3:
                    raise ValueError(f"Expected three {algorithm} curves for {topology}, {noise}, {heterogeneity}")
                for workers, drawing in zip((9, 25, 100), matching):
                    points = path_points(drawing)
                    for point in points:
                        curve_rows.append({"workers": workers, "topology": topology, "noise_variance": noise,
                                           "heterogeneity_variance": heterogeneity,
                                           "iteration": 10 ** np.polyval(xcoeff, point[0]),
                                           "paper_error": 10 ** np.polyval(ycoeff, point[1])})
    write_csv(output / f"appendix_{algorithm}_curves.csv", curve_rows)
    print(f"Extracted {len(final_rows)} final points and {len(curve_rows)} curve vertices to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--algorithm", choices=("dsgd", "dat_sgd"), default="dsgd")
    args = parser.parse_args()
    extract(args.figures, args.output, args.algorithm)
