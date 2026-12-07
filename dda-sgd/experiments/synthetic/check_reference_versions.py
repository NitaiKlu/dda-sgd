"""Check the Figure 1 vector data in the arXiv and official ICML PDFs.

Requires the optional reference-extraction dependency, pymupdf. This check is
specific to the published layout and rejects unexpected path counts.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pymupdf


def figure_paths(path):
    with pymupdf.open(path) as document:
        page = document[7]
        if "Least Squares on Synthetic Data" not in page.get_text():
            raise ValueError("Expected the synthetic experiment and Figure 1 on page 8")
        paths = []
        for drawing in page.get_drawings():
            color, rectangle, items = drawing["color"], drawing["rect"], drawing["items"]
            if color and max(color) - min(color) > .2 and len(items) == 4 and all(item[0] == "l" for item in items) and 60 < rectangle.width < 90:
                paths.append((color, drawing["dashes"], [tuple(items[0][1]), *[tuple(item[2]) for item in items]]))
        if len(paths) != 24:
            raise ValueError(f"Expected 24 Figure 1 data paths, got {len(paths)}")
        return paths


def check(arxiv, conference, output):
    maximum_difference = 0.
    for first, second in zip(figure_paths(arxiv), figure_paths(conference)):
        if first[:2] != second[:2]:
            raise ValueError("Figure 1 path styles/order differ between versions")
        maximum_difference = max(maximum_difference, *(abs(a - b) for p, q in zip(first[2], second[2]) for a, b in zip(p, q)))
    if maximum_difference > 1e-6:
        raise ValueError(f"Figure 1 data coordinates differ by {maximum_difference} PDF points")
    result = {"figure": "Figure 1", "data_polylines_checked": 24,
              "maximum_coordinate_difference_points": maximum_difference,
              "arxiv_pdf": arxiv.name, "conference_pdf": conference.name,
              "pdf_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (arxiv, conference)}}
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arxiv_pdf", type=Path)
    parser.add_argument("conference_pdf", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.arxiv_pdf, args.conference_pdf, args.output)
