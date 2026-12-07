"""Locate the manuscript in a repository checkout or extracted review bundle."""

from pathlib import Path


def manuscript_path(source_file):
    for directory in Path(source_file).resolve().parents:
        candidate = directory / "body.tex"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("body.tex was not found above the experiment code")
