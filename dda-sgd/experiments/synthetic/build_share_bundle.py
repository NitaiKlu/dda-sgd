"""Export a portable review bundle without modifying the original experiment archive."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

import numpy as np

from .run import stem
from ..common.provenance import manuscript_path


RATE_FIELDS = {"learning_rates", "diverged_at", "error", "average_error", "consensus", "excess_loss",
               "final_parameters", "final_latent_parameters", "final_primal_parameters",
               "final_dual_parameters", "final_query_parameters"}


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(output):
    source = Path(__file__).resolve().parent
    experiments = source.parent
    manuscript = manuscript_path(__file__)
    review = source / "ADVERSARIAL_REVIEW.md"
    if not review.exists():
        raise ValueError("finish the adversarial review before building the sharing bundle")
    if output.exists() or output.with_suffix(".zip").exists():
        raise ValueError("choose a fresh output path; existing bundles are preserved")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bundle-build-", dir=output.parent) as temporary:
        stage = Path(temporary) / output.name
        stage.mkdir()

        def copy(path, target):
            destination = stage / target
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)

        for name in ("RESULTS.md", "ADVERSARIAL_REVIEW.md"):
            copy(source / name, name)
        note = (stage / "RESULTS.md").read_text().replace(
            "Raw NPZ trials, configurations, CSV results and audits are retained under\n`results/`; earlier runs have been preserved.",
            "This compact bundle contains figures, complete CSV tables and selected NPZ\noutputs. The full grid archives and earlier runs remain in the original workspace.")
        (stage / "RESULTS.md").write_text(note)
        copy(manuscript, "body.tex")
        copy(experiments / "__init__.py", "code/experiments/__init__.py")
        for directory in (experiments / "common", source):
            for path in directory.glob("*.py"):
                copy(path, Path("code/experiments") / directory.name / path.name)
        for path in (source / "tests").glob("*.py"):
            copy(path, Path("code/experiments/synthetic/tests") / path.name)

        result_names = ("dda_simple_comparison", "dda_simple_heldout", "dda_diagnostics",
                        "reproduction_shared")
        for name in result_names:
            for path in (source / "results" / name).iterdir():
                if path.is_file() and path.suffix in (".md", ".csv", ".json", ".png"):
                    copy(path, Path("results") / name / path.name)
        run_names = ("dda_m09_simple_grid", "dda_dsgd_shared_baseline", "dat_sgd_normal",
                     "dda_m09_full", "dda_no_acceleration", "dda_m09_ring100_boundary")
        for name in run_names:
            root = source / "results" / name
            for filename in ("config.json", "summary.csv", "candidates.csv"):
                copy(root / filename, Path("results") / name / filename)
        for filename in ("audit.json", "config.json"):
            copy(source / "results/dda_m09_simple_grid/curves_macro" / filename,
                 Path("results/dda_m09_simple_grid/curves_macro") / filename)
        for filename in ("polynomial_verification_b10000.json",):
            copy(source / "results/dda_m09_decades" / filename, Path("checks") / filename)

        exports = []
        for algorithm, run in (("dda_sgd", "dda_m09_simple_grid"),
                               ("dsgd", "dda_dsgd_shared_baseline"), ("dat_sgd", "dat_sgd_normal")):
            root = source / "results" / run
            config = json.loads((root / "config.json").read_text())["config"]
            for row in rows(root / "summary.csv"):
                if row["topology"] not in ("ring", "torus_unique"):
                    continue
                for seed in config["seeds"]:
                    base = stem(int(row["workers"]), float(row["noise_variance"]),
                                float(row["heterogeneity_variance"]), row["topology"], seed)
                    suffix = f"_b{row['block_length']}" if algorithm == "dda_sgd" else ""
                    original = root / "trials" / (base + suffix + ".npz")
                    with np.load(original) as saved:
                        index = int(np.flatnonzero(saved["learning_rates"] == float(row["learning_rate"]))[0])
                        selected = {name: saved[name][index:index+1].copy() if name in RATE_FIELDS
                                    else saved[name].copy() for name in saved.files}
                    if selected["diverged_at"][0] != -1:
                        raise ValueError("a selected export was terminated")
                    observed = np.mean(np.sum((selected["final_parameters"][0] - selected["optimum"]) ** 2, axis=-1))
                    np.testing.assert_allclose(observed, selected["error"][0, -1], rtol=1e-12, atol=1e-16)
                    target = Path("selected_trials") / algorithm / original.name
                    (stage / target).parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(stage / target, **selected)
                    exports.append({"file": str(target), "source_file": str(original.relative_to(source)),
                                    "source_sha256": sha(original), "original_rate_index": index,
                                    "learning_rate": float(row["learning_rate"]),
                                    "seed": seed, "final_error": float(observed)})
        heldout = source / "results/dda_simple_heldout"
        for row in rows(heldout / "candidates.csv"):
            copy(heldout / row["trial_file"], Path("results/dda_simple_heldout") / row["trial_file"])
        (stage / "selected_trials/index.json").write_text(json.dumps(exports, indent=2) + "\n")
        assert len(exports) == 360

        metadata = json.loads((source / "results/dda_m09_simple_grid/config.json").read_text())
        import matplotlib
        (stage / "requirements.txt").write_text(f"numpy=={metadata['numpy']}\nmatplotlib=={matplotlib.__version__}\n")
        (stage / "README.md").write_text(BUNDLE_README)
        (stage / "verify_bundle.py").write_text(VERIFY_SCRIPT)

        # Every relative Markdown link in the share-facing notes/reports must
        # resolve inside the bundle. Code/reference identifiers in the review
        # remain text and are mapped in the reproduction guide.
        for path in (stage / "RESULTS.md", stage / "README.md", *(stage / "results").rglob("*.md")):
            for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
                if "://" in target or target.startswith("#"):
                    continue
                if not (path.parent / target.split("#", 1)[0]).exists():
                    raise ValueError(f"broken sharing link in {path.name}: {target}")
        manifest = {"bundle_kind": "synthetic_dda_review", "review_date": "2026-10-12",
            "selected_training_exports": len(exports), "heldout_exports": 90,
            "historical_run_manuscript_sha256": metadata["source_sha256"],
            "review_time_manuscript_sha256": sha(manuscript),
            "source_snapshot_scope": "Code and body.tex are review-time snapshots; historical run code/manuscript bytes were not archived. Saved run metadata and results are preserved unaltered.",
            "files": {str(path.relative_to(stage)): sha(path) for path in sorted(stage.rglob("*")) if path.is_file()}}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        archive = output.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    bundle.write(path, str(Path(output.name) / path.relative_to(stage)))
        with zipfile.ZipFile(archive) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("archive integrity check failed")
        shutil.move(stage, output)
    return {"directory": str(output), "archive": str(archive), "archive_bytes": archive.stat().st_size,
            "selected_training_exports": 360, "heldout_exports": 90}


BUNDLE_README = """# Synthetic DDA-SGD review bundle

Read [RESULTS.md](RESULTS.md) first, then the [independent adversarial review](ADVERSARIAL_REVIEW.md).
Figures and complete CSV tables are under `results/`. There are 360 selected
training outputs under `selected_trials/` (one selected rate per NPZ), plus all
90 new-seed outputs under `results/dda_simple_heldout/trials/`. The selection
index records the original file hash, original rate index and recomputed error.
The full multi-rate grid NPZ archives remain in the original workspace; this
compact bundle does not claim to contain them.

`manifest.json` hashes every included file. `body.tex` and `code/` are snapshots
at review time. The recorded run-time manuscript hash differs from this current
snapshot; exact historical manuscript/code bytes were not archived. The reviewer
checked current recurrences against Algorithm 1 and the independently verified
saved results. Source references beginning `experiments/` map to `code/experiments/` here.
The review's `reference/source/main.tex` citations refer to the original workspace's
download of the [paper source](https://arxiv.org/src/2506.00961); that third-party
manuscript is not included in this experiment bundle.

## Latest simple block-length grid

From the extracted bundle root (Python 3.10+; recorded runs used Python 3.13.3):

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/code"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/.mpl-cache" XDG_CACHE_HOME="$PWD/.cache"
.venv/bin/python verify_bundle.py
.venv/bin/python -m unittest discover -s code/experiments/synthetic/tests -v
```

The optional SciPy diagnostics are skipped if SciPy is absent. Pinned versions
match NumPy in the recorded run and Matplotlib used to render this bundle.
Full reruns can take considerable time; use new output directories:

```sh
.venv/bin/python -m experiments.synthetic.dda_run --block-lengths 1 5 10 50 100 500 1000 5000 --gossip-backend polynomial --jobs 4 --output reproduced/dda
.venv/bin/python -m experiments.synthetic.run --initialization normal --topologies ring torus_unique --jobs 4 --output reproduced/dsgd
.venv/bin/python -m experiments.synthetic.run --algorithm dat_sgd --initialization normal --topologies ring torus_unique --jobs 4 --output reproduced/dat
.venv/bin/python -m experiments.synthetic.record_dda_curves reproduced/dda --jobs 4
.venv/bin/python -m experiments.synthetic.validate_dda --dda reproduced/dda --dsgd reproduced/dsgd --dat reproduced/dat --seeds 8 9 10 11 12 --jobs 4 --output reproduced/heldout
.venv/bin/python -m experiments.synthetic.compare_dda --dda reproduced/dda --dsgd reproduced/dsgd --dat reproduced/dat --validation ../heldout/REPORT.md --output reproduced/comparison
```

The historical DAT sweep also included directed graphs; its shared CSV retains
those extra rows. The headline comparison and selected exports use only ring and
torus. Reproducing the symmetric subset above suffices for the headline comparison.
No author code, external dataset, or network service is required for these runs.
"""


VERIFY_SCRIPT = '''"""Verify bundle file hashes and recompute all exported final local errors."""
import hashlib
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
for filename, expected in manifest["files"].items():
    observed = hashlib.sha256((root / filename).read_bytes()).hexdigest()
    if observed != expected:
        raise ValueError("hash mismatch: " + filename)
files = list((root / "selected_trials").rglob("*.npz")) + list((root / "results/dda_simple_heldout/trials").glob("*.npz"))
if len(files) != 450:
    raise ValueError("incomplete selected-state export")
for path in files:
    with np.load(path) as saved:
        if saved["diverged_at"][0] != -1 or saved["steps"][-1] != 100000:
            raise ValueError("selected run did not finish: " + str(path))
        error = np.mean(np.sum((saved["final_parameters"][0] - saved["optimum"]) ** 2, axis=-1))
        np.testing.assert_allclose(error, saved["error"][0, -1], rtol=1e-12, atol=1e-16)
print("Verified all bundle hashes and 450 selected final-state errors.")
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "share/synthetic_dda_sgd")
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))


if __name__ == "__main__":
    main()
