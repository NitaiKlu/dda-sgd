"""Local demo server: static UI + JSON API on 127.0.0.1 only (no outside network).

    .venv/bin/python -B server/app.py [--port 8765] [--open]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.dont_write_bytecode = True
# One BLAS thread per process: the parallelism comes from the worker processes (one per
# core, minus one for the server and browser); multi-threaded BLAS on top would oversubscribe.
for _var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
SERVER_DIR = Path(__file__).resolve().parent
WEB_DIR = SERVER_DIR.parent / "web"
sys.path.insert(0, str(SERVER_DIR))

import numpy as np  # noqa: E402

import engine  # noqa: E402
import graphs  # noqa: E402
import planner  # noqa: E402
from workers import Pool  # noqa: E402

POOL: Pool | None = None

# The page's preset keys 1-5 (web/app.js PRESETS). Their runs are deterministic, so their
# results are stored in web/data/presets/ (one .json.gz per preset and seed, plus
# manifest.json) and Play on a preset replays them at once. The same files let the page run
# without this server (e.g. on GitHub Pages): it then replays only these presets.
# Missing presets are tuned in the background at startup on all worker processes; a
# visitor's own Play always goes first (the warm-up job resumes when the pool is idle).
# The manifest records a fingerprint of the code and data that produce the numbers; if it
# does not match the running code, every preset is recomputed and overwritten.
PRESETS = [dict(preset="ring", workers=25, sigma2=1.0, zeta2=1.0), dict(preset="torus", workers=100, sigma2=1.0, zeta2=1.0),
           dict(preset="ring", workers=100, sigma2=1.0, zeta2=1.0), dict(preset="torus", workers=9, sigma2=1.0, zeta2=1.0),
           dict(preset="ring", workers=25, sigma2=1.0, zeta2=10.0)]
WARM_SEEDS = (0, 1, 2)
STORE = WEB_DIR / "data" / "presets"
MANIFEST = STORE / "manifest.json"
MEMORY: dict[str, dict] = {}          # recently loaded results (a few, ~0.1-1 MB each)
STORE_LOCK = threading.Lock()
WARM = {"done": 0, "total": len(PRESETS) * len(WARM_SEEDS), "current": None, "computed": 0}


@lru_cache(maxsize=1)
def fingerprint() -> str:
    """Hash of everything that determines the numbers of a run."""
    import hashlib
    from dda_imports import DDA_REPO
    files = [SERVER_DIR / name for name in ("engine.py", "graphs.py", "planner.py", "workers.py", "dda_imports.py")]
    files.append(SERVER_DIR / "data" / "paper_results.json")
    files += sorted((DDA_REPO / "experiments" / "common").glob("*.py"))
    files += [DDA_REPO / "experiments" / "synthetic" / name for name in ("problem.py", "run.py", "dda_run.py")]
    digest = hashlib.sha256(np.__version__.encode())
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def preset_name(s: dict):
    """File stem for a stored preset run, or None if these settings are not a stored preset."""
    if s["edited"] or s["schedule"] != "auto" or s["block"] != "auto" or s["seed"] not in WARM_SEEDS:
        return None
    if not any(all(s[k] == v for k, v in spec.items()) for spec in PRESETS):
        return None
    return f"{s['preset']}-{s['workers']}-sigma{s['sigma2']:g}-zeta{s['zeta2']:g}-seed{s['seed']}"


def read_manifest() -> dict:
    try:
        manifest = json.loads(MANIFEST.read_text())
    except Exception:
        manifest = {}
    if manifest.get("fingerprint") != fingerprint():
        manifest = {"fingerprint": fingerprint(), "numpy": np.__version__, "presets": {}}
    return manifest


def stored(s: dict) -> bool:
    name = preset_name(s)
    return bool(name) and name in read_manifest()["presets"] and (STORE / f"{name}.json.gz").is_file()


def store_get(s: dict):
    name = preset_name(s)
    if not name or not stored(s):
        return None
    with STORE_LOCK:
        if name in MEMORY:
            return MEMORY[name]
    import gzip
    try:
        record = json.loads(gzip.decompress((STORE / f"{name}.json.gz").read_bytes()))
    except Exception:  # damaged file: ignore it; the warm-up recomputes it next start
        return None
    with STORE_LOCK:
        MEMORY[name] = record["data"]
        while len(MEMORY) > 6:
            MEMORY.pop(next(iter(MEMORY)))
    return record["data"]


def store_put(s: dict, plan: dict, data: dict):
    import gzip
    name = preset_name(s)
    info = {k: v for k, v in inspect(s).items() if k not in ("cached", "warm")}
    record = {"settings": {k: s[k] for k in ("preset", "workers", "sigma2", "zeta2", "seed", "schedule", "block", "edited")},
              "fingerprint": fingerprint(), "info": info, "plan": jsonable(plan), "data": data}
    STORE.mkdir(parents=True, exist_ok=True)
    temporary = STORE / f"{name}.tmp"
    temporary.write_bytes(gzip.compress(json.dumps(record, separators=(",", ":"), allow_nan=False).encode(), 9))
    with STORE_LOCK:
        temporary.replace(STORE / f"{name}.json.gz")
        manifest = read_manifest()
        manifest["presets"][name] = {"settings": record["settings"], "file": f"{name}.json.gz"}
        manifest["presets"] = dict(sorted(manifest["presets"].items()))
        MANIFEST.write_text(json.dumps(manifest, indent=1))


def sync_static_files():
    """The page without a server reads the paper's numbers from web/data/ (copied from server/data/)."""
    source, target = SERVER_DIR / "data" / "paper_results.json", WEB_DIR / "data" / "paper_results.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file() or target.read_bytes() != source.read_bytes():
        target.write_bytes(source.read_bytes())
    if read_manifest()["presets"] == {} and MANIFEST.is_file():   # stale: start a fresh manifest
        MANIFEST.write_text(json.dumps(read_manifest(), indent=1))


def preset_settings(spec: dict, seed: int) -> dict:
    return normalise({**spec, "seed": seed, "edited": False, "schedule": "auto", "block": "auto",
                      "edges": graphs.preset_edges(spec["preset"], spec["workers"])})


def warm_presets():
    """Tune the missing presets one job at a time, yielding to visitors' runs."""
    for seed in WARM_SEEDS:
        for spec in PRESETS:
            s = preset_settings(spec, seed)
            while not stored(s):
                while not POOL.idle():
                    time.sleep(0.5)
                topology = graphs.make_topology(s["preset"], s["workers"], s["edges"], s["edited"])
                plan = planner.make_plan(s, topology.spectral_gap(), paper_gap)
                job = POOL.submit(s, plan)
                WARM["current"] = f"{s['preset']} {s['workers']} ζ²={s['zeta2']:g} seed {seed}"
                while (state := POOL.job_state(job)) == "running":
                    time.sleep(0.5)
                if state == "done":
                    store_put(s, plan, POOL.export(job))
                    WARM["computed"] += 1
            WARM["done"] += 1
    WARM["current"] = None
    if WARM["computed"]:
        print(f"Presets ready: tuned {WARM['computed']} preset runs and saved them in web/data/presets/.", flush=True)


@lru_cache(maxsize=32)
def problem_info(workers: int, zeta2: float, seed: int) -> dict:
    problem, _, initial = engine.build_problem(workers, zeta2, seed)
    return engine.problem_summary(problem, initial)


@lru_cache(maxsize=64)
def paper_gap(name: str, workers: int) -> float:
    return graphs.make_topology("ring" if name == "ring" else "torus", workers,
                                graphs.preset_edges("ring" if name == "ring" else "torus", workers), False).spectral_gap()


def normalise(settings: dict) -> dict:
    workers = int(settings["workers"])
    if not 2 <= workers <= 100:
        raise ValueError("nodes must be between 2 and 100")
    edges = sorted({(min(int(i), int(j)), max(int(i), int(j))) for i, j in settings["edges"] if int(i) != int(j)})
    if any(j >= workers for _, j in edges):
        raise ValueError("edge refers to a missing node")
    out = {"preset": str(settings.get("preset", "custom")), "workers": workers, "edges": edges,
           "edited": bool(settings.get("edited", False)), "sigma2": float(settings["sigma2"]),
           "zeta2": float(settings["zeta2"]), "seed": int(settings.get("seed", 0)),
           "schedule": settings.get("schedule", "auto"), "block": settings.get("block", "auto")}
    if out["schedule"] not in ("auto", "constant", "theorem"):
        raise ValueError("bad schedule")
    if out["block"] != "auto" and int(out["block"]) not in planner.ADVANCED_BLOCKS:
        raise ValueError("bad block length")
    if not (0 < out["sigma2"] <= 100 and 0 <= out["zeta2"] <= 100):
        raise ValueError("bad variance")
    return out


def inspect(settings: dict) -> dict:
    s = normalise(settings)
    connected = graphs.is_connected(s["workers"], s["edges"])
    info = {"connected": connected, "paper_setting": planner.is_paper_setting(s), "cached": stored(s), "cores": POOL.size if POOL else None,
            "warm": dict(WARM),
            "problem": problem_info(s["workers"], s["zeta2"], s["seed"]),
            "samples": engine.ITERATIONS * s["workers"], "rounds": engine.ITERATIONS}
    if not connected:
        info.update(spectral_gap=0.0, plan=None)
        return info
    topology = graphs.make_topology(s["preset"], s["workers"], s["edges"], s["edited"])
    gap = topology.spectral_gap()
    plan = planner.make_plan(s, gap, paper_gap)
    info.update(spectral_gap=gap, plan=jsonable(plan),
                theorem_block=int(np.ceil(max(1, 20 / np.sqrt(gap) * np.log(
                    100 * engine.ITERATIONS * s["workers"] / np.sqrt(s["workers"]) / gap)))))
    return info


def jsonable(value):
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, payload, status=200):
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/paper":
            return self._json(planner.paper())
        if url.path == "/api/health":
            return self._json({"ok": True, "workers_ready": POOL.ready if POOL else 0, "warm": WARM,
                               "fingerprint": fingerprint()})
        if url.path.startswith("/api/job/"):
            job = int(url.path.rsplit("/", 1)[1])
            since = {k: v[0] for k, v in parse_qs(url.query).items()}
            snap = POOL.snapshot(job, since)
            return self._json(snap if snap else {"error": "unknown job"}, 200 if snap else 404)
        return super().do_GET()

    def do_POST(self):
        url = urlparse(self.path)
        try:
            if url.path == "/api/inspect":
                return self._json(inspect(self._body()))
            if url.path == "/api/run":
                s = normalise(self._body())
                if not graphs.is_connected(s["workers"], s["edges"]):
                    return self._json({"error": "the network must be connected"}, 400)
                topology = graphs.make_topology(s["preset"], s["workers"], s["edges"], s["edited"])
                plan = planner.make_plan(s, topology.spectral_gap(), paper_gap)
                cached = store_get(s)
                job = POOL.submit_cached(s, plan, cached) if cached else POOL.submit(s, plan)
                return self._json({"job": job, "plan": jsonable(plan), "cached": bool(cached)})
            if url.path == "/api/cancel":
                POOL.cancel()
                return self._json({"ok": True})
        except (ValueError, KeyError) as error:
            return self._json({"error": str(error)}, 400)
        self._json({"error": "not found"}, 404)


def already_running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as response:
            return json.loads(response.read()).get("ok", False)
    except Exception:
        return False


def open_browser(url: str):
    chrome = "/Applications/Google Chrome.app"
    if os.path.isdir(chrome):
        subprocess.Popen(["open", "-a", chrome, url])
    else:
        subprocess.Popen(["open", url])


def main():
    global POOL
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="open the browser when ready")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    if already_running(args.port):
        print(f"The demo is already running at {url}")
        if args.open:
            open_browser(url)
        return
    POOL = Pool(str(SERVER_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"DDA-SGD demo: starting workers…", flush=True)
    deadline = time.time() + 60
    while POOL.ready < POOL.size and time.time() < deadline:
        time.sleep(0.1)
    problem_info(25, 1.0, 0)
    sync_static_files()
    missing = sum(not stored(preset_settings(spec, seed)) for seed in WARM_SEEDS for spec in PRESETS)
    threading.Thread(target=warm_presets, daemon=True).start()
    print(f"DDA-SGD demo ready at {url}  (close this window or press Ctrl-C to stop)", flush=True)
    if missing:
        print(f"Tuning {missing} preset runs in the background on {POOL.size} processes (a few minutes, once; "
              f"saved to disk). Until then Play on those presets tunes live.", flush=True)
    else:
        print("All presets are stored on disk: Play on keys 1-5 starts at once.", flush=True)
    if args.open:
        threading.Timer(0.3, open_browser, args=(url,)).start()
    def stop(*_):  # Ctrl-C, closing the Terminal window (SIGHUP) or kill (SIGTERM): take the workers down too
        POOL.close()
        os._exit(0)
    import signal
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        server.serve_forever()
    finally:
        POOL.close()


if __name__ == "__main__":
    main()
