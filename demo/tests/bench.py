"""Time-to-result through the real HTTP API (server must be running on 127.0.0.1:8765).

Measures wall-clock from POST /api/run until every method's step-size fan is computed
(the "tuning" phase; the replay starts then and adds ~13.5 s), and reports each
method's winning step size, how many step sizes it tried, and whether the winner sits
at the end of the grid. Machine must otherwise be idle for meaningful timings.
Run: .venv/bin/python -B tests/bench.py
"""
import json
import time
import urllib.request

import os
BASE = os.environ.get("DEMO_BASE", "http://127.0.0.1:8765")


def post(path, body):
    request = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(request).read())


def ring(n):
    return [[i, (i + 1) % n] for i in range(n)]


def torus(n):
    side = int(round(n ** 0.5)); edges = set()
    for r in range(side):
        for c in range(side):
            i = r * side + c
            for j in (r * side + (c + 1) % side, ((r + 1) % side) * side + c):
                if i != j: edges.add((min(i, j), max(i, j)))
    return [list(e) for e in edges]


def complete(n):
    return [[i, j] for i in range(n) for j in range(i + 1, n)]


CASES = [
    ("preset, pre-tuned: ring 25 (key 1)", dict(preset="ring", workers=25, edges=ring(25))),
    ("live: ring 25, sigma2=10 (paper setting)", dict(preset="ring", workers=25, edges=ring(25), sigma2=10)),
    ("live: torus 100, sigma2=10 (paper setting)", dict(preset="torus", workers=100, edges=torus(100), sigma2=10)),
    ("live: ring 100, sigma2=10 (theorem schedule)", dict(preset="ring", workers=100, edges=ring(100), sigma2=10)),
    ("live, B tuned too: complete 25, sigma2=3", dict(preset="complete", workers=25, edges=complete(25), sigma2=3)),
    ("live, B borrowed: complete 100, zeta2=3", dict(preset="complete", workers=100, edges=complete(100), zeta2=3)),
    ("live, explicit gossip: ring 100, B=10", dict(preset="ring", workers=100, edges=ring(100), block=10)),
]

for label, extra in CASES:
    settings = dict(edited=False, sigma2=1, zeta2=1, seed=0, schedule="auto", block="auto")
    settings.update(extra)
    started = time.perf_counter()
    job = post("/api/run", settings)["job"]
    while True:
        snap = json.loads(urllib.request.urlopen(f"{BASE}/api/job/{job}?dsgd=0&dat_sgd=0&dda=0").read())
        if all(e["status"] in ("done", "error") for e in snap["methods"].values()):
            break
        time.sleep(0.2)
    total = time.perf_counter() - started
    parts = []
    for m, e in snap["methods"].items():
        r = e["result"] or {}
        parts.append(f"{m} {r.get('final_error')} (η={r.get('rate')}, {len(r.get('tried', []))} tried"
                     + (f", B={r.get('block')}" if m == "dda" else "") + (f", EDGE {r['edge']}" if r.get("edge") else "") + ")")
    replay = 2.5 + 13.5 if label.startswith("preset") else 13.5   # pre-tuned presets sweep the fan in for 2.5 s
    print(f"{label:48s} tuned in {total:5.1f}s -> results screen ~{total + replay:4.1f}s | " + "; ".join(parts), flush=True)
