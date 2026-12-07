"""A pool of persistent worker processes that run the step-size fans in parallel.

A Play becomes a list of tasks: D-SGD and DAT-SGD get one task per step size (a
single-rate run uses numpy's fastest path), DDA-SGD one task per block length with all
step sizes batched (it is cheap: one gradient per block). Tasks go into one shared
queue and the idle processes pick them up, so the fan is computed on all cores.

Every task replays the same noise stream (the original simulators draw noise that does
not depend on the step size), so splitting the step sizes across processes gives the
same candidates as one batched run. For each method the lowest final error wins, and
the winner's per-node frames are kept for the animation; every candidate's error curve
is kept for the fan.

If a method's best step size is the smallest or largest it tried, one more task runs
the next value of the grid beyond it (repeated until the best is interior or the grid
ends), so no method is left with an edge-of-grid step size.

A shared integer holds the current job id; tasks of an older job are skipped, and a
running task stops as soon as the id changes (new Play or Reset).
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import queue
import threading
import time
import traceback

METHOD_ORDER = ("dsgd", "dat_sgd", "dda")
WORKER_PROCESSES = max(3, min(9, (os.cpu_count() or 4) - 1))


def _clean(value, digits=4):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return float(f"{value:.{digits}g}")


def _frame_payload(frame, index):
    payload = {"step": frame["step"], "kind": frame.get("kind", "rec"), "error": _clean(frame["error"][index], 6),
               "consensus": _clean(frame["consensus"][index], 4),
               "deviation": [_clean(v) for v in frame["deviation"][index]],
               "node_error": [_clean(v, 3) for v in frame["node_error"][index]]}
    if "block" in frame:
        payload["block"], payload["inner"] = frame["block"], frame["inner"]
    return payload


def _curve(frames, index):
    """Error curve of one candidate from the frames the chart draws (DDA-SGD: block ends)."""
    steps, errors = [], []
    for f in frames:
        steps.append(int(f["step"]))
        errors.append(_clean(f["error"][index], 4))
    return {"steps": steps, "error": errors}


def _worker_main(inbox, outbox, current_job):
    import numpy as np
    import engine
    import graphs

    server = os.getppid()
    orphaned = lambda: os.getppid() != server  # noqa: E731  (the server died: stop, don't keep computing)

    def run(task):
        job, method, settings = task["job"], task["method"], task["settings"]
        if current_job.value != job:
            outbox.put(("skipped", job, method, task["index"]))
            return
        cancelled = lambda: current_job.value != job or orphaned()  # noqa: E731
        problem, noise_seed, initial = engine.build_problem(int(settings["workers"]), float(settings["zeta2"]),
                                                            int(settings["seed"]))
        topology = graphs.make_topology(settings["preset"], int(settings["workers"]),
                                        [tuple(e) for e in settings["edges"]], bool(settings["edited"]))
        direction = engine.colour_direction(problem)
        steps = engine.default_steps()
        rates, block = tuple(task["rates"]), task.get("block")
        started = time.perf_counter()
        last = [0.0]

        def report(fraction):
            if fraction - last[0] >= 0.02 or fraction >= 1.0:
                last[0] = fraction
                outbox.put(("progress", job, method, (task["index"], fraction)))

        rng = np.random.default_rng(noise_seed)
        if method == "dda":
            out = engine.run_dda(problem, topology, rates, float(settings["sigma2"]), engine.ITERATIONS, steps,
                                 rng, block_length=int(block), initial_parameters=initial, direction=direction,
                                 momentum_schedule="paper" if task["schedule"] == "theorem" else "constant",
                                 animate=True, on_progress=report, cancelled=cancelled)
            from dda_imports import gossip_polynomials
            gossip_polynomials.cache_clear()
            # The chart shows DDA-SGD at block ends (as in the paper's figure) + the slow-motion block.
            curve_frames = [f for f in out["frames"] if f["step"] == 0] + \
                           [f for f in out["anim_frames"] if f["kind"] == "end"]
            curve_frames.sort(key=lambda f: f["step"])
            shown = sorted((f for f in out["frames"] + out["anim_frames"] if f["kind"] != "rec" or f["step"] == 0),
                           key=lambda f: (f["step"], f["kind"] != "rec"))
        else:
            out = engine.run_baseline(problem, topology, rates, float(settings["sigma2"]), engine.ITERATIONS,
                                      steps, rng, algorithm=method, initial_parameters=initial,
                                      direction=direction, on_progress=report, cancelled=cancelled)
            curve_frames = shown = out["frames"]
        finals = out["error"][:, -1]
        candidates = [{"rate": rate, "block": block, "final_error": _clean(finals[i], 6),
                       "diverged_at": int(out["diverged_at"][i]), "curve": _curve(curve_frames, i)}
                      for i, rate in enumerate(rates)]
        finite = [i for i in range(len(rates)) if np.isfinite(finals[i])]
        best = min(finite, key=lambda i: finals[i]) if finite else None
        outbox.put(("task_done", job, method, {
            "index": task["index"], "candidates": candidates,
            "best": None if best is None else {
                "final_error": float(finals[best]), "rate": rates[best], "block": block,
                "frames": [_frame_payload(f, best) for f in shown],
                "gossip_momentum": _clean(out.get("gossip_momentum_used"), 4) if method == "dda" else None},
            "seconds": round(time.perf_counter() - started, 2)}))

    try:  # warm-up so the first Play is fast
        engine.build_problem(4, 1.0, 0)
    except Exception:  # pragma: no cover
        pass
    outbox.put(("ready", None, None, None))
    while True:
        try:
            task = inbox.get(timeout=2)
        except queue.Empty:
            if orphaned():
                return
            continue
        if task is None:
            return
        try:
            run(task)
        except engine.Cancelled:
            outbox.put(("skipped", task["job"], task["method"], task["index"]))
        except Exception as error:  # surface errors to the UI instead of hanging
            outbox.put(("error", task["job"], task["method"], f"{error}\n{traceback.format_exc()}"))


def make_tasks(plan: dict) -> list[dict]:
    """Split each method's fan into tasks, longest first (DAT-SGD, D-SGD, then DDA-SGD)."""
    tasks = []
    for method in ("dat_sgd", "dsgd"):
        for rate in plan[method]["rates"]:
            tasks.append({"method": method, "rates": (rate,)})
    dda = plan["dda"]
    for block in dda["blocks"]:
        if int(block) >= 16:
            tasks.append({"method": "dda", "rates": tuple(dda["rates"]), "block": block, "schedule": dda["schedule"]})
        else:  # explicit gossip every round: split the step sizes too
            for rate in dda["rates"]:
                tasks.append({"method": "dda", "rates": (rate,), "block": block, "schedule": dda["schedule"]})
    return tasks


class Pool:
    def __init__(self, server_dir: str, processes: int = WORKER_PROCESSES):
        context = mp.get_context("spawn")
        self.current_job = context.Value("i", 0)
        self.outbox = context.Queue()
        self.inbox = context.Queue()
        self.size = processes
        import sys
        if server_dir not in sys.path:
            sys.path.insert(0, server_dir)
        self.processes = []
        for k in range(processes):
            process = context.Process(target=_worker_main, args=(self.inbox, self.outbox, self.current_job),
                                      daemon=True, name=f"demo-worker-{k}")
            process.start()
            self.processes.append(process)
        self.jobs: dict[int, dict] = {}
        self.lock = threading.Lock()
        self.ready = 0
        threading.Thread(target=self._collect, daemon=True).start()

    def _extend(self, job, state, method) -> bool:
        """Queue the next grid step size beyond an edge winner. Returns True if queued."""
        import planner
        entry = state["methods"][method]
        best = entry.get("best")
        if best is None:
            return False
        tried = sorted({c["rate"] for c in entry["fan"] if c["block"] == best["block"]})
        rate, grid = best["rate"], planner.FAN_GRID
        nxt = None
        if len(tried) > 1 and rate == tried[0]:
            below = [g for g in grid if g < rate * (1 - 1e-9)]
            nxt = below[-1] if below else None
        elif len(tried) > 1 and rate == tried[-1]:
            above = [g for g in grid if g > rate * (1 + 1e-9)]
            nxt = above[0] if above else None
        if nxt is None or any(abs(nxt - t) <= 1e-12 * nxt for t in tried):
            return False
        index = state["next_index"]
        state["next_index"] += 1
        entry["n_tasks"] += 1
        task = {"method": method, "rates": (nxt,), "block": best["block"],
                "schedule": state["plan"][method].get("schedule"), "job": job, "index": index,
                "settings": state["settings"], "extension": True}
        self.inbox.put(task)
        return True

    def _finish(self, state, method):
        entry = state["methods"][method]
        best = entry.pop("best", None)
        tried = sorted({c["rate"] for c in entry["fan"]})
        if best is None:
            entry.update(status="done", progress=1.0, frames=[], result={
                "final_error": None, "rate": None, "block": None, "diverged": True, "tried": tried,
                "schedule": state["plan"][method].get("schedule"), "candidates": [], "edge": None,
                "seconds": round(time.time() - state["started"], 2)})
            return
        rate = best["rate"]
        import planner  # after extension, an edge winner can only sit at the end of the grid
        edge = "low" if rate <= min(planner.FAN_GRID) * (1 + 1e-9) else "high" if rate >= max(planner.FAN_GRID) * (1 - 1e-9) else None
        entry["frames"] = best.pop("frames")
        entry.update(status="done", progress=1.0, result={
            "final_error": _clean(best["final_error"], 6), "rate": rate, "block": best["block"],
            "schedule": state["plan"][method].get("schedule"), "diverged": False, "tried": tried, "edge": edge,
            "candidates": [{k: c[k] for k in ("rate", "block", "final_error")} for c in entry["fan"]],
            "gossip_momentum": best["gossip_momentum"], "seconds": round(time.time() - state["started"], 2)})

    def _collect(self):
        while True:
            try:
                kind, job, method, payload = self.outbox.get(timeout=1)
            except queue.Empty:
                continue
            with self.lock:
                if kind == "ready":
                    self.ready += 1
                    continue
                state = self.jobs.get(job)
                if state is None:
                    continue
                entry = state["methods"][method]
                if kind == "progress":
                    index, fraction = payload
                    entry["task_progress"][index] = max(entry["task_progress"].get(index, 0.0), fraction)
                elif kind == "task_done":
                    entry["task_progress"][payload["index"]] = 1.0
                    entry["done_tasks"] += 1
                    best = payload["best"]
                    entry["fan"].extend(payload["candidates"])
                    if best and (entry.get("best") is None or best["final_error"] < entry["best"]["final_error"]):
                        entry["best"] = best
                    if entry["done_tasks"] == entry["n_tasks"] and not self._extend(job, state, method):
                        self._finish(state, method)
                elif kind == "skipped":
                    entry["status"] = "cancelled"
                elif kind == "error":
                    entry.update(status="error", error=payload)
                if kind in ("progress", "task_done"):
                    entry["progress"] = sum(entry["task_progress"].values()) / entry["n_tasks"]

    def submit(self, settings: dict, plan: dict) -> int:
        tasks = make_tasks(plan)
        with self.lock:
            job = max(self.jobs, default=0) + 1
            for old in list(self.jobs):
                if old < job - 3:
                    del self.jobs[old]
            counts = {m: sum(t["method"] == m for t in tasks) for m in METHOD_ORDER}
            self.jobs[job] = {"id": job, "settings": settings, "plan": plan, "started": time.time(), "next_index": len(tasks),
                              "methods": {m: {"status": "running", "progress": 0.0, "frames": [], "fan": [],
                                              "result": None, "n_tasks": counts[m], "done_tasks": 0,
                                              "task_progress": {}} for m in METHOD_ORDER}}
            self.current_job.value = job
        for index, task in enumerate(tasks):
            self.inbox.put({**task, "job": job, "index": index, "settings": settings})
        return job

    def cancel(self):
        with self.lock:
            self.current_job.value = -1

    def close(self):
        """Stop every worker process now (server shutting down)."""
        self.current_job.value = -1
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        for process in self.processes:
            process.join(timeout=2)

    # ----- preset cache support (app.py) ------------------------------------------------
    def job_state(self, job: int) -> str:
        """"done" (every method finished), "running", or "gone" (superseded, cancelled, failed, pruned)."""
        with self.lock:
            state = self.jobs.get(job)
            if state is None:
                return "gone"
            statuses = [e["status"] for e in state["methods"].values()]
            if all(st == "done" for st in statuses):
                return "done"
            if self.current_job.value != job or any(st in ("cancelled", "error") for st in statuses):
                return "gone"
            return "running"

    def idle(self) -> bool:
        """True when the current job (if any) has nothing left to compute."""
        with self.lock:
            state = self.jobs.get(self.current_job.value)
            return state is None or not any(e["status"] == "running" for e in state["methods"].values())

    def export(self, job: int) -> dict:
        """A finished job's per-method data, to be replayed later by submit_cached."""
        with self.lock:
            state = self.jobs[job]
            return {m: {"frames": e["frames"], "fan": e["fan"], "result": e["result"],
                        "tasks": [e["done_tasks"], e["n_tasks"]]} for m, e in state["methods"].items()}

    def submit_cached(self, settings: dict, plan: dict, cached: dict) -> int:
        """Create an already-finished job from cached results (no computation)."""
        with self.lock:
            job = max(self.jobs, default=0) + 1
            for old in list(self.jobs):
                if old < job - 3:
                    del self.jobs[old]
            self.jobs[job] = {"id": job, "settings": settings, "plan": plan, "started": time.time(), "next_index": 0,
                              "cached": True,
                              "methods": {m: {"status": "done", "progress": 1.0, "frames": c["frames"], "fan": c["fan"],
                                              "result": c["result"], "n_tasks": c["tasks"][1],
                                              "done_tasks": c["tasks"][0], "task_progress": {}}
                                          for m, c in cached.items()}}
            self.current_job.value = job   # also stops any background warm-up job
        return job

    def snapshot(self, job: int, since: dict) -> dict | None:
        with self.lock:
            state = self.jobs.get(job)
            if state is None:
                return None
            out = {"job": job, "elapsed": round(time.time() - state["started"], 2), "methods": {}}
            for method, entry in state["methods"].items():
                start = int(since.get(method, 0))
                fan_start = int(since.get("fan_" + method, 0))
                out["methods"][method] = {"status": entry["status"], "progress": round(entry["progress"], 3),
                                          "frames": entry["frames"][start:], "total_frames": len(entry["frames"]),
                                          "fan": entry["fan"][fan_start:], "total_fan": len(entry["fan"]),
                                          "tasks": [entry["done_tasks"], entry["n_tasks"]],
                                          "result": entry["result"], "error": entry.get("error")}
            return out
