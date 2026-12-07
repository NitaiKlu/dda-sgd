"""Drive the real UI in headless Google Chrome and save a screenshot of every screen.

Uses the Chrome DevTools Protocol over a minimal stdlib WebSocket client (no extra
packages). The demo server must be running on 127.0.0.1:8765. The temporary Chrome
profile is created in the system temp folder and deleted afterwards.
Run: .venv/bin/python -B tests/ui_screenshots.py
"""
import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
URL = os.environ.get("DEMO_BASE", "http://127.0.0.1:8765") + "/"
OUT = Path(__file__).resolve().parents[1] / "screenshots"
W, H = 1512, 900


class WS:
    def __init__(self, url):
        host, rest = url[len("ws://"):].split("/", 1)
        name, port = host.split(":")
        self.sock = socket.create_connection((name, int(port)))
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET /{rest} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                           f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        response = b""
        while b"\r\n\r\n" not in response:
            response += self.sock.recv(1)
        self.id = 0

    def _recv_exact(self, n):
        data = b""
        while len(data) < n:
            chunk = self.sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("closed")
            data += chunk
        return data

    def send(self, payload):
        data = json.dumps(payload).encode()
        header = bytearray([0x81])
        mask = os.urandom(4)
        if len(data) < 126:
            header.append(0x80 | len(data))
        elif len(data) < 65536:
            header.append(0x80 | 126); header += struct.pack(">H", len(data))
        else:
            header.append(0x80 | 127); header += struct.pack(">Q", len(data))
        self.sock.sendall(bytes(header) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def recv(self):
        message = b""
        while True:
            b0, b1 = self._recv_exact(2)
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._recv_exact(8))[0]
            message += self._recv_exact(length)
            if b0 & 0x80:
                return json.loads(message)

    def call(self, method, **params):
        self.id += 1
        self.send({"id": self.id, "method": method, "params": params})
        while True:
            msg = self.recv()
            if msg.get("id") == self.id:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})


def main():
    OUT.mkdir(exist_ok=True)
    profile = tempfile.mkdtemp(prefix="dda-demo-chrome-")
    chrome = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=9333", f"--user-data-dir={profile}",
                               "--no-first-run", "--hide-scrollbars", f"--window-size={W},{H}", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                targets = json.loads(urllib.request.urlopen("http://127.0.0.1:9333/json").read())
                page = next(t for t in targets if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.1)
        ws = WS(page["webSocketDebuggerUrl"])
        ws.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1.5, mobile=False)
        ws.call("Page.enable")
        errors = []

        def js(expr):
            result = ws.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
            if "exceptionDetails" in result:
                errors.append(result["exceptionDetails"].get("text", "") + " :: " + expr[:80])
            return result.get("result", {}).get("value")

        def shot(name):
            data = ws.call("Page.captureScreenshot", format="png")["data"]
            (OUT / f"{name}.png").write_bytes(base64.b64decode(data))
            print("saved", name, flush=True)

        def wait_for(expr, timeout=60):
            end = time.time() + timeout
            while time.time() < end:
                if js(expr):
                    return True
                time.sleep(0.2)
            errors.append("timeout waiting for " + expr)
            return False

        def load():
            ws.call("Page.navigate", url=URL)
            time.sleep(1.5)
            wait_for("!!(state.info)")

        def key(k):
            js(f"document.dispatchEvent(new KeyboardEvent('keydown', {{key: '{k}', code: '{'Space' if k == ' ' else ''}', bubbles: true}}))")

        tuned = "state.phase === 'running' && state.tuned"
        load(); shot("01_idle_story")
        started = time.time(); key(" ")
        wait_for("state.fan && METHODS.reduce((a, m) => a + state.fan[m.id].length, 0) >= 8", 60); time.sleep(0.3)
        shot("02_tuning_fan")
        wait_for(tuned, 120)
        print(f"default (ring 25, story): Play -> tuned in {time.time() - started:.1f}s", flush=True)
        wait_for("state.cursorLog > 1.0", 20); shot("03_replay_colours")
        wait_for("state.cursorLog > 2.2", 20); shot("04_replay_slow_motion_block")
        wait_for("state.cursorLog > 4.3", 20); shot("05_replay_finish_approach")
        wait_for("state.phase === 'results'", 40)
        print(f"default (ring 25, story): Play -> results screen in {time.time() - started:.1f}s", flush=True)
        time.sleep(0.5); shot("06_results_ring25")

        load(); key("s"); time.sleep(0.6); shot("07_explore_settings_drawer")
        js("document.getElementById('advanced').open = true; document.getElementById('drawer').scrollTop = 400"); time.sleep(0.3)
        shot("08_explore_settings_readouts")

        for k, name in (("3", "09_results_ring100_theorem"), ("2", "10_results_torus100")):
            load(); key(k); time.sleep(0.5); started = time.time(); key(" ")
            wait_for(tuned, 150)
            t_tuned = time.time() - started
            wait_for("state.phase === 'results'", 60)
            print(f"preset {k}: Play -> tuned {t_tuned:.1f}s, results {time.time() - started:.1f}s", flush=True)
            time.sleep(0.5); shot(name)

        # exploratory: random graph with 20 workers (live tuning)
        load(); key("s"); time.sleep(0.3)
        js("applySettings({preset: 'random', workers: 20})"); wait_for("state.info && state.info.plan && state.info.plan.mode === 'live'")
        time.sleep(0.4); shot("11_explore_random_graph_setup")
        started = time.time(); js("play()")
        time.sleep(4); shot("12_explore_live_tuning")
        wait_for("state.phase === 'results'", 150)
        print(f"random 20 (live tuning, exploratory): Play -> results in {time.time() - started:.1f}s", flush=True)
        time.sleep(0.5); shot("13_results_random20_exploratory")

        # disconnected graph: remove both links of worker 0 on a ring
        load(); key("s"); time.sleep(0.3)
        js("state.layout.edges.delete('0-1'); state.layout.edges.delete('0-24'); state.s.edited = true; drawNetworks(); settingsChanged()")
        wait_for("state.info && state.info.connected === false"); time.sleep(0.3)
        disabled = js("document.getElementById('playBtn').disabled && document.getElementById('bigPlay').disabled")
        print("disconnected graph disables Play:", disabled, flush=True)
        shot("14_explore_disconnected")

        # honest failure: B = 10 forced on the paper ring
        load(); key("s"); time.sleep(0.3)
        js("applySettings({block: 10}, true)"); time.sleep(0.5); js("play()")
        wait_for("state.phase === 'results'", 150); time.sleep(0.5)
        shot("15_results_B10_diverged")

        # reset returns to idle
        key("r"); time.sleep(0.5)
        print("reset returns to idle:", js("state.phase === 'idle' && !document.getElementById('idle').classList.contains('hidden')"), flush=True)
        print("JS errors:", errors or "none", flush=True)
        console = js("JSON.stringify(window.__errors || [])")
    finally:
        chrome.terminate()
        chrome.wait(timeout=10)
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
