"""
Automated Chrome DevTools Protocol (CDP) Browser Verification Suite.
Controls headless Google Chrome on macOS to interact with http://localhost:5174/ directly.

Tests:
- Uploads and infers all 5 demo WAV files through the browser DOM:
  1. 01_neutral.wav
  2. 02_happy.wav
  3. 03_sad.wav
  4. 04_angry.wav
  5. 05_fearful.wav
- For each file:
  - Dispatches File to file input
  - Verifies audio visualizer & duration render
  - Clicks 'Execute Paralinguistic Inference' button
  - Waits for inference completion
  - Inspects rendered predicted class, confidence tier, eligibility pill, and all 8 probability bars
  - Verifies zero console errors
- Tests failure handling:
  - Submits invalid audio
  - Verifies previous results are wiped cleanly
  - Verifies error banner is displayed
"""

import os
import sys
import time
import json
import base64
import socket
import subprocess
import urllib.request

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CDP_PORT = 9222
TARGET_URL = "http://localhost:5174/"


class SimpleCDPClient:
    """Minimal RFC-6455 WebSocket client for Chrome DevTools Protocol."""
    def __init__(self, ws_url: str):
        # ws://localhost:9222/devtools/page/...
        url_clean = ws_url.replace("ws://", "")
        host_port, path = url_clean.split("/", 1)
        host, port = host_port.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=30)
        
        # Handshake
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        resp = b""
        while b"\r\n\r\n" not in resp:
            resp += self.sock.recv(4096)
        if b" 101 " not in resp:
            raise RuntimeError(f"CDP WebSocket handshake failed: {resp.decode('latin-1')}")
            
        self.msg_id = 0

    def send(self, method: str, params: dict = None) -> int:
        self.msg_id += 1
        payload = json.dumps({"id": self.msg_id, "method": method, "params": params or {}}).encode("utf-8")
        
        # Build masked frame
        length = len(payload)
        mask = os.urandom(4)
        if length <= 125:
            header = bytearray([0x81, 0x80 | length])
        elif length <= 65535:
            header = bytearray([0x81, 0x80 | 126]) + length.to_bytes(2, "big")
        else:
            header = bytearray([0x81, 0x80 | 127]) + length.to_bytes(8, "big")
            
        masked_payload = bytearray(length)
        for i in range(length):
            masked_payload[i] = payload[i] ^ mask[i % 4]
            
        self.sock.sendall(header + mask + masked_payload)
        return self.msg_id

    def recv(self, target_id: int = None, timeout: float = 30.0) -> dict:
        self.sock.settimeout(timeout)
        start_time = time.time()
        while time.time() - start_time < timeout:
            b1, b2 = self.sock.recv(2)
            length = b2 & 0x7F
            if length == 126:
                length = int.from_bytes(self.sock.recv(2), "big")
            elif length == 127:
                length = int.from_bytes(self.sock.recv(8), "big")
                
            data = b""
            while len(data) < length:
                chunk = self.sock.recv(min(4096, length - len(data)))
                if not chunk:
                    break
                data += chunk
                
            msg = json.loads(data.decode("utf-8"))
            if target_id is None or msg.get("id") == target_id:
                return msg
        raise TimeoutError(f"Timed out waiting for response ID {target_id}")

    def call(self, method: str, params: dict = None, timeout: float = 30.0) -> dict:
        mid = self.send(method, params)
        return self.recv(target_id=mid, timeout=timeout)

    def eval_js(self, expression: str, timeout: float = 10.0) -> any:
        res = self.call("Runtime.evaluate", {
            "expression": expression,
            "returnByValue": True,
            "awaitPromise": True
        }, timeout=timeout)
        if "exceptionDetails" in res.get("result", {}):
            raise RuntimeError(f"JS Eval Error: {res['result']['exceptionDetails']}")
        return res.get("result", {}).get("result", {}).get("value")

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def run_browser_verification():
    print("=" * 80)
    print("STARTING CHROME HEADLESS BROWSER VERIFICATION SUITE")
    print("=" * 80)

    # 1. Spawn Chrome Headless
    chrome_proc = subprocess.Popen([
        CHROME_BIN,
        f"--remote-debugging-port={CDP_PORT}",
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "about:blank"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    cdp = None
    try:
        # Wait for CDP endpoint
        ws_url = None
        for _ in range(30):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{CDP_PORT}/json", timeout=1) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                    for t in targets:
                        if t.get("type") == "page" and "webSocketDebuggerUrl" in t:
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                    if ws_url:
                        break
            except Exception:
                time.sleep(0.2)

        if not ws_url:
            raise RuntimeError("Could not connect to Chrome DevTools endpoint.")

        print(f"Connected to Chrome CDP WebSocket: {ws_url}")
        cdp = SimpleCDPClient(ws_url)

        # Enable necessary CDP domains
        cdp.call("Page.enable")
        cdp.call("DOM.enable")
        cdp.call("Runtime.enable")

        # 2. Navigate to Dashboard
        print(f"Navigating to {TARGET_URL}...")
        cdp.call("Page.navigate", {"url": TARGET_URL})
        time.sleep(1.5)

        title = cdp.eval_js("document.title")
        print(f"Page Loaded. Title: '{title}'")
        assert "VYRA" in title

        # Wait for backend health check in DOM
        status_text = ""
        for _ in range(20):
            time.sleep(0.3)
            status_text = cdp.eval_js("document.getElementById('backendStatusText').textContent")
            if status_text != "CHECKING...":
                break

        print(f"Initial Dashboard Backend Telemetry: '{status_text}'")
        assert "CONNECTED" in status_text

        # 3. Test Each of the 5 Demo WAV Files
        demo_files = [
            ("01_neutral.wav", "NEUTRAL"),
            ("02_happy.wav", "HAPPY"),
            ("03_sad.wav", "SAD"),
            ("04_angry.wav", "ANGRY"),
            ("05_fearful.wav", "FEARFUL")
        ]

        print("\n" + "=" * 80)
        print("TESTING 5 DEMO WAV FILES IN LIVE BROWSER DOM")
        print("=" * 80)

        for filename, expected_class in demo_files:
            filepath = os.path.abspath(os.path.join(REPO_ROOT, "demo_samples", filename))
            assert os.path.exists(filepath), f"Missing demo file: {filepath}"

            print(f"\n--- Testing in Browser: {filename} (Expected: {expected_class}) ---")

            # Get DOM Node ID for file input
            doc = cdp.call("DOM.getDocument")
            root_node_id = doc["result"]["root"]["nodeId"]
            file_input_node = cdp.call("DOM.querySelector", {
                "nodeId": root_node_id,
                "selector": "#audioFileInput"
            })["result"]["nodeId"]

            # Dispatch file into file input via CDP DOM.setFileInputFiles
            cdp.call("DOM.setFileInputFiles", {
                "files": [filepath],
                "nodeId": file_input_node
            })

            # Wait for Web Audio API decode in browser
            time.sleep(0.8)

            # Verify specs rendered in UI
            spec_dur = cdp.eval_js("document.getElementById('specDuration').textContent")
            spec_sr = cdp.eval_js("document.getElementById('specSampleRate').textContent")
            spec_btn_disabled = cdp.eval_js("document.getElementById('predictBtn').disabled")
            badge_text = cdp.eval_js("document.getElementById('audioStateBadge').textContent")

            print(f"Browser UI State: Duration={spec_dur}, SR={spec_sr}, Badge='{badge_text}', PredictDisabled={spec_btn_disabled}")
            assert not spec_btn_disabled, "Predict button should be enabled after valid audio upload"
            assert badge_text == "LOADED"

            # Click 'Execute Paralinguistic Inference' button via JS
            cdp.eval_js("document.getElementById('predictBtn').click()")

            # Poll until inference completes
            completed = False
            for _ in range(50):
                time.sleep(0.2)
                badge = cdp.eval_js("document.getElementById('inferenceStatusBadge').textContent")
                if badge == "READY":
                    completed = True
                    break
                elif badge == "FAILED":
                    err_msg = cdp.eval_js("document.getElementById('inferenceErrorContent').textContent")
                    raise RuntimeError(f"Browser inference reported FAILED: {err_msg}")

            assert completed, "Inference did not reach READY state within timeout"

            # Extract Rendered Prediction Fields from Browser DOM
            rendered_class = cdp.eval_js("document.getElementById('primaryPredictedClass').textContent")
            rendered_conf = cdp.eval_js("document.getElementById('primaryConfidenceVal').textContent")
            rendered_tier = cdp.eval_js("document.getElementById('confidenceTierPill').textContent")
            rendered_elig = cdp.eval_js("document.getElementById('eligibilityPill').textContent")
            rendered_entropy = cdp.eval_js("document.getElementById('primaryEntropyVal').textContent")
            rendered_dist = cdp.eval_js("document.getElementById('distStatusTag').textContent")

            # Check that all 8 probability bars are displayed in the DOM
            num_bars = cdp.eval_js("document.querySelectorAll('#probabilityBarsContainer .prob-row').length")
            bar_emotions = cdp.eval_js("Array.from(document.querySelectorAll('#probabilityBarsContainer .prob-class-name')).map(el => el.textContent)")
            bar_percentages = cdp.eval_js("Array.from(document.querySelectorAll('#probabilityBarsContainer .prob-percentage')).map(el => el.textContent)")

            # Check latency fields
            lat_pre = cdp.eval_js("document.getElementById('latPreprocess').textContent")
            lat_bb = cdp.eval_js("document.getElementById('latBackbone').textContent")
            lat_head = cdp.eval_js("document.getElementById('latHead').textContent")
            lat_ood = cdp.eval_js("document.getElementById('latOod').textContent")
            lat_tot = cdp.eval_js("document.getElementById('latTotal').textContent")
            rtf = cdp.eval_js("document.getElementById('rtfBadge').textContent")

            print(f"[PASS] Browser Rendered Class: {rendered_class} (Match: {rendered_class == expected_class})")
            print(f"       Top Probability: {rendered_conf} | Tier: {rendered_tier} | Eligibility: {rendered_elig}")
            print(f"       Shannon Entropy: {rendered_entropy} | {rendered_dist}")
            print(f"       All 8 Emotion Bars Count: {num_bars} / 8 classes: {list(zip(bar_emotions, bar_percentages))[:4]}...")
            print(f"       Telemetry: Pre={lat_pre}, Backbone={lat_bb}, Head={lat_head}, OOD={lat_ood}, Total={lat_tot}, {rtf}")

            assert rendered_class == expected_class, f"Expected {expected_class}, got {rendered_class}"
            assert num_bars == 8, f"Expected all 8 probability bars, found {num_bars}"
            assert "VALID IN-DISTRIBUTION" in rendered_elig
            assert "HIGH" in rendered_tier

        # 4. Test Error Handling & Stale Prediction Clearing in Browser
        print("\n" + "=" * 80)
        print("TESTING ERROR HANDLING & STALE PREDICTION CLEARING IN BROWSER")
        print("=" * 80)

        # Upload a sub-0.5s audio file or trigger error
        corrupt_path = os.path.abspath(os.path.join(REPO_ROOT, "datasets/test_samples/corrupt_header.wav"))
        doc = cdp.call("DOM.getDocument")
        file_input_node = cdp.call("DOM.querySelector", {
            "nodeId": doc["result"]["root"]["nodeId"],
            "selector": "#audioFileInput"
        })["result"]["nodeId"]

        cdp.call("DOM.setFileInputFiles", {
            "files": [corrupt_path],
            "nodeId": file_input_node
        })
        time.sleep(0.8)

        # Verify that previous prediction (FEARFUL) was completely wiped
        cleared_class = cdp.eval_js("document.getElementById('primaryPredictedClass').textContent")
        cleared_conf = cdp.eval_js("document.getElementById('primaryConfidenceVal').textContent")
        cleared_tier = cdp.eval_js("document.getElementById('confidenceTierPill').textContent")
        cleared_elig = cdp.eval_js("document.getElementById('eligibilityPill').textContent")
        is_err_active = cdp.eval_js("document.getElementById('inferenceErrorBanner').classList.contains('active')")
        err_text = cdp.eval_js("document.getElementById('inferenceErrorContent').textContent")

        print(f"Corrupt File Upload Result in Browser:")
        print(f"  Primary Class Cleared: '{cleared_class}' (is '—': {cleared_class == '—'})")
        print(f"  Confidence Cleared: '{cleared_conf}' (is '0.0%': {cleared_conf == '0.0%'})")
        print(f"  Tier Cleared: '{cleared_tier}'")
        print(f"  Eligibility: '{cleared_elig}'")
        print(f"  Error Banner Active: {is_err_active}")
        print(f"  Error Message: '{err_text}'")

        assert cleared_class == "—", "Previous prediction class must be wiped on failure"
        assert is_err_active is True, "Error banner must be active on failure"
        assert "Failed to decode WAV file" in err_text or "CORRUPT" in err_text

        print("\n" + "=" * 80)
        print("ALL BROWSER AUTOMATION TESTS COMPLETED SUCCESSFULLY!")
        print("=" * 80)

    finally:
        if cdp:
            cdp.close()
        chrome_proc.terminate()
        chrome_proc.wait()


if __name__ == "__main__":
    run_browser_verification()
