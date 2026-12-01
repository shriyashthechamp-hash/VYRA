const { spawn } = require("child_process");
const http = require("http");
const fs = require("fs");
const path = require("path");

function getJson(url) {
  return new Promise((resolve, reject) => {
    http.get(url, (res) => {
      let data = "";
      res.on("data", (chunk) => (data += chunk));
      res.on("end", () => {
        try {
          resolve(JSON.parse(data));
        } catch (e) {
          reject(e);
        }
      });
    }).on("error", reject);
  });
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function run() {
  console.log("Launching headless Chrome...");
  const chrome = spawn(
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    [
      "--headless",
      "--disable-gpu",
      "--remote-debugging-port=9222",
      "--window-size=1440,900",
      "about:blank",
    ],
    { stdio: "ignore" }
  );

  await sleep(1500);

  try {
    const list = await getJson("http://127.0.0.1:9222/json/list");
    console.log("Found tabs:", list.length);
    const target = list[0];
    const wsUrl = target.webSocketDebuggerUrl;

    const ws = new WebSocket(wsUrl);

    let id = 1;
    const callbacks = new Map();

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.method === "Runtime.consoleAPICalled") {
        console.log("[BROWSER CONSOLE]", msg.params.type, msg.params.args.map((a) => a.value || a.description).join(" "));
      } else if (msg.method === "Runtime.exceptionThrown") {
        console.error("[BROWSER EXCEPTION]", msg.params.exceptionDetails);
      }
      if (msg.id && callbacks.has(msg.id)) {
        callbacks.get(msg.id)(msg);
        callbacks.delete(msg.id);
      }
    };

    await new Promise((r) => (ws.onopen = r));

    function send(method, params = {}) {
      return new Promise((resolve) => {
        const msgId = id++;
        callbacks.set(msgId, resolve);
        ws.send(JSON.stringify({ id: msgId, method, params }));
      });
    }

    await send("Page.enable");
    await send("Runtime.enable");

    async function capture(url, outPath, width = 1440, height = 900) {
      console.log(`\nNavigating to ${url}...`);
      await send("Emulation.setDeviceMetricsOverride", {
        width,
        height,
        deviceScaleFactor: 1,
        mobile: width < 600,
      });

      await send("Page.navigate", { url });
      await sleep(2500);

      const shot = await send("Page.captureScreenshot", { format: "png" });
      const buffer = Buffer.from(shot.result.data, "base64");
      fs.writeFileSync(outPath, buffer);
      console.log(`Saved screenshot to ${outPath} (${buffer.length} bytes)`);
    }

    // 1. Landing Desktop
    await capture("http://localhost:5173/?mode=landing", "docs/screenshots/01_landing_desktop.png", 1440, 900);

    // 2. Landing Mobile
    await capture("http://localhost:5173/?mode=landing", "docs/screenshots/02_landing_mobile.png", 390, 844);

    // 3. Application Overview Desktop
    await capture("http://localhost:5173/?mode=workspace&view=overview", "docs/screenshots/03_app_overview_desktop.png", 1440, 900);

    // 4. Audio Workspace Desktop
    await capture("http://localhost:5173/?mode=workspace&view=audio-intelligence", "docs/screenshots/04_app_audio_workspace_desktop.png", 1440, 900);

    // 4b. Audio Workspace with Active Prediction Executed
    console.log("Triggering neutral sample inference...");
    await send("Runtime.evaluate", {
      expression: `
        (() => {
          const btn = Array.from(document.querySelectorAll('button')).find(b => b.textContent.toLowerCase().includes('neutral'));
          if (btn) {
            btn.click();
            console.log('Clicked neutral button:', btn.textContent);
          } else {
            console.log('Neutral button not found');
          }
        })()
      `
    });
    await sleep(2500);

    await send("Runtime.evaluate", {
      expression: `
        (() => {
          const runBtn = Array.from(document.querySelectorAll('button')).find(b => b.textContent.toLowerCase().includes('run paralinguistic'));
          if (runBtn) {
            runBtn.click();
            console.log('Clicked run inference button:', runBtn.textContent);
          } else {
            console.log('Run button not found or disabled');
          }
        })()
      `
    });
    console.log("Waiting for WavLM inference execution...");
    await sleep(4000);

    const shot6 = await send("Page.captureScreenshot", { format: "png" });
    const buffer6 = Buffer.from(shot6.result.data, "base64");
    fs.writeFileSync("docs/screenshots/06_app_audio_inference_desktop.png", buffer6);
    console.log(`Saved screenshot to docs/screenshots/06_app_audio_inference_desktop.png (${buffer6.length} bytes)`);

    // 5. Application Overview Mobile
    await capture("http://localhost:5173/?mode=workspace&view=overview", "docs/screenshots/05_app_overview_mobile.png", 390, 844);

    // 6. Live Telemetry Desktop
    await capture("http://localhost:5173/?mode=workspace&view=live-analysis", "docs/screenshots/07_app_live_telemetry_desktop.png", 1440, 900);

    // 7. Model Intelligence Desktop
    await capture("http://localhost:5173/?mode=workspace&view=model-intelligence", "docs/screenshots/08_app_model_intelligence_desktop.png", 1440, 900);

    // 8. Datasets & Provenance Desktop
    await capture("http://localhost:5173/?mode=workspace&view=experiments", "docs/screenshots/09_app_experiments_desktop.png", 1440, 900);

    // 9. System & Diagnostics Desktop
    await capture("http://localhost:5173/?mode=workspace&view=settings", "docs/screenshots/10_app_diagnostics_desktop.png", 1440, 900);

    ws.close();
  } catch (err) {
    console.error("Execution error:", err);
  } finally {
    chrome.kill();
  }
}

run();
