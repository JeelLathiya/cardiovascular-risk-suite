// Records frames of the dashboard for the README GIF.
// node reports/record_demo.mjs file:///full/path/to/docs/index.html frames_dir
// then make the GIF with ffmpeg:
//   ffmpeg -framerate 8 -i frames_dir/f_%04d.png -vf "fps=6,scale=640:-1:flags=lanczos,palettegen=max_colors=48:stats_mode=diff" pal.png
//   ffmpeg -framerate 8 -i frames_dir/f_%04d.png -i pal.png -lavfi "fps=6,scale=640:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=none:diff_mode=rectangle" reports/figures/dashboard_demo.gif
import { spawn } from "node:child_process";
import { writeFileSync, mkdirSync } from "node:fs";

const [url, out] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const W = 1280, H = 720, port = 9400 + Math.floor(Math.random() * 400);
const chrome = spawn("google-chrome", ["--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
  `--remote-debugging-port=${port}`, `--window-size=${W},${H}`, "about:blank"], { stdio: "ignore" });
const sleep = ms => new Promise(r => setTimeout(r, ms));

let ws;
for (let i = 0; i < 50 && !ws; i++) {
  try {
    const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
    const p = list.find(t => t.type === "page");
    if (p) ws = new WebSocket(p.webSocketDebuggerUrl);
  } catch {}
  await sleep(200);
}
if (ws.readyState !== 1) await new Promise(r => ws.onopen = r);
let id = 0;
const pend = new Map();
ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); } };
const send = (method, params = {}) => new Promise(r => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const js = expr => send("Runtime.evaluate", { expression: expr });

await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url });
await sleep(3000);

let n = 0;
const shot = async () => {
  const r = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(`${out}/f_${String(n++).padStart(4, "0")}.png`, Buffer.from(r.result.data, "base64"));
};
const hold = async (frames, ms = 110) => { for (let i = 0; i < frames; i++) { await shot(); await sleep(ms); } };
const setInput = (el, v) => js(`(() => { const e = document.getElementById("${el}"); e.value = ${JSON.stringify(v)};
  e.dispatchEvent(new Event("input", { bubbles: true })); e.dispatchEvent(new Event("change", { bubbles: true })); })()`);

// start screen with the heartbeat
await hold(18);
// step 1 - the data
await js("goTo(1)"); await hold(22);
// step 2 - patterns
await js("goTo(2)"); await hold(22);
// step 3 - the models, then raise the blood pressure in the form
await js("goTo(3)"); await hold(12);
await js(`document.querySelector('#tab3 [data-p="1"]').click()`); await hold(8);
// the blood pressure field is in the section that has it, open that one
await js(`(() => { const f = document.getElementById("ap_hi").closest("fieldset");
  const i = [...document.querySelectorAll("#form fieldset")].indexOf(f);
  document.querySelector('#ftabs [data-i="' + i + '"]').click(); })()`); await hold(6);
for (const v of [140, 160, 180]) { await setInput("ap_hi", v); await hold(6); }
await hold(8);
// step 4 - the line, drag the screening threshold down and up
await js("goTo(4)"); await hold(14);
for (let t = 37.5; t >= 15; t -= 2.5) { await setInput("thr", t); await hold(1, 60); }
await hold(5);
for (let t = 15; t <= 65; t += 2.5) { await setInput("thr", t); await hold(1, 60); }
await hold(5);
await js(`document.getElementById("thr-reset").click()`); await hold(8);
// switch to the stroke model on the same step
await js(`document.querySelector('#ds [data-ds="stroke"]').click()`); await hold(16);
// step 5 - how it's built
await js("goTo(5)"); await hold(20);

console.log("frames:", n);
ws.close();
chrome.kill();
process.exit(0);
