// Screenshot a web page with headless Brave/Chrome over the Chrome DevTools Protocol (no npm packages; Node 22+ has WebSocket).
// Used to capture the images in docs/images/ from the running cluster. Edit the browser path below if yours differs.
// Pass the Grafana password through an environment variable (--basic-env), never on the command line.
// node capture.mjs <out.png> <url> [--width 1600] [--height 1000] [--wait 6000] [--dpr 1] [--basic-env GRAFANA_PW --basic-user admin]
//                                 [--profile <dir to keep the browser cache>] [--eval "js to run after load"] [--eval-wait 2000] [--full]
import { spawn } from 'node:child_process';
import { writeFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const args = process.argv.slice(2);
const [out, url] = args;
const opt = (name, dflt) => { const i = args.indexOf('--' + name); return i >= 0 ? args[i + 1] : dflt; };
const width = +opt('width', 1600), height = +opt('height', 1000), wait = +opt('wait', 6000), dpr = +opt('dpr', 1);
const evalJs = opt('eval', null), evalWait = +opt('eval-wait', 2000), full = args.includes('--full');
const basicEnv = opt('basic-env', null), basicUser = opt('basic-user', 'admin');
const port = 9300 + Math.floor(Math.random() * 600);
const profileOpt = opt('profile', null);
const profile = profileOpt ?? mkdtempSync(join(tmpdir(), 'brave-shot-'));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const brave = spawn('/usr/bin/brave-browser', [
  '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check', '--hide-scrollbars',
  `--user-data-dir=${profile}`, `--remote-debugging-port=${port}`, `--window-size=${width},${height}`, 'about:blank',
], { stdio: 'ignore', detached: true });   // own process group, so every child can be killed

async function main() {
  let target;
  for (let i = 0; i < 60 && !target; i++) {
    try { target = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === 'page'); } catch {}
    if (!target) await sleep(250);
  }
  if (!target) throw new Error('browser did not start');
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let id = 0; const pending = new Map(); const waiters = [];
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.id && pending.has(msg.id)) { const { res, rej } = pending.get(msg.id); pending.delete(msg.id); msg.error ? rej(new Error(JSON.stringify(msg.error))) : res(msg.result); }
    else if (msg.method) waiters.filter((w) => w.method === msg.method).forEach((w) => w.res(msg.params));
  };
  const send = (method, params = {}) => new Promise((res, rej) => { const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method, params })); });
  const once = (method, timeout = 30000) => new Promise((res) => { waiters.push({ method, res }); setTimeout(() => res(null), timeout); });

  await send('Page.enable'); await send('Network.enable');
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: dpr, mobile: false });
  if (basicEnv) {
    const pw = process.env[basicEnv]; if (!pw) throw new Error(`env ${basicEnv} is empty`);
    await send('Network.setExtraHTTPHeaders', { headers: { Authorization: 'Basic ' + Buffer.from(`${basicUser}:${pw}`).toString('base64') } });
  }
  const loaded = once('Page.loadEventFired');
  await send('Page.navigate', { url }); await loaded; await sleep(wait);
  if (evalJs) { await send('Runtime.evaluate', { expression: evalJs, awaitPromise: true }); await sleep(evalWait); }
  let clip;
  if (full) {
    const m = await send('Page.getLayoutMetrics'); const c = m.cssContentSize || m.contentSize;
    await send('Emulation.setDeviceMetricsOverride', { width, height: Math.ceil(c.height), deviceScaleFactor: dpr, mobile: false }); await sleep(1500);
  }
  const shot = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  writeFileSync(out, Buffer.from(shot.data, 'base64'));
  const title = await send('Runtime.evaluate', { expression: 'document.title' });
  console.log(`saved ${out} (${Buffer.from(shot.data, 'base64').length} bytes) title="${title.result.value}"`);
  ws.close();
}
try { await main(); } catch (e) { console.error('FAILED:', e.message); process.exitCode = 1; }
finally { try { process.kill(-brave.pid, 'SIGKILL'); } catch { brave.kill('SIGKILL'); } await sleep(300); if (!profileOpt) { try { rmSync(profile, { recursive: true, force: true }); } catch {} } }
