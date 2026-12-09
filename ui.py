"""Map UI: see what the bot believes about the current map, and correct it.

Run:  python ui.py        then open http://localhost:8765

Shows the minimap with the bot's learned platforms (stood on / minimap guess / not real),
ropes and ladders, moves that worked, the target and the character, plus the bot's log.
Corrections are written to layouts/<map>_hints.json; a running bot applies them within a
couple of seconds (a stopped bot applies them when it next starts on that map).
Only listens on localhost.
"""
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parent
LAYOUTS = ROOT / "layouts"
LOGS = ROOT / "logs"
PORT = 8765


def read_json(p, default):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def current_key():
    live = read_json(LOGS / "live.json", {})
    if live.get("key"):
        return live["key"], live
    worlds = sorted(LAYOUTS.glob("*_world.json"), key=lambda p: p.stat().st_mtime)
    return (worlds[-1].name[:-len("_world.json")] if worlds else None), live


def log_tail(n=30):
    logs = sorted(LOGS.glob("hunt_*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return []
    lines = logs[-1].read_text(errors="replace").splitlines()
    lines = [l for l in lines if "[status]" not in l]
    return lines[-n:]


def state():
    key, live = current_key()
    if key is None:
        return {"key": None}
    world = read_json(LAYOUTS / f"{key}_world.json", {"platforms": [], "edges": []})
    layout = read_json(LAYOUTS / f"{key}.json", {})
    return {
        "key": key,
        "live": live,
        "live_age": time.time() - live.get("time", 0) if live else None,
        "dot_offset": live.get("dot_offset") or layout.get("dot_offset") or 0,
        "platforms": world.get("platforms", []),
        "edges": world.get("edges", []),
        "climbables": layout.get("climbables", []),
        "hints": read_json(LAYOUTS / f"{key}_hints.json", {}),
        "log": log_tail(),
    }


def add_hint(h):
    key, _ = current_key()
    if key is None:
        raise ValueError("no map yet")
    path = LAYOUTS / f"{key}_hints.json"
    hints = read_json(path, {})
    hints.setdefault("platforms", {})
    hints.setdefault("moves", [])
    hints.setdefault("ropes", [])
    if h["type"] == "platform":
        if h["mark"] in (None, "", "clear"):
            hints["platforms"][str(h["id"])] = None
        else:
            hints["platforms"][str(h["id"])] = h["mark"]
    elif h["type"] == "move":
        hints["moves"] = [m for m in hints["moves"]
                          if not (m["a"] == h["a"] and m["b"] == h["b"] and m["kind"] == h["kind"])]
        hints["moves"].append({k: h[k] for k in ("a", "b", "kind", "x", "verdict")})
    elif h["type"] == "rope":
        hints["ropes"] = [r for r in hints["ropes"] if abs(r["x"] - h["x"]) > 1.5]
        hints["ropes"].append({"x": h["x"], "verdict": h["verdict"]})
    else:
        raise ValueError("unknown hint")
    path.write_text(json.dumps(hints, indent=1))
    return hints


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bot Map</title>
<style>
:root { --bg:#16181d; --panel:#20232a; --text:#e6e6e6; --muted:#9aa0a6; --line:#33373f;
        --green:#3ddc84; --grey:#a0a4ab; --red:#ff5c5c; --blue:#5cb8ff; --orange:#ffa94d;
        --yellow:#ffd43b; --pink:#ff4fd8; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:14px system-ui, sans-serif; }
header { padding:10px 16px; border-bottom:1px solid var(--line); display:flex; gap:16px; align-items:baseline; flex-wrap:wrap; }
header h1 { font-size:16px; margin:0; }
header .muted { color:var(--muted); font-size:13px; }
main { display:flex; gap:16px; padding:16px; flex-wrap:wrap; }
#wrap { overflow:auto; max-width:100%; border:1px solid var(--line); border-radius:6px; background:#000; }
canvas { display:block; cursor:crosshair; }
aside { flex:1; min-width:300px; display:flex; flex-direction:column; gap:12px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:12px; }
.card h2 { font-size:14px; margin:0 0 8px; }
button { background:#2d313a; color:var(--text); border:1px solid #444a55; border-radius:4px; padding:5px 9px; margin:2px 4px 2px 0; cursor:pointer; font-size:13px; }
button:hover { background:#3a3f4a; }
button.good { border-color:var(--green); } button.bad { border-color:var(--red); }
button.safe { border-color:var(--blue); } button.avoid { border-color:var(--orange); }
select, input { background:#15171b; color:var(--text); border:1px solid #444a55; border-radius:4px; padding:4px; font-size:13px; }
.legend span { display:inline-block; margin-right:12px; font-size:12px; color:var(--muted); }
.legend i { display:inline-block; width:14px; height:4px; vertical-align:middle; margin-right:4px; }
pre { margin:0; font:12px ui-monospace, Consolas, monospace; white-space:pre-wrap; max-height:260px; overflow:auto; color:#cfd3d8; }
.muted { color:var(--muted); }
table { border-collapse:collapse; width:100%; font-size:13px; }
td { padding:3px 4px; border-top:1px solid var(--line); }
</style></head><body>
<header><h1>Bot Map</h1><span class="muted" id="status">loading…</span></header>
<main>
  <div>
    <div id="wrap"><canvas id="c"></canvas></div>
    <div class="legend" style="margin-top:8px">
      <span><i style="background:var(--green)"></i>stood on</span>
      <span><i style="background:var(--grey)"></i>minimap guess</span>
      <span><i style="background:var(--red)"></i>not real</span>
      <span><i style="background:var(--blue)"></i>your rest spot</span>
      <span><i style="background:var(--orange)"></i>avoid</span>
      <span><i style="background:var(--yellow)"></i>rope/ladder</span>
      <span><i style="background:#fff"></i>move that worked</span>
      <span><i style="background:var(--pink)"></i>target</span>
    </div>
    <div class="muted" style="margin-top:6px;font-size:12px">Click a platform or rope to select it. Shift-click a second platform to see or teach moves between them.</div>
  </div>
  <aside>
    <div class="card" id="sel"><h2>Selection</h2><div class="muted">Nothing selected.</div></div>
    <div class="card"><h2>Bot log</h2><pre id="log"></pre></div>
  </aside>
</main>
<script>
const S = 5;
let st = null, img = new Image(), imgOk = false, selA = null, selB = null, selRope = null;
img.onload = () => { imgOk = true; draw(); };
const c = document.getElementById('c'), g = c.getContext('2d');
const col = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

function lvlAt(p, x) {
  if (!p.profile || !p.profile.length) return p.level;
  const pr = p.profile; if (x <= pr[0][0]) return pr[0][1];
  for (let i = 1; i < pr.length; i++) if (x <= pr[i][0]) {
    const [x0, y0] = pr[i-1], [x1, y1] = pr[i]; return y0 + (y1 - y0) * (x - x0) / Math.max(1e-6, x1 - x0); }
  return pr[pr.length-1][1];
}
const plat = id => st.platforms.find(p => p.id === id);
const hintOf = id => (st.hints.platforms || {})[String(id)];

async function load() {
  try {
    st = await (await fetch('/api/state')).json();
  } catch (e) { document.getElementById('status').textContent = 'UI server not reachable'; return; }
  if (!st.key) { document.getElementById('status').textContent = 'no map data yet - run the bot once'; return; }
  const age = st.live_age == null ? null : Math.round(st.live_age);
  const live = age != null && age < 15;
  const conf = st.platforms.filter(p => p.confirmed && !p.dead).length;
  const proven = st.edges.filter(e => e.ok > 0).length;
  document.getElementById('status').textContent =
    `${st.key} · ${st.platforms.filter(p => !p.dead).length} platforms (${conf} stood on) · ${proven} proven moves · ` +
    (live ? `bot running` + (st.live.target != null ? ` · target ${st.live.target}: ${st.live.target_why}` : '') : 'bot not running');
  img.src = '/minimap.png?t=' + Date.now();
  document.getElementById('log').textContent = st.log.join('\n');
  const pre = document.getElementById('log'); pre.scrollTop = pre.scrollHeight;
  draw(); panel();
}

function draw() {
  if (!st || !st.key) return;
  const W = imgOk ? img.width * S : 1200, H = imgOk ? img.height * S : 600;
  c.width = W; c.height = H;
  g.imageSmoothingEnabled = false;
  g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
  if (imgOk) { g.globalAlpha = 0.45; g.drawImage(img, 0, 0, W, H); g.globalAlpha = 1; }
  const D = st.dot_offset;
  for (const e of st.edges) {
    if (!e.ok) continue;
    const a = plat(e.a), b = plat(e.b); if (!a || !b || a.dead || b.dead) continue;
    arrow(e.x * S, (lvlAt(a, e.x) + D) * S, ((b.x0 + b.x1) / 2) * S, (b.level + D) * S, 'rgba(255,255,255,0.75)');
  }
  for (const r of st.climbables) {
    const dead = r.dead || ((st.hints.ropes || []).find(h => Math.abs(h.x - r.x) <= 1.5 && h.verdict === 'dead'));
    g.strokeStyle = dead ? col('--red') : (r.verified ? col('--yellow') : '#8a7a2a');
    g.lineWidth = selRope && Math.abs(selRope.x - r.x) < 0.01 ? 5 : 3;
    g.beginPath(); g.moveTo(r.x * S, (r.bottom + D) * S); g.lineTo(r.x * S, (r.top + D) * S); g.stroke();
  }
  for (const p of st.platforms) {
    const h = hintOf(p.id);
    let cl = p.dead ? col('--red') : (p.confirmed ? col('--green') : col('--grey'));
    if (h === 'safe') cl = col('--blue'); if (h === 'avoid') cl = col('--orange');
    const sel = (selA === p.id || selB === p.id);
    g.strokeStyle = cl; g.lineWidth = sel ? 6 : 3; g.setLineDash(p.dead ? [6, 4] : []);
    g.beginPath();
    const steps = Math.max(2, Math.round(p.x1 - p.x0));
    for (let i = 0; i <= steps; i++) {
      const x = p.x0 + (p.x1 - p.x0) * i / steps, y = (lvlAt(p, x) + D) * S;
      i ? g.lineTo(x * S, y) : g.moveTo(x * S, y);
    }
    g.stroke(); g.setLineDash([]);
    g.fillStyle = cl; g.font = '12px system-ui';
    g.fillText(p.id, p.x0 * S, (lvlAt(p, p.x0) + D) * S - 5);
    if (sel) { g.strokeStyle = '#fff'; g.lineWidth = 1; g.strokeRect(p.x0 * S - 3, (p.level + D) * S - 9, (p.x1 - p.x0) * S + 6, 14); }
  }
  if (st.live && st.live.target != null) {
    const t = plat(st.live.target);
    if (t) { g.strokeStyle = col('--pink'); g.lineWidth = 2;
      g.strokeRect(t.x0 * S - 5, (t.level + D) * S - 12, (t.x1 - t.x0) * S + 10, 18); }
  }
  if (st.live && st.live.pos && st.live_age < 15) {
    g.strokeStyle = '#ff3030'; g.lineWidth = 2;
    g.beginPath(); g.arc(st.live.pos[0] * S, st.live.pos[1] * S, 7, 0, 7); g.stroke();
  }
}
function arrow(x0, y0, x1, y1, color) {
  g.strokeStyle = color; g.lineWidth = 1;
  g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
  const a = Math.atan2(y1 - y0, x1 - x0);
  g.beginPath(); g.moveTo(x1, y1);
  g.lineTo(x1 - 8 * Math.cos(a - 0.4), y1 - 8 * Math.sin(a - 0.4));
  g.lineTo(x1 - 8 * Math.cos(a + 0.4), y1 - 8 * Math.sin(a + 0.4)); g.closePath();
  g.fillStyle = color; g.fill();
}

c.addEventListener('click', ev => {
  if (!st) return;
  const r = c.getBoundingClientRect();
  const mx = (ev.clientX - r.left) * (c.width / r.width) / S, my = (ev.clientY - r.top) * (c.height / r.height) / S;
  const D = st.dot_offset;
  let best = null, bd = 2.2;
  for (const p of st.platforms) {
    if (mx < p.x0 - 1 || mx > p.x1 + 1) continue;
    const d = Math.abs(my - (lvlAt(p, mx) + D)); if (d < bd) { bd = d; best = p; }
  }
  let rope = null;
  for (const q of st.climbables)
    if (Math.abs(mx - q.x) < 1.2 && my > q.top + D - 1 && my < q.bottom + D + 1) rope = q;
  if (best) {
    selRope = null;
    if (ev.shiftKey && selA != null && best.id !== selA) selB = best.id; else { selA = best.id; selB = null; }
  } else if (rope) { selRope = rope; selA = selB = null; }
  else { selA = selB = null; selRope = null; }
  draw(); panel();
});

async function hint(h) {
  const r = await fetch('/api/hint', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(h)});
  if (!r.ok) alert(await r.text());
  await load();
}
function esc(s) { return String(s).replace(/[&<>]/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[ch])); }

function panel() {
  const el = document.getElementById('sel');
  if (!st || !st.key) return;
  if (selRope) {
    const r = selRope;
    el.innerHTML = `<h2>Rope/ladder at x=${r.x.toFixed(1)}</h2>
      <div class="muted">from level ${r.bottom.toFixed(1)} up to ${r.top.toFixed(1)} · ${r.verified ? 'climbed by the bot' : 'seen, not climbed yet'}${r.dead ? ' · marked useless' : ''}</div>
      <div style="margin-top:8px"><button class="bad" onclick="hint({type:'rope',x:${r.x},verdict:'dead'})">Leads nowhere / can't climb</button>
      <button class="good" onclick="hint({type:'rope',x:${r.x},verdict:'ok'})">It works</button></div>`;
    return;
  }
  if (selA == null) { el.innerHTML = '<h2>Selection</h2><div class="muted">Nothing selected.</div>'; return; }
  const a = plat(selA);
  if (!a) { selA = null; el.innerHTML = '<h2>Selection</h2><div class="muted">Nothing selected.</div>'; return; }
  if (selB == null) {
    const h = hintOf(a.id);
    el.innerHTML = `<h2>Platform ${a.id}</h2>
      <div class="muted">x ${a.x0.toFixed(0)}–${a.x1.toFixed(0)}, level ${a.level.toFixed(1)} · ${a.dead ? 'not real' : a.confirmed ? 'stood on' : 'minimap guess'}
      · monsters seen ${a.mob_seen || 0}× · hurt ${a.hurt || 0}×${h ? ' · your mark: ' + h : ''}</div>
      <div style="margin-top:8px">
      <button class="bad" onclick="hint({type:'platform',id:${a.id},mark:'fake'})">Not a real platform</button>
      <button class="safe" onclick="hint({type:'platform',id:${a.id},mark:'safe'})">Good rest spot</button>
      <button class="avoid" onclick="hint({type:'platform',id:${a.id},mark:'avoid'})">Avoid</button>
      <button onclick="hint({type:'platform',id:${a.id},mark:'clear'})">Clear mark</button></div>
      <div class="muted" style="margin-top:8px;font-size:12px">Shift-click another platform to see or teach moves from ${a.id} to it.</div>`;
    return;
  }
  const b = plat(selB);
  const rows = st.edges.filter(e => (e.a === a.id && e.b === b.id) || (e.a === b.id && e.b === a.id));
  const side = (b.x0 + b.x1) / 2 > (a.x0 + a.x1) / 2 ? 'right' : 'left';
  const edgeX = side === 'right' ? a.x1 - 0.5 : a.x0 + 0.5;
  el.innerHTML = `<h2>Moves between ${a.id} and ${b.id}</h2>
    ${rows.length ? '<table>' + rows.map(e => `<tr><td>${e.a} → ${e.b}</td><td>${esc(e.kind)} at x=${e.x}</td>
      <td>worked ${e.ok}× · failed ${e.fail}×</td>
      <td><button class="good" onclick="hint({type:'move',a:${e.a},b:${e.b},kind:'${e.kind}',x:${e.x},verdict:'works'})">works</button>
      <button class="bad" onclick="hint({type:'move',a:${e.a},b:${e.b},kind:'${e.kind}',x:${e.x},verdict:'broken'})">doesn't</button></td></tr>`).join('') + '</table>'
      : '<div class="muted">The bot has no recorded moves between these yet.</div>'}
    <div style="margin-top:10px"><b>Teach a move</b> from ${a.id} to ${b.id}:<br>
    <select id="kind">${['walk','jump_left','jump_right','jump_up','climb','descend','drop','walk_off'].map(k =>
      `<option ${k === 'jump_' + side ? 'selected' : ''}>${k}</option>`).join('')}</select>
    at x=<input id="tx" size="6" value="${edgeX.toFixed(1)}">
    <button class="good" onclick="hint({type:'move',a:${a.id},b:${b.id},kind:document.getElementById('kind').value,x:parseFloat(document.getElementById('tx').value),verdict:'works'})">Teach</button></div>
    <div class="muted" style="margin-top:6px;font-size:12px">x is where on platform ${a.id} the move starts (minimap px). Jumps start near the edge.</div>`;
}

load(); setInterval(load, 2000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif path == "/api/state":
            self._send(200, json.dumps(state()).encode(), "application/json")
        elif path == "/minimap.png":
            p = LOGS / "live_minimap.png"
            if p.exists():
                self._send(200, p.read_bytes(), "image/png")
            else:
                self._send(404, b"no minimap yet", "text/plain")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/hint":
            return self._send(404, b"not found", "text/plain")
        try:
            n = int(self.headers.get("Content-Length", 0))
            h = json.loads(self.rfile.read(n))
            add_hint(h)
            self._send(200, b'{"ok":true}', "application/json")
        except Exception as e:
            self._send(400, str(e).encode(), "text/plain")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"map UI on http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
