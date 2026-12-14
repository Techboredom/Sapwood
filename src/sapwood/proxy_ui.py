"""Self-contained zero-dependency Web Admin Dashboard for ``sapwood-proxy``."""

from __future__ import annotations

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sapwood Control Plane</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --panel-2: #1f2630;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #3fb950;
    --accent-2: #58a6ff;
    --warn: #d29922;
    --err: #f85149;
    --radius: 8px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 0; background: var(--bg); color: var(--text);
    font-family: var(--sans); font-size: 14px; line-height: 1.5;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding: 14px 24px; border-bottom: 1px solid var(--border);
    background: var(--panel); position: sticky; top: 0; z-index: 10;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 17px; }
  .brand-dot {
    width: 10px; height: 10px; border-radius: 50%; background: var(--accent);
    box-shadow: 0 0 8px var(--accent);
  }
  .toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  main { max-width: 1280px; margin: 0 auto; padding: 20px 24px 48px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 20px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 16px;
  }
  .section { margin-bottom: 20px; }
  .section-head {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; margin-bottom: 12px;
  }
  h2 { margin: 0; font-size: 15px; font-weight: 600; letter-spacing: 0.2px; }
  .kpi-label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi-val { font-size: 24px; font-weight: 700; margin-top: 4px; font-family: var(--mono); }
  .kpi-sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .badge {
    display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px;
    border-radius: 999px; font-size: 12px; font-weight: 600; font-family: var(--mono);
  }
  .b-ok { background: rgba(63,185,80,.15); color: var(--accent); border: 1px solid rgba(63,185,80,.35); }
  .b-err { background: rgba(248,81,73,.15); color: var(--err); border: 1px solid rgba(248,81,73,.35); }
  .b-warn { background: rgba(210,153,34,.15); color: var(--warn); border: 1px solid rgba(210,153,34,.35); }
  .b-info { background: rgba(88,166,255,.15); color: var(--accent-2); border: 1px solid rgba(88,166,255,.35); }
  .b-muted { background: var(--panel-2); color: var(--muted); border: 1px solid var(--border); }
  button, input, select {
    font-family: inherit; font-size: 13px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--panel-2); color: var(--text);
    padding: 6px 11px;
  }
  input:focus { outline: none; border-color: var(--accent-2); }
  button { cursor: pointer; font-weight: 500; transition: background .15s, border-color .15s; }
  button:hover { background: #29323e; border-color: #48525e; }
  button.primary { background: #238636; border-color: #2ea043; color: #fff; }
  button.primary:hover { background: #2ea043; }
  button.danger { background: rgba(248,81,73,.12); border-color: rgba(248,81,73,.4); color: var(--err); }
  button.danger:hover { background: rgba(248,81,73,.25); }
  a.link { color: var(--accent-2); text-decoration: none; font-size: 13px; }
  a.link:hover { text-decoration: underline; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }
  tr:last-child td { border-bottom: none; }
  .mono { font-family: var(--mono); font-size: 12px; }
  .form-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 12px; }
  .form-row input { flex: 1 1 220px; }
  .bar-wrap { width: 100%; height: 8px; background: var(--panel-2); border-radius: 4px; overflow: hidden; margin-top: 6px; }
  .bar-fill { height: 100%; background: var(--accent-2); transition: width .25s; }
  .toast {
    position: fixed; bottom: 20px; right: 20px; max-width: 440px;
    background: var(--panel-2); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 10px 14px; font-size: 13px; box-shadow: 0 8px 24px rgba(0,0,0,.45);
    display: none; z-index: 99;
  }
  .toast.show { display: block; }
  .empty { color: var(--muted); text-align: center; padding: 18px; }
  .table-wrap { overflow-x: auto; }
  .muted { color: var(--muted); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="brand-dot" id="status-dot"></span>
    <span>Sapwood Control Plane</span>
    <span class="badge b-muted" id="uptime-badge">connecting...</span>
  </div>
  <div class="toolbar">
    <input type="password" id="admin-token" placeholder="Admin token (if enabled)" style="width:190px">
    <label style="display:flex;align-items:center;gap:6px;color:var(--muted);font-size:13px;">
      <input type="checkbox" id="auto-refresh" checked> Auto-refresh (5s)
    </label>
    <button onclick="refreshAll()">Refresh</button>
    <a class="link" href="/metrics" target="_blank">/metrics</a>
    <a class="link" href="/healthz" target="_blank">/healthz</a>
  </div>
</header>

<main>
  <div class="grid" id="kpi-grid">
    <div class="card"><div class="kpi-label">Total Requests</div><div class="kpi-val" id="k-reqs">-</div><div class="kpi-sub" id="k-chats">- chat completions</div></div>
    <div class="card"><div class="kpi-label">Windowed / Compacted</div><div class="kpi-val" id="k-win">-</div><div class="kpi-sub" id="k-dropped">- turns dropped</div></div>
    <div class="card"><div class="kpi-label">BM25 Retrievals</div><div class="kpi-val" id="k-rag">-</div><div class="kpi-sub" id="k-trunc">- msgs truncated</div></div>
    <div class="card"><div class="kpi-label">Tracked Sessions</div><div class="kpi-val" id="k-convs">-</div><div class="kpi-sub" id="k-errs">- upstream errors</div></div>
    <div class="card"><div class="kpi-label">Upstreams Healthy</div><div class="kpi-val" id="k-up">-</div><div class="kpi-sub" id="k-models">- models discovered</div></div>
  </div>

  <!-- Upstream Model Endpoints -->
  <div class="card section">
    <div class="section-head">
      <h2>Upstream Model Endpoints</h2>
      <span class="muted" id="state-file-info"></span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model Route</th>
            <th>Upstream URL(s)</th>
            <th>Health</th>
            <th>Latency</th>
            <th>Discovered Models &amp; Context</th>
            <th></th>
          </tr>
        </thead>
        <tbody id="endpoints-body">
          <tr><td colspan="6" class="empty">Loading endpoints...</td></tr>
        </tbody>
      </table>
    </div>
    <div class="form-row">
      <input type="text" id="ep-model" placeholder="Model ID (e.g. llama-3.1-8b)">
      <input type="text" id="ep-url" placeholder="Upstream URL(s), e.g. http://vllm:8000 (use | for multiple replicas)">
      <button onclick="probeEndpoint()">Test / Discover</button>
      <button class="primary" onclick="addEndpoint()">Add / Update Endpoint</button>
    </div>
    <div id="probe-result" class="muted mono" style="margin-top:8px;"></div>
  </div>

  <!-- Sapwood KV Cache Server -->
  <div class="card section" id="kv-section">
    <div class="section-head">
      <h2>Sapwood KV Cache Server</h2>
      <div style="display:flex;gap:8px;align-items:center;">
        <span id="kv-status-badge" class="badge b-muted">not configured</span>
        <button id="btn-gc" onclick="runKvAction('gc')" disabled>Run Orphan GC</button>
        <button id="btn-evict" onclick="runKvAction('evict')" disabled>Trigger Eviction</button>
      </div>
    </div>
    <div id="kv-body" class="muted">Pass <code>--kv-server host:port</code> (or <code>SAPWOOD_PROXY_KV_SERVER</code>) to monitor and manage <code>sapwood-kv-server</code> here.</div>
  </div>

  <!-- Recent Chat Requests -->
  <div class="card section">
    <div class="section-head">
      <h2>Recent Chat Requests</h2>
      <span class="muted">Last 50 `/v1/chat/completions` calls</span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Time</th>
            <th>Model</th>
            <th>Upstream</th>
            <th>Status</th>
            <th>Latency</th>
            <th>Tokens / Limit</th>
            <th>Windowing</th>
          </tr>
        </thead>
        <tbody id="recent-body">
          <tr><td colspan="7" class="empty">No chat requests recorded yet.</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</main>

<div class="toast" id="toast"></div>

<script>
const tokenInput = document.getElementById('admin-token');
tokenInput.value = sessionStorage.getItem('sapwood_admin_token') || '';
tokenInput.addEventListener('input', () => {
  sessionStorage.setItem('sapwood_admin_token', tokenInput.value.trim());
});

function authHeaders() {
  const h = { 'Content-Type': 'application/json' };
  const t = tokenInput.value.trim();
  if (t) h['Authorization'] = 'Bearer ' + t;
  return h;
}

function toast(msg, isErr) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.borderColor = isErr ? 'var(--err)' : 'var(--accent)';
  el.classList.add('show');
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => el.classList.remove('show'), 4000);
}

function fmtBytes(b) {
  if (b == null) return '-';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let v = Number(b), i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return v.toFixed(i === 0 ? 0 : 2) + ' ' + units[i];
}

function fmtUptime(s) {
  s = Math.floor(s || 0);
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  if (d > 0) return d + 'd ' + h + 'h';
  if (h > 0) return h + 'h ' + m + 'm';
  if (m > 0) return m + 'm ' + sec + 's';
  return sec + 's';
}

function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function refreshAll() {
  try {
    const res = await fetch('/admin/api/status', { headers: authHeaders() });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    renderStatus(data);
    document.getElementById('status-dot').style.background = 'var(--accent)';
  } catch (e) {
    document.getElementById('status-dot').style.background = 'var(--err)';
    document.getElementById('uptime-badge').textContent = 'error: ' + e.message;
  }
}

function renderStatus(data) {
  const p = data.proxy || {};
  document.getElementById('uptime-badge').textContent = 'up ' + fmtUptime(p.uptime_seconds);
  document.getElementById('k-reqs').textContent = p.requests_total ?? 0;
  document.getElementById('k-chats').textContent = (p.chat_requests_total ?? 0) + ' chat completions';
  document.getElementById('k-win').textContent = p.windowed_requests_total ?? 0;
  document.getElementById('k-dropped').textContent = (p.dropped_units_total ?? 0) + ' turns dropped';
  document.getElementById('k-rag').textContent = p.retrieved_turns_total ?? 0;
  document.getElementById('k-trunc').textContent = (p.truncated_messages_total ?? 0) + ' msgs truncated';
  document.getElementById('k-convs').textContent = p.tracked_conversations ?? 0;
  document.getElementById('k-errs').textContent = (p.upstream_errors_total ?? 0) + ' upstream errors';

  const eps = data.endpoints || [];
  let healthy = 0, totalUrls = 0, modelSet = new Set();
  for (const ep of eps) {
    for (const u of (ep.upstreams || [])) {
      totalUrls++;
      if (u.healthy) healthy++;
      for (const m of (u.models || [])) modelSet.add(m.id);
    }
  }
  document.getElementById('k-up').textContent = healthy + '/' + totalUrls;
  document.getElementById('k-models').textContent = modelSet.size + ' models discovered';
  document.getElementById('state-file-info').textContent = data.state_file ? ('Persisted: ' + data.state_file) : 'In-memory (set --state-file to persist)';

  const epBody = document.getElementById('endpoints-body');
  if (!eps.length) {
    epBody.innerHTML = '<tr><td colspan="6" class="empty">No endpoints configured.</td></tr>';
  } else {
    epBody.innerHTML = eps.map(ep => {
      const ups = ep.upstreams || [];
      const urlsHtml = ups.map(u => '<div class="mono">' + esc(u.url) + '</div>').join('');
      const healthHtml = ups.map(u => u.healthy
        ? '<div><span class="badge b-ok">healthy</span></div>'
        : '<div><span class="badge b-err">' + esc(u.error || 'unhealthy') + '</span></div>'
      ).join('');
      const latHtml = ups.map(u => '<div class="mono">' + (u.latency_ms != null ? u.latency_ms + ' ms' : '-') + '</div>').join('');
      const modelsHtml = ups.map(u => {
        if (!u.models || !u.models.length) return '<div class="muted">-</div>';
        return u.models.map(m => '<div class="mono">' + esc(m.id) + (m.max_model_len ? ' <span class="muted">(' + m.max_model_len.toLocaleString() + ' tok)</span>' : '') + '</div>').join('');
      }).join('');
      const delBtn = ep.is_default
        ? '<span class="badge b-muted">default</span>'
        : '<button class="danger" onclick="deleteEndpoint(' + JSON.stringify(ep.model) + ')">Remove</button>';
      return '<tr>'
        + '<td class="mono"><strong>' + esc(ep.model) + '</strong>' + (ups.length > 1 ? ' <span class="badge b-info">' + ups.length + ' replicas</span>' : '') + '</td>'
        + '<td>' + urlsHtml + '</td>'
        + '<td>' + healthHtml + '</td>'
        + '<td>' + latHtml + '</td>'
        + '<td>' + modelsHtml + '</td>'
        + '<td>' + delBtn + '</td>'
        + '</tr>';
    }).join('');
  }

  // KV Cache server card
  const kv = data.kv_server;
  const kvBadge = document.getElementById('kv-status-badge');
  const kvBody = document.getElementById('kv-body');
  const btnGc = document.getElementById('btn-gc');
  const btnEv = document.getElementById('btn-evict');
  if (!kv || !kv.configured) {
    kvBadge.className = 'badge b-muted';
    kvBadge.textContent = 'not configured';
    btnGc.disabled = true; btnEv.disabled = true;
  } else if (!kv.healthy) {
    kvBadge.className = 'badge b-err';
    kvBadge.textContent = 'unreachable';
    btnGc.disabled = true; btnEv.disabled = true;
    kvBody.innerHTML = '<span style="color:var(--err)">Error connecting to ' + esc(kv.address) + ': ' + esc(kv.error) + '</span>';
  } else {
    const s = kv.stats || {};
    kvBadge.className = 'badge b-ok';
    kvBadge.textContent = kv.address + ' (' + (s.backend || 'disk') + ')';
    btnGc.disabled = false; btnEv.disabled = false;
    const hits = (s.loads_hit || 0), misses = (s.loads_miss || 0);
    const hitRate = (hits + misses) > 0 ? ((hits / (hits + misses)) * 100).toFixed(1) + '%' : 'n/a';
    const pct = s.max_cache_bytes ? Math.min(100, (s.total_bytes / s.max_cache_bytes) * 100) : 0;
    kvBody.innerHTML =
      '<div class="grid" style="margin-bottom:8px;">'
      + '<div><div class="kpi-label">Blocks Cached</div><div class="kpi-val">' + (s.total_blocks ?? 0).toLocaleString() + '</div><div class="kpi-sub">' + (s.stores_total ?? 0).toLocaleString() + ' stores</div></div>'
      + '<div><div class="kpi-label">Cache Usage</div><div class="kpi-val">' + fmtBytes(s.total_bytes) + '</div><div class="kpi-sub">' + (s.max_cache_bytes ? ('of ' + fmtBytes(s.max_cache_bytes) + ' (' + pct.toFixed(1) + '%)') : 'unbounded') + '</div>'
      + (s.max_cache_bytes ? '<div class="bar-wrap"><div class="bar-fill" style="width:' + pct.toFixed(1) + '%"></div></div>' : '') + '</div>'
      + '<div><div class="kpi-label">Load Hit Rate</div><div class="kpi-val">' + hitRate + '</div><div class="kpi-sub">' + hits + ' hits / ' + misses + ' misses</div></div>'
      + '<div><div class="kpi-label">Sessions / Conns</div><div class="kpi-val">' + (s.session_count ?? 0) + ' / ' + (s.active_connections ?? 0) + '</div><div class="kpi-sub">' + (s.evictions_total ?? 0) + ' evictions · up ' + fmtUptime(s.uptime_seconds) + '</div></div>'
      + '</div>';
  }

  // Recent requests
  const recent = data.recent_requests || [];
  const rBody = document.getElementById('recent-body');
  if (!recent.length) {
    rBody.innerHTML = '<tr><td colspan="7" class="empty">No chat requests recorded yet.</td></tr>';
  } else {
    rBody.innerHTML = recent.map(r => {
      const stCls = r.status >= 200 && r.status < 300 ? 'b-ok' : (r.status >= 400 ? 'b-err' : 'b-warn');
      const winHtml = r.window_applied
        ? '<span class="badge b-info">windowed</span> '
          + '<span class="mono">drop=' + r.dropped_units + ' rag=' + r.retrieved_units + ' trunc=' + r.truncated_messages + '</span>'
        : '<span class="badge b-muted">pass-through</span>';
      return '<tr>'
        + '<td class="mono muted">' + esc(r.ts) + '</td>'
        + '<td class="mono">' + esc(r.model) + '</td>'
        + '<td class="mono muted">' + esc(r.upstream) + '</td>'
        + '<td><span class="badge ' + stCls + '">' + esc(r.status) + '</span></td>'
        + '<td class="mono">' + esc(r.latency_ms) + ' ms</td>'
        + '<td class="mono">' + (r.input_tokens || 0).toLocaleString() + ' / ' + (r.context_limit || 0).toLocaleString() + '</td>'
        + '<td>' + winHtml + '</td>'
        + '</tr>';
    }).join('');
  }
}

async function probeEndpoint() {
  const rawUrl = document.getElementById('ep-url').value.trim();
  if (!rawUrl) { toast('Enter an upstream URL first', true); return; }
  const firstUrl = rawUrl.split(/[|,]/)[0].trim();
  document.getElementById('probe-result').textContent = 'Probing ' + firstUrl + '/v1/models ...';
  try {
    const res = await fetch('/admin/api/endpoints/probe', {
      method: 'POST', headers: authHeaders(), body: JSON.stringify({ url: firstUrl })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error?.message || ('HTTP ' + res.status));
    if (data.healthy) {
      const ids = (data.models || []).map(m => m.id + (m.max_model_len ? ' (' + m.max_model_len + ')' : ''));
      document.getElementById('probe-result').textContent = 'OK (' + data.latency_ms + ' ms): ' + (ids.join(', ') || 'no models listed');
      if (!document.getElementById('ep-model').value.trim() && data.models && data.models.length) {
        document.getElementById('ep-model').value = data.models[0].id;
      }
      toast('Discovered ' + (data.models || []).length + ' model(s)');
    } else {
      document.getElementById('probe-result').textContent = 'Failed: ' + (data.error || 'unreachable');
      toast('Probe failed: ' + (data.error || 'unreachable'), true);
    }
  } catch (e) {
    document.getElementById('probe-result').textContent = 'Error: ' + e.message;
    toast(e.message, true);
  }
}

async function addEndpoint() {
  const model = document.getElementById('ep-model').value.trim();
  const rawUrl = document.getElementById('ep-url').value.trim();
  if (!model || !rawUrl) { toast('Model ID and Upstream URL are required', true); return; }
  const urls = rawUrl.split(/[|,]/).map(s => s.trim()).filter(Boolean);
  try {
    const res = await fetch('/admin/api/endpoints', {
      method: 'POST', headers: authHeaders(),
      body: JSON.stringify(urls.length > 1 ? { model, urls } : { model, url: urls[0] })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error?.message || ('HTTP ' + res.status));
    document.getElementById('ep-model').value = '';
    document.getElementById('ep-url').value = '';
    document.getElementById('probe-result').textContent = '';
    toast('Saved endpoint for ' + model);
    refreshAll();
  } catch (e) {
    toast(e.message, true);
  }
}

async function deleteEndpoint(model) {
  if (!confirm('Remove model route "' + model + '"?')) return;
  try {
    const res = await fetch('/admin/api/endpoints', {
      method: 'DELETE', headers: authHeaders(), body: JSON.stringify({ model })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error?.message || ('HTTP ' + res.status));
    toast('Removed route ' + model);
    refreshAll();
  } catch (e) {
    toast(e.message, true);
  }
}

async function runKvAction(action) {
  try {
    const res = await fetch('/admin/api/kv/' + action, {
      method: 'POST', headers: authHeaders(), body: '{}'
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error?.message || ('HTTP ' + res.status));
    toast(action.toUpperCase() + ': deleted=' + (data.deleted_blocks ?? 0) + ' freed=' + fmtBytes(data.freed_bytes ?? 0));
    refreshAll();
  } catch (e) {
    toast(e.message, true);
  }
}

refreshAll();
setInterval(() => {
  if (document.getElementById('auto-refresh').checked) refreshAll();
}, 5000);
</script>
</body>
</html>
"""
