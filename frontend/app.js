const $ = s => document.querySelector(s), pc = v => (v * 100).toFixed(1) + '%';
const get = p => fetch('/api' + p).then(r => r.json());
Chart.defaults.color = '#8e94b8'; Chart.defaults.borderColor = '#272c4d';
const TABS = { ov: 'Overview', sg: 'Segments', ml: 'Model lab', pr: 'Predict' }; let charts = [], cur = 'ov';
const mk = (id, cfg) => charts.push(new Chart($(id), cfg));
const drivers = d => { const m = Math.max(...d.map(x => Math.abs(x.shap))); return d.map(x => `<div class="d"><span>${x.feature}</span><div><i style="${x.shap >= 0 ? 'left' : 'right'}:50%;width:${Math.abs(x.shap) / m * 50}%;background:${x.shap >= 0 ? 'var(--r)' : 'var(--g)'}"></i></div><b>${x.shap > 0 ? '+' : ''}${x.shap}</b></div>`).join(''); };
const kpi = (l, v, c) => `<div class="c"><small>${l}</small><b class="big" style="color:${c || 'inherit'}">${v}</b></div>`;

const V = {
  async ov() {
    const o = await get('/overview'), k = o.kpis;
    $('#view').innerHTML = `<div class="g k">${kpi('Customers', k.customers.toLocaleString())}${kpi('Churn rate', pc(k.churn_rate), 'var(--y)')}${kpi('High-risk', k.high_risk, 'var(--r)')}${kpi('Monthly revenue at risk', '$' + k.revenue_at_risk.toLocaleString())}</div>
    <div class="g"><div class="c"><h2>Churn trend by month</h2><canvas id="c1"></canvas></div><div class="c"><h2>Churn by contract</h2><canvas id="c2"></canvas></div></div>
    <div class="c"><div class="row"><h2 style="flex:1">Highest-risk customers</h2><input id="q" placeholder="Search ID"><select id="sg"><option value="">All segments</option></select></div><table><thead><tr><th>ID</th><th>Segment</th><th>Tenure</th><th>Monthly</th><th>Contract</th><th>Risk</th></tr></thead><tbody id="tb"></tbody></table></div><div class="c" id="ex" style="margin-top:14px" hidden></div>`;
    mk('#c1', { type: 'line', data: { labels: o.trend.map(t => t.month), datasets: [{ label: 'Observed', data: o.trend.map(t => t.observed), borderColor: '#fb6f7e' }, { label: 'Predicted', data: o.trend.map(t => t.predicted), borderColor: '#2dd4bf', borderDash: [5, 4] }] } });
    mk('#c2', { type: 'bar', data: { labels: o.contract.map(t => t.contract), datasets: [{ label: 'Churn rate', data: o.contract.map(t => t.churned), backgroundColor: '#8b7cf6' }] } });
    (await get('/segments')).forEach(s => $('#sg').add(new Option(s.segment, s.segment)));
    const load = async () => { const L = await get(`/customers?q=${$('#q').value}&segment=${$('#sg').value}`); $('#tb').innerHTML = L.map(c => `<tr class="r" data-id="${c.customer_id}"><td>${c.customer_id}</td><td><span class="tag">${c.segment}</span></td><td>${c.tenure} mo</td><td>$${c.monthly_charges}</td><td>${c.contract}</td><td>${pc(c.p)}</td></tr>`).join('') || '<tr><td colspan=6>No customers match.</td></tr>'; };
    $('#q').oninput = $('#sg').onchange = load; await load();
    $('#tb').onclick = async e => { const r = e.target.closest('tr.r'); if (!r) return; const x = await get(`/customers/${r.dataset.id}/explain`); const ex = $('#ex'); ex.hidden = false; ex.innerHTML = `<h2>Why ${x.customer_id}? ${pc(x.churn_probability)} · ${x.segment}</h2><small>SHAP: red raises churn risk, green lowers it</small>${drivers(x.top_drivers)}`; ex.scrollIntoView({ behavior: 'smooth' }); };
  },
  async sg() {
    const s = await get('/segments');
    $('#view').innerHTML = `<div class="g">${s.map(x => `<div class="c"><h2>${x.segment}</h2><small>${x.customers} customers</small><p>Observed churn <b>${pc(x.churn)}</b> · Avg monthly <b>$${x.monthly}</b> · Avg risk <b>${pc(x.risk)}</b></p><small>Recommended action</small><div>${x.action}</div></div>`).join('')}</div>`;
  },
  async ml() {
    const m = await get('/model'), rows = Object.entries(m.cv);
    $('#view').innerHTML = `<div class="g"><div class="c"><h2>Model comparison (5-fold stratified CV)</h2><table><thead><tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>Prec.</th><th>Recall</th><th>F1</th></tr></thead><tbody>${rows.map(([n, r]) => `<tr><td>${n}${n === m.best_model ? ' ✓' : ''}</td><td>${r.roc_auc}</td><td>${r.average_precision}</td><td>${r.precision}</td><td>${r.recall}</td><td>${r.f1}</td></tr>`).join('')}</tbody></table><p><small>Holdout (${m.best_model}): AUC ${m.holdout.roc_auc} · precision ${m.holdout.precision} · recall ${m.holdout.recall} · F1 ${m.holdout.f1}</small></p></div>
    <div class="c"><h2>Top churn drivers (mean |SHAP|)</h2><canvas id="c3"></canvas></div></div>`;
    mk('#c3', { type: 'bar', data: { labels: m.importance.map(i => i[0]), datasets: [{ data: m.importance.map(i => i[1]), backgroundColor: '#2dd4bf' }] }, options: { indexAxis: 'y', plugins: { legend: { display: false } } } });
  },
  pr() {
    const F = [['tenure', 'Tenure (months)', 12], ['monthly_charges', 'Monthly charges ($)', 85], ['tickets_90d', 'Support tickets (90d)', 3], ['usage_score', 'Usage score', 45], ['late_payments', 'Late payments', 2]];
    const sel = (id, o) => `<select id="${id}">${o.map(v => `<option>${v}</option>`).join('')}</select>`;
    $('#view').innerHTML = `<div class="g"><div class="c"><h2>POST /api/predict</h2><div class="f">${F.map(f => `<label>${f[1]}<input type="number" id="${f[0]}" value="${f[2]}"></label>`).join('')}<label>Contract${sel('contract', ['month-to-month', 'one-year', 'two-year'])}</label><label>Internet${sel('internet_service', ['fiber', 'dsl', 'none'])}</label><label>Autopay${sel('autopay', [0, 1])}</label></div><p><button class="btn" id="go">Predict churn</button></p></div><div class="c"><h2>Response</h2><div id="dr"></div><pre id="out">Submit a customer to see the API response.</pre></div></div>`;
    $('#go').onclick = async () => {
      const b = {}; F.forEach(f => b[f[0]] = +$('#' + f[0]).value); ['contract', 'internet_service'].forEach(k => b[k] = $('#' + k).value); b.autopay = +$('#autopay').value;
      const r = await fetch('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) }), j = await r.json();
      $('#out').textContent = r.status + '\n' + JSON.stringify(j, null, 2); $('#dr').innerHTML = j.top_drivers ? `<b class="big">${pc(j.churn_probability)}</b>${drivers(j.top_drivers)}` : '';
    };
  }
};
function go(t) { cur = t; charts.forEach(c => c.destroy()); charts = []; $('#nav').innerHTML = Object.entries(TABS).map(([k, l]) => `<button class="${k === t ? 'on' : ''}" onclick="go('${k}')">${l}</button>`).join(''); V[t](); }
get('/health').then(h => $('#health').textContent = `API online · ${h.customers} customers`).catch(() => $('#health').textContent = 'API offline'); go('ov');
$('#file').onchange = async e => {
  const f = e.target.files[0]; if (!f) return; const m = $('#msg'); m.hidden = false; m.textContent = `Uploading ${f.name} and retraining models… this can take a minute.`;
  const fd = new FormData(); fd.append('file', f);
  try {
    let r = await fetch('/api/upload', { method: 'POST', body: fd }), j = await r.json();
    if (r.status === 401) { const pw = prompt('Upload password:'); if (pw) { r = await fetch('/api/upload', { method: 'POST', body: fd, headers: { 'X-Upload-Password': pw } }); j = await r.json(); } }
    m.textContent = r.ok ? `✓ ${j.message} ${j.rows} rows · best model: ${j.best_model} (holdout AUC ${j.roc_auc})` : '✗ ' + (j.detail || 'Upload failed');
    if (r.ok) { go(cur); get('/health').then(h => $('#health').textContent = `API online · ${h.customers} customers`); }
  } catch { m.textContent = '✗ Could not reach the API.'; }
  e.target.value = '';
};
