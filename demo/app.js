// Demo page logic. Saved mode needs no server: data/data.js carries the saved step 8 answers and the signals.
const D = window.DEMO;
const CL = D.classes, LEADS = D.leads;
const SET = Object.fromEntries(D.sets.map(s => [s.key, s]));
const REC = D.records.filter(r => !r.missing);
const fmt = (x, n = 3) => x.toFixed(n).replace('.', ',');
// Rule fixed on review: where live and saved fall on different sides of the threshold, the saved decision is shown.
const flipped = (r, s, i, src) => src === 'live' && !!(window.CHECK && (window.CHECK.flips || [])
  .find(f => f.ecg_id === r.ecg_id && f.set === s && f.class_index === i));
const decide = (r, s, i, p, src) => (flipped(r, s, i, src) ? r.saved[s][i] : p[i]) >= D.thresholds[s][i];
const $ = id => document.getElementById(id);
let mode = 'checking', reason = '', live = {};          // live[ecg_id + '|' + set] = probabilities from the server
let rec = REC[0], red = 'I_II_V2', tab = 'main';

// ---------- controls ----------
function buildControls() {
  const sel = $('rec');
  for (const c of 'abcd') {
    const g = document.createElement('optgroup');
    g.label = `Kasus ${c}: ${D.cases[c]}`;
    for (const r of D.records.filter(r => r.case === c)) {
      const o = document.createElement('option');
      o.value = r.missing ? '' : r.ecg_id; o.disabled = !!r.missing;
      o.textContent = r.missing ? `${r.class}: tidak ada rekaman yang memenuhi aturan` : `ecg_id ${r.ecg_id} · label ${r.class}`;
      g.appendChild(o);
    }
    sel.appendChild(g);
  }
  sel.onchange = () => { rec = REC.find(r => r.ecg_id == sel.value); render(); };
  const rs = $('red');
  for (const s of D.sets.filter(s => s.key !== '12leads')) {
    const o = document.createElement('option'); o.value = s.key; o.textContent = s.name; rs.appendChild(o);
  }
  rs.value = red; rs.onchange = () => { red = rs.value; render(); };
  document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => {
    tab = b.dataset.tab;
    document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('on', x === b));
    document.querySelectorAll('.tab').forEach(x => x.classList.toggle('on', x.id === 'tab-' + tab));
    $('redwrap').style.visibility = tab === 'main' ? 'visible' : 'hidden';
    render();
  });
}

// ---------- mode ----------
function setBadge() {
  const b = $('badge');
  if (mode === 'live') { b.className = 'badge live'; b.innerHTML = 'Mode: langsung<small>model dijalankan sekarang di laptop ini; pemeriksaan 340 pasangan lulus</small>'; }
  else if (mode === 'checking') { b.className = 'badge checking'; b.innerHTML = 'Memeriksa model…<small>sementara ini ditampilkan hasil tersimpan</small>'; }
  else { b.className = 'badge saved' + (reason ? ' warn' : ''); b.innerHTML = `Mode: hasil tersimpan (prediksi step 8)<small>${reason || ''}</small>`; }
  $('checking').classList.toggle('on', mode === 'checking' && tab === 'main');
}
async function poll() {
  if (location.protocol === 'file:') { mode = 'saved'; reason = 'halaman dibuka langsung, tanpa server'; setBadge(); render(); return; }
  try {
    const s = await (await fetch('/api/status', { cache: 'no-store' })).json();
    if (s.check) window.CHECK = s.check;
    if (s.state === 'checking') { mode = 'checking'; setBadge(); setTimeout(poll, 700); return; }
    mode = s.state; reason = s.state === 'saved' ? s.reason : '';
  } catch (e) { mode = 'saved'; reason = 'server tidak menjawab'; }
  setBadge(); render();
}
async function getLive(r, s) {
  const k = r.ecg_id + '|' + s;
  if (live[k]) return live[k];
  const res = await fetch(`/api/predict?ecg_id=${r.ecg_id}&set=${s}`, { cache: 'no-store' });
  if (!res.ok) throw new Error('HTTP ' + res.status);
  return (live[k] = (await res.json()).probs);
}
async function probs(r, s) {           // returns {p, src, diff}
  const saved = r.saved[s];
  if (mode !== 'live') return { p: saved, src: 'saved' };
  try {
    const p = await getLive(r, s);
    return { p, src: 'live', diff: Math.max(...p.map((v, i) => Math.abs(v - saved[i]))) };
  } catch (e) {                         // live failed mid-demo: fall back, and say so
    mode = 'saved'; reason = 'permintaan langsung gagal; beralih ke hasil tersimpan'; setBadge();
    return { p: saved, src: 'saved' };
  }
}

// ---------- drawing ----------
function drawSignal() {
  const used = new Set(SET[red].leads);
  const order = [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11];      // two columns: limb leads left, chest leads right
  $('sig').innerHTML = order.map(k => {
    const y = rec.signal[k], W = 1000, H = 38;
    const lo = Math.min(...y), hi = Math.max(...y), span = Math.max(hi - lo, 0.5), mid = (hi + lo) / 2;
    const pts = y.map((v, i) => `${i},${(H / 2 - (v - mid) / span * (H - 4)).toFixed(1)}`).join(' ');
    const on = used.has(LEADS[k]);
    return `<div class="lead ${on ? 'used' : ''}"><span>${LEADS[k]}</span><svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
      <polyline points="${pts}" fill="none" stroke="${on ? '#007BC0' : '#A5ADB8'}" stroke-width="${on ? 1.6 : 1.1}" vector-effect="non-scaling-stroke"/></svg></div>`;
  }).join('');
}
function truthText(r) {
  const t = CL.filter((c, i) => r.truth[i]);
  return `Label sebenarnya (PTB-XL): <b>${t.join(', ') || '-'}</b> · ecg_id ${r.ecg_id}`;
}
async function card(el, s) {
  const { p, src, diff } = await probs(rec, s), th = D.thresholds[s];
  let wrong = 0, nflip = 0;
  const rows = CL.map((c, i) => {
    const pos = decide(rec, s, i, p, src), ok = pos === !!rec.truth[i]; if (!ok) wrong++; if (flipped(rec, s, i, src)) nflip++;
    return `<div class="row"><div class="cls">${c}</div>
      <div class="bar"><i class="${pos ? 'pos' : ''}" style="width:${(p[i] * 100).toFixed(1)}%"></i><u style="left:${(th[i] * 100).toFixed(1)}%" title="threshold ${fmt(th[i])}"></u></div>
      <div class="num">${fmt(p[i])}</div><div class="dec ${pos ? 'p' : 'n'}">${pos ? 'Positif' : 'Negatif'}</div>
      <div class="mark ${ok ? 'ok' : 'bad'}">${ok ? '✓' : '✗'}</div></div>`;
  }).join('');
  el.innerHTML = `<h2>${SET[s].name}</h2>
    <div class="sub">${SET[s].leads.length} lead · <i>macro-AUC</i> di buku ${fmt(D.book_macro_auc[s], 4)} (rata-rata lima <i>seed</i>, seluruh <i>fold</i> 10) · garis tegak = <i>threshold</i> dari <i>fold</i> 9</div>
    ${rows}
    <div class="sum ${wrong ? 'bad' : ''}">${wrong ? `${wrong} dari 5 keputusan keliru` : 'Kelima keputusan tepat'}</div>
    <div class="diff">${src === 'live' ? `Dijalankan langsung · selisih terbesar terhadap hasil tersimpan: ${fmt(diff, 5)}` : 'Hasil tersimpan (prediksi step 8)'}${nflip ? ` · ${nflip} keputusan memakai hasil tersimpan karena nilai langsung jatuh di sisi lain <i>threshold</i>` : ''}</div>`;
}
async function grid() {
  const head = `<tr><th>Set lead</th>${CL.map(c => `<th>${c}</th>`).join('')}<th>Semua tepat?</th><th><i>Macro-AUC</i> buku</th></tr>`;
  const rows = [];
  for (const s of D.sets) {
    const { p, src } = await probs(rec, s.key);
    let allok = true;
    const cells = CL.map((c, i) => {
      const pos = decide(rec, s.key, i, p, src), ok = pos === !!rec.truth[i]; allok = allok && ok;
      return `<td class="${pos ? 'p' : ''}">${fmt(p[i])}<span class="m ${ok ? 'ok' : 'bad'}">${ok ? '✓' : '✗'}</span></td>`;
    }).join('');
    rows.push(`<tr class="${s.key === '12leads' || s.key === 'I_II_V2' ? 'hl' : ''}"><td><b>${s.name}</b></td>${cells}<td>${allok ? 'ya' : 'tidak'}</td><td>${fmt(D.book_macro_auc[s.key], 4)}</td></tr>`);
  }
  $('grid').innerHTML = head + rows.join('');
}
function about() {
  const C = window.CHECK;
  const chk = C ? `<table>
      <tr><td>Waktu pemeriksaan</td><td>${C.date}</td></tr>
      <tr><td>Python / TensorFlow</td><td>${C.python_version || ''} / ${C.tensorflow || 'tidak ada'}</td></tr>
      <tr><td>Pasangan diperiksa</td><td>${C.pairs} (20 rekaman × 17 set)</td></tr>
      <tr><td>Selisih terbesar</td><td>${C.worst ? `${fmt(C.worst.max_abs_diff, 5)} (ecg_id ${C.worst.ecg_id}, set ${SET[C.worst.set] ? SET[C.worst.set].name : C.worst.set})` : '-'}; batas ${fmt(C.limit, 3)}</td></tr>
      <tr><td>Keputusan berbeda sisi <i>threshold</i></td><td>${C.decisions != null ? `${(C.flips || []).length} dari ${C.decisions.toLocaleString('de-DE')}` : '-'}${(C.flips || []).length ? ' (keputusan tersimpan yang ditampilkan untuk pasangan tersebut)' : ''}</td></tr>
      <tr><td>Hasil</td><td><b>${C.passed ? 'LULUS: mode langsung boleh dipakai' : 'TIDAK LULUS: hanya hasil tersimpan'}</b>${C.reason ? ' · ' + C.reason : ''}</td></tr></table>`
    : '<p>Belum ada hasil pemeriksaan di laptop ini.</p>';
  $('tab-about').innerHTML = `
    <h3>Apa yang ditunjukkan</h3>
    <p>Untuk satu rekaman, model 12 <i>lead</i> dan model satu set lain, yaitu set <i>reduced-lead</i> atau <i>single-lead</i> (bawaan I+II+V2), memberi probabilitas untuk lima kelas diagnosis PTB-XL.
    Probabilitas diubah menjadi keputusan positif/negatif dengan <i>threshold</i> per kelas yang dipilih pada <i>fold</i> 9, lalu dibandingkan dengan label sebenarnya.
    Setiap model membaca tujuh <i>window</i> 2,5 detik (pergeseran 1,25 detik) dan mengambil nilai tertinggi per kelas, sama seperti di buku.</p>
    <h3>Rekaman yang dipakai</h3>
    <p>20 rekaman dari 2.158 rekaman <i>fold</i> 10, hanya rekaman dengan satu kelas. Aturannya ditetapkan sebelum sinyal dibaca:
    untuk setiap kelas, berurutan menurut ecg_id, diambil rekaman pertama dari setiap kasus (a: 12 <i>lead</i> dan I+II+V2 sama-sama tepat; b: hanya 12 <i>lead</i> tepat;
    c: keduanya keliru; d: hanya I+II+V2 tepat), dengan model <i>seed</i> 1. "Tepat" berarti kelima keputusan sama dengan label.
    Rekaman ini adalah contoh, bukan sampel yang mengulang angka buku. Angka buku adalah rata-rata lima <i>seed</i> pada seluruh <i>fold</i> 10.</p>
    <h3>Pemeriksaan model di laptop ini</h3>
    <p>Mode langsung hanya dipakai jika TensorFlow versi 2.21.0 dan setiap pasangan rekaman-set berbeda kurang dari 0,001 dari prediksi tersimpan.</p>${chk}
    <h3>Data dan batasan</h3>
    <p>PTB-XL 1.0.3 (P. Wagner dkk., 2020), PhysioNet, CC BY 4.0. Rekaman ditampilkan dengan ecg_id saja.
    Penelitian, bukan alat diagnosis: satu dataset, <i>lead</i> diambil dari rekaman 12 <i>lead</i> standar, bukan dari perangkat portabel.</p>`;
}
async function render() {
  setBadge();
  const r = rec;
  $('casebox').innerHTML = `<b>Kasus ${r.case}</b>: ${D.cases[r.case]} (menurut <i>seed</i> 1)`;
  if (tab === 'main') {
    drawSignal(); $('truth').innerHTML = truthText(r);
    await Promise.all([card($('card12'), '12leads'), card($('cardR'), red)]);
  } else if (tab === 'all') { $('truth2').innerHTML = truthText(r); await grid(); }
  else about();
}
// Optional address parameters, e.g. index.html?rec=430&red=I_II&tab=all (used for the run sheet and screenshots).
const Q = new URLSearchParams(location.search);
buildControls();
if (Q.get('rec') && REC.find(r => r.ecg_id == Q.get('rec'))) { rec = REC.find(r => r.ecg_id == Q.get('rec')); $('rec').value = rec.ecg_id; }
if (Q.get('red') && SET[Q.get('red')] && Q.get('red') !== '12leads') { red = Q.get('red'); $('red').value = red; }
if (Q.get('tab')) { const b = document.querySelector(`.tabs button[data-tab="${Q.get('tab')}"]`); if (b) b.click(); }
render(); poll();
