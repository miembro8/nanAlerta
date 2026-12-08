// Ñan Alerta · versión web estática. Lee los JSON que deja web/exportar_pronostico.py (nuestro modelo de 3 km).
'use strict';

const NOMBRE = ['Normal', 'Atención', 'Alerta', 'Peligro'];
const HEX = ['#2EA043', '#E6BE00', '#F07814', '#D21E1E'];
const TXT = ['#5CD67A', '#F2D04B', '#FF9D4D', '#FF6B6B'];
const DIAS = ['dom', 'lun', 'mar', 'mié', 'jue', 'vie', 'sáb'];
const PAGINAS = [['ruta', 'Mi ruta'], ['mapa', 'Mapa vivo'], ['quebradas', 'Quebradas'], ['turismo', 'Turismo'],
                 ['municipio', 'Municipio'], ['whatsapp', 'WhatsApp'], ['reportar', 'Reportar']];
const I = {
  ok: '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
  info: '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
  tri: '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
  oct: '<polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>',
  reloj: '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
  nieve: '<line x1="2" y1="12" x2="22" y2="12"/><line x1="12" y1="2" x2="12" y2="22"/><path d="m20 16-4-4 4-4"/><path d="m4 8 4 4-4 4"/><path d="m16 4-4 4-4-4"/><path d="m8 20 4-4 4 4"/>',
  niebla: '<path d="M4 14.9A7 7 0 1 1 15.7 8h1.8a4.5 4.5 0 0 1 2.5 8.2"/><path d="M16 17H7"/><path d="M17 21H9"/>',
  gota: '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/>',
  enviar: '<line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/>',
  rayo: '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
  flecha: '<line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/>',
  bajar: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
};
const ICONO = [I.ok, I.info, I.tri, I.oct];
const svg = (c, t = 14, col = 'currentColor', w = 2) =>
  `<svg width="${t}" height="${t}" viewBox="0 0 24 24" fill="none" stroke="${col}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${c}</svg>`;
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const miles = x => Math.round(x).toLocaleString('en-US').replace(/,/g, ' ');
const mm = x => x >= 1 ? `${Math.round(x)} mm` : `${x.toFixed(1)} mm`;
const fecha = s => { const [d, h] = s.split('T'); const [y, m, dd] = d.split('-').map(Number); return new Date(y, m - 1, dd, Number(h.slice(0, 2))); };
const dd = n => String(n).padStart(2, '0');
function cuando(h, ref) {
  const a = new Date(h.getFullYear(), h.getMonth(), h.getDate()), b = new Date(ref.getFullYear(), ref.getMonth(), ref.getDate());
  const d = Math.round((a - b) / 864e5);
  const dia = d === 0 ? 'hoy' : d === 1 ? 'mañana' : `${DIAS[h.getDay()]} ${dd(h.getDate())}/${dd(h.getMonth() + 1)}`;
  return `${dia} ${dd(h.getHours())}:00`;
}
const badge = (n, pulso = true) => `<span class="badge n${n}${pulso && n === 3 ? ' pulso' : ''}">${svg(ICONO[n], 13, TXT[n], 2.4)} ${NOMBRE[n]}</span>`;
const franja = (niv, grueso) => `<div class="franja${grueso ? ' grueso' : ''}">${niv.map(n => `<span style="background:${HEX[n]}"></span>`).join('')}</div>`;
const marcas = n => `<div class="marcas">${(n > 60 ? [0, 12, 24, 36, 48, 60, 72] : [0, 12, 24, 36, 48]).map(h => `<span>${h ? '+' + h + ' h' : 'ahora'}</span>`).join('')}</div>`;
const kpi = (l, v, s, ic) => `<div class="card kpi"><div class="l">${svg(ic, 14, '#8FA1B8')} ${l}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;
const max = a => a.reduce((x, y) => Math.max(x, y), 0);
const sinVia = v => v.replace('PE-3N ', '');
const mayus = s => s ? s[0].toUpperCase() + s.slice(1) : s;

const E = { pagina: 'ruta', hora: 0, modo: 'Nivel', desde: 'Huaraz', hasta: 'Caraz', quebrada: null, perfil: 'transportista', distrito: 'Huaraz', distritoWa: '' };
let G, D, REF, HORAS, Q, V, QN, mapa, popup, marcadores = [], campos = {};

// ── carga ───────────────────────────────────────────────────────────────────────────────────────────────────────
async function json(u) { const r = await fetch(u, { cache: 'no-cache' }); if (!r.ok) throw new Error(u); return r.json(); }
async function iniciar() {
  const [geo, indice] = await Promise.all([json('datos/geografia.json'), json('datos/indice.json')]);
  G = geo;
  const sel = document.getElementById('boletin');
  sel.innerHTML = indice.map(x => `<option value="${x.archivo}">${x.etiqueta === 'Hoy' ? 'En vivo' : esc(x.etiqueta)} · boletín ${esc(x.ahora_txt)}</option>`).join('');
  sel.onchange = () => cargarBoletin(sel.value);
  try { E.bt = await json('datos/backtest.json'); } catch { E.bt = []; }
  document.getElementById('tabs').innerHTML = PAGINAS.map(([k, t]) => `<button data-p="${k}">${t}</button>`).join('');
  document.getElementById('tabs').onclick = e => { const b = e.target.closest('button'); if (b) ir(b.dataset.p); };
  const h = location.hash.slice(1); if (PAGINAS.some(p => p[0] === h)) E.pagina = h;
  await cargarBoletin(indice[0].archivo);
}
async function cargarBoletin(archivo) {
  D = await json('datos/' + archivo);
  REF = fecha(D.ref); HORAS = D.horas.map(fecha);
  Q = D.quebradas.slice().sort((a, b) => b.nivel - a.nivel || b.ll24 - a.ll24);
  QN = Object.fromEntries(D.quebradas.map(q => [q.nombre, q]));
  V = Object.fromEntries(D.vias.map(v => [v.nombre, v]));
  const dec = b => Uint8Array.from(atob(b), c => c.charCodeAt(0));
  campos = { Lluvia: dec(D.campos.liq24), Nieve: dec(D.campos.nieve24) };
  E.hora = 0; if (!QN[E.quebrada]) E.quebrada = Q[0].nombre;
  document.getElementById('chip-hora').innerHTML = `${svg(I.reloj, 13, '#8FA1B8')} hasta ${esc(D.fin_txt)}`;
  pintar();
}
function ir(p) { E.pagina = p; history.replaceState(null, '', '#' + p); pintar(); window.scrollTo({ top: 0 }); }

// ── lógica (igual que app/app.py) ───────────────────────────────────────────────────────────────────────────────
function tramosRuta(a, b) {
  let pre = [], post = [];
  if (G.pasos_pueblo[a]) { pre = [G.pasos_pueblo[a][1]]; a = G.pasos_pueblo[a][0]; }
  if (G.pasos_pueblo[b]) { post = [G.pasos_pueblo[b][1]]; b = G.pasos_pueblo[b][0]; }
  const i = G.tramos.indexOf(a), j = G.tramos.indexOf(b); let eje = [];
  for (let k = Math.min(i, j); k < Math.max(i, j); k++) eje.push(`PE-3N ${G.tramos[k]} – ${G.tramos[k + 1]}`);
  if (i > j) eje.reverse();
  return [...new Set([...pre, ...eje, ...post])];
}
function ventana(ruta) {
  const niv = HORAS.map((_, k) => max(ruta.map(v => V[v].niveles[k])));
  const causa = k => { let v = ruta[0]; ruta.forEach(r => { if (V[r].niveles[k] > V[v].niveles[k]) v = r; }); const m = V[v].motivo; return sinVia(v) + (m && !m.startsWith('sin') ? ` por ${m}` : ''); };
  const top = max(niv);
  if (top === 0) return [0, 'Ruta despejada las próximas 72 h', 'Ninguna quebrada que cruza tu ruta supera su lluvia habitual de temporada.', niv];
  if (top === 1) { const k = niv.findIndex(n => n >= 1); return [1, 'Puedes viajar, con atención', `Lluvia sobre lo normal en ${causa(k)} desde ${cuando(HORAS[k], REF)}. Sin señales de huaico fuerte.`, niv]; }
  if (niv[0] >= 2) {
    const fin = niv.findIndex((n, k) => n < 2 && niv.slice(k, k + 6).every(x => x < 2));
    return [niv[0], `Ahora en ${NOMBRE[niv[0]]}: evita viajar`, `${causa(0)}. ${fin >= 0 ? 'Mejora desde ' + cuando(HORAS[fin], REF) + '.' : 'Se mantiene así las próximas 72 h.'}`, niv];
  }
  const k = niv.findIndex(n => n >= 2);
  let t = `Desde ${cuando(HORAS[k], REF)} sube a ${NOMBRE[niv[k]]} en ${causa(k)}.`;
  if (top === 3 && niv[k] < 3) t += ` Llega a Peligro ${cuando(HORAS[niv.findIndex(n => n >= 3)], REF)}.`;
  return [niv[k], `Puedes viajar hasta ${cuando(HORAS[Math.max(k - 1, 0)], REF)}`, t, niv];
}
function mejorHora(p) {
  const ok = HORAS.map((_, k) => !p.neblina[k] && p.nieve_h[k] < 0.1 && p.nivel[k] < 2);
  for (let k = 0; k < HORAS.length - 3; k++) {
    const h = HORAS[k];
    if (h.getHours() >= 6 && h.getHours() <= 13 && ok.slice(k, k + 4).every(Boolean)) return `${cuando(h, REF)} – ${dd((h.getHours() + 4) % 24)}:00`;
  }
  return 'Sin una ventana clara en 72 h';
}
function confianza(q) {
  let nivel = 'media', m = ['la lluvia viene del GFS de 27 km (nuestro modelo mejora la temperatura, no la lluvia)', 'no detecta bien tormentas convectivas ni granizo'];
  if (q.pct_liq !== null && q.pct_liq >= 20 && q.pct_liq <= 80) { nivel = 'baja'; m.unshift('la línea de nieve cruza esta cuenca, así que el error de ± 0.8 °C cambia cuánto cae como lluvia'); }
  if (q.ll24 < 3) { nivel = 'alta'; m = ['casi no se espera lluvia, y en días secos el pronóstico es confiable']; }
  return [nivel, mayus(m.join('; ')) + '.'];
}
const limiteMed = () => { const v = D.limite_h.filter(x => x !== null).sort((a, b) => a - b); return v.length ? [v[Math.floor(v.length / 2)], v[Math.floor(v.length * .1)], v[Math.floor(v.length * .9)]] : null; };

// ── mapa (MapLibre) ─────────────────────────────────────────────────────────────────────────────────────────────
function celda(i, j) {
  const la = G.lat[i], lo = G.lon[j], a = G.dlat / 2, b = G.dlon / 2;
  return [[[lo - b, la - a], [lo + b, la - a], [lo + b, la + a], [lo - b, la + a], [lo - b, la - a]]];
}
function datosCeldas() {
  const f = [], vivo = E.pagina === 'mapa', t = E.hora, W = G.W, HW = G.H * G.W, modo = vivo ? E.modo : 'Nivel';
  if (modo === 'Nivel') {
    for (const q of D.quebradas) {
      const n = vivo ? q.niveles[t] : q.nivel;
      for (const p of q.pixeles) f.push({ type: 'Feature', geometry: { type: 'Polygon', coordinates: celda(Math.floor(p / W), p % W) },
        properties: { c: HEX[n], a: n ? 0.6 : 0.22, q: q.nombre, tip: `<b>${esc(q.nombre)}</b> · ${NOMBRE[n]}<br>${q.ll24.toFixed(0)} mm de lluvia en 24 h (pico ${esc(q.pico)})<br>${q.pct_liq ?? '—'} % cae como lluvia · ${q.area} km²` } });
    }
  } else if (modo === 'Línea de nieve') {
    const lim = D.limite_h[t];
    if (lim !== null) G.dem.forEach((z, p) => { if (z >= lim) f.push({ type: 'Feature', geometry: { type: 'Polygon', coordinates: celda(Math.floor(p / W), p % W) },
      properties: { c: '#E1E8FF', a: 0.45, tip: `Sobre la línea de nieve (~${miles(lim)} m): aquí cae nieve · ${z} m` } }); });
  } else {
    const c = campos[modo], base = modo === 'Lluvia' ? '#4096FF' : '#BE96FF';
    let tope = 0; for (let k = 0; k < c.length; k++) if (c[k] > tope) tope = c[k];
    tope = Math.max(tope * D.campos.paso * 0.8, 5);
    for (let p = 0; p < HW; p++) {
      const v = c[t * HW + p] * D.campos.paso, a = Math.min(v / tope, 1) * 0.82;
      if (a > 0.04) f.push({ type: 'Feature', geometry: { type: 'Polygon', coordinates: celda(Math.floor(p / W), p % W) },
        properties: { c: base, a, tip: `${v.toFixed(1)} mm en 24 h${modo === 'Nieve' ? ' de nieve (≈ cm)' : ' de lluvia líquida'} · ${G.dem[p]} m` } });
    }
  }
  return { type: 'FeatureCollection', features: f };
}
function datosVias(ruta) {
  const t = E.pagina === 'mapa' ? E.hora : null;
  return { type: 'FeatureCollection', features: D.vias.map(v => {
    const n = t === null ? v.nivel : v.niveles[t], en = !ruta || ruta.includes(v.nombre);
    return { type: 'Feature', geometry: { type: 'LineString', coordinates: v.path },
      properties: { c: HEX[n], o: en ? 1 : 0.35, w: ruta && en ? 6 : en ? 4.5 : 3, h: en ? 0.45 : 0, tip: `<b>${esc(v.nombre)}</b> · ${NOMBRE[n]}<br>${esc(v.motivo)}` } };
  }) };
}
function crearMapa() {
  mapa = new maplibregl.Map({ container: 'mapa', style: 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',
    bounds: [[-78.05, -10.2], [-77.2, -8.75]], attributionControl: { compact: true }, dragRotate: false });
  mapa.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');
  popup = new maplibregl.Popup({ closeButton: false, closeOnClick: false, maxWidth: '280px' });
  mapa.on('load', () => {
    const [w, s, e, n] = G.caja;
    mapa.addSource('relieve', { type: 'image', url: 'datos/relieve.png', coordinates: [[w, n], [e, n], [e, s], [w, s]] });
    mapa.addLayer({ id: 'relieve', type: 'raster', source: 'relieve', paint: { 'raster-opacity': 1 } });
    mapa.addSource('celdas', { type: 'geojson', data: datosCeldas() });
    mapa.addLayer({ id: 'celdas', type: 'fill', source: 'celdas', paint: { 'fill-color': ['get', 'c'], 'fill-opacity': ['get', 'a'] } });
    mapa.addSource('rio', { type: 'geojson', data: { type: 'Feature', geometry: { type: 'LineString', coordinates: G.rio }, properties: { tip: 'Río Santa' } } });
    mapa.addLayer({ id: 'rio', type: 'line', source: 'rio', paint: { 'line-color': '#4696FF', 'line-width': 2, 'line-opacity': .85 } });
    mapa.addSource('vias', { type: 'geojson', data: datosVias(null) });
    mapa.addLayer({ id: 'vias-halo', type: 'line', source: 'vias', layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: { 'line-color': ['get', 'c'], 'line-width': 16, 'line-blur': 8, 'line-opacity': ['get', 'h'] } });
    mapa.addLayer({ id: 'vias', type: 'line', source: 'vias', layout: { 'line-cap': 'round', 'line-join': 'round' },
      paint: { 'line-color': ['get', 'c'], 'line-width': ['get', 'w'], 'line-opacity': ['get', 'o'] } });
    for (const p of G.pueblos) {
      const el = document.createElement('div'); el.className = 'pueblo'; el.innerHTML = `<span>${esc(p.nombre)}</span><i></i>`;
      marcadores.push(new maplibregl.Marker({ element: el, anchor: 'bottom', offset: [0, 4] }).setLngLat([p.lon, p.lat]).addTo(mapa));
    }
    for (const capa of ['celdas', 'vias', 'rio']) {
      mapa.on('mousemove', capa, e => { mapa.getCanvas().style.cursor = 'pointer'; popup.setLngLat(e.lngLat).setHTML(e.features[0].properties.tip).addTo(mapa); });
      mapa.on('mouseleave', capa, () => { mapa.getCanvas().style.cursor = ''; popup.remove(); });
    }
    mapa.on('click', 'celdas', e => { const q = e.features[0].properties.q; if (q && E.pagina === 'mapa') { E.quebrada = q; pintarLado(); } });
    mapa.loaded_ = true; actualizarMapa();
  });
}
function actualizarMapa(ruta) {
  if (!mapa || !mapa.loaded_) return;
  mapa.getSource('celdas').setData(datosCeldas());
  mapa.getSource('vias').setData(datosVias(ruta || E.ruta || null));
}
function ponerMapa(slot, ruta) {
  const el = document.getElementById('mapa'); document.getElementById(slot).appendChild(el);
  if (!mapa) crearMapa(); else { mapa.resize(); }
  E.ruta = ruta || null;
  const ajustar = () => {
    mapa.resize(); actualizarMapa(E.ruta);
    if (E.ruta) {
      const pts = E.ruta.flatMap(v => V[v].path); const lo = pts.map(p => p[0]), la = pts.map(p => p[1]);
      mapa.fitBounds([[Math.min(...lo), Math.min(...la)], [Math.max(...lo), Math.max(...la)]], { padding: 70, duration: 600, maxZoom: 10.5 });
    } else mapa.fitBounds([[-78.05, -10.2], [-77.2, -8.75]], { padding: 10, duration: 600 });
  };
  if (mapa.loaded_) ajustar(); else mapa.once('load', () => setTimeout(ajustar, 50));
}

// ── gráficos SVG ────────────────────────────────────────────────────────────────────────────────────────────────
function ejeX(horas, X, alto) {
  let s = '';
  horas.forEach((h, k) => { if (h.getHours() === 0) s += `<line x1="${X(k)}" x2="${X(k)}" y1="10" y2="${alto - 22}" stroke="#1E2A44"/><text x="${X(k) + 3}" y="${alto - 6}">${DIAS[h.getDay()]} ${dd(h.getDate())}</text>`; });
  return s;
}
function graficoAcum(q) {
  const W = 680, H = 280, L = 40, R = 10, T = 12, B = 26, hs = D.horas_serie.map(fecha), a = q.serie.acum.map(v => v ?? 0);
  const top = Math.max(max(a), q.p99) * 1.15, X = k => L + (W - L - R) * k / (a.length - 1), Y = v => T + (H - T - B) * (1 - v / top);
  const linea = a.map((v, k) => `${k ? 'L' : 'M'}${X(k).toFixed(1)} ${Y(v).toFixed(1)}`).join('');
  const kAhora = hs.findIndex(h => h >= REF);
  let s = `<svg class="grafico" viewBox="0 0 ${W} ${H}" role="img" aria-label="Lluvia líquida acumulada en 24 horas">`;
  for (let v = 0; v <= top; v += top > 40 ? 10 : 5) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#1E2A44"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`;
  s += ejeX(hs, X, H);
  s += `<path d="${linea}L${X(a.length - 1)} ${Y(0)}L${X(0)} ${Y(0)}Z" fill="#2BB3A3" fill-opacity=".2"/><path d="${linea}" fill="none" stroke="#5FD4C4" stroke-width="2"/>`;
  [[q.p90, 1, 'p90 · Atención'], [q.p97, 2, 'p97 · Alerta'], [q.p99, 3, 'p99 · Peligro']].forEach(([v, n, t]) =>
    s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="${HEX[n]}" stroke-dasharray="5 4" stroke-width="1.5"/><text x="${L + 4}" y="${Y(v) - 4}" style="fill:${TXT[n]}">${t} · ${Math.round(v)} mm</text>`);
  if (kAhora >= 0) s += `<line x1="${X(kAhora)}" x2="${X(kAhora)}" y1="${T}" y2="${H - B}" stroke="#C9D4E3" stroke-dasharray="2 3"/><text x="${X(kAhora) + 4}" y="${T + 10}" style="fill:#C9D4E3">ahora</text>`;
  return s + '</svg>';
}
function graficoBarras(q) {
  const W = 680, H = 170, L = 40, R = 10, T = 10, B = 26, hs = D.horas_serie.map(fecha), li = q.serie.liq.map(v => v ?? 0), ni = q.serie.nieve.map(v => v ?? 0);
  const top = Math.max(max(li.map((v, k) => v + ni[k])), 0.5) * 1.1, X = k => L + (W - L - R) * k / li.length, Y = v => T + (H - T - B) * (1 - v / top), bw = (W - L - R) / li.length * 0.8;
  let s = `<svg class="grafico" viewBox="0 0 ${W} ${H}" role="img" aria-label="Lluvia y nieve por hora">`;
  s += `<line x1="${L}" x2="${W - R}" y1="${Y(0)}" y2="${Y(0)}" stroke="#2A3A58"/><text x="${L - 6}" y="${Y(top / 1.1) + 4}" text-anchor="end">${(top / 1.1).toFixed(1)}</text>`;
  s += ejeX(hs, X, H);
  li.forEach((v, k) => { if (v > 0.01) s += `<rect x="${X(k)}" y="${Y(v)}" width="${bw}" height="${Y(0) - Y(v)}" fill="#4C8DFF" rx="1"/>`;
    if (ni[k] > 0.01) s += `<rect x="${X(k)}" y="${Y(v + ni[k])}" width="${bw}" height="${Y(v) - Y(v + ni[k])}" fill="#B48CFF" rx="1"/>`; });
  const kAhora = hs.findIndex(h => h >= REF);
  if (kAhora >= 0) s += `<line x1="${X(kAhora)}" x2="${X(kAhora)}" y1="${T}" y2="${H - B}" stroke="#C9D4E3" stroke-dasharray="2 3"/>`;
  return s + `<text x="${W - R}" y="${T + 10}" text-anchor="end"><tspan style="fill:#4C8DFF">■</tspan> Lluvia  <tspan style="fill:#B48CFF">■</tspan> Nieve (mm por hora)</text></svg>`;
}
function graficoNieve() {
  const W = 1000, H = 240, L = 50, R = 12, T = 12, B = 26;
  const hs = D.limite.horas.map(fecha), m = D.limite.m, idx = hs.map((h, k) => k).filter(k => hs[k] >= new Date(REF - 864e5) && m[k] !== null);
  if (idx.length < 2) return '<p class="nota">Sin línea de nieve clara en estas horas.</p>';
  const pasos = D.vias.filter(v => v.tipo === 'paso de montaña');
  const vals = [...idx.map(k => m[k]), ...pasos.map(p => p.alt_max)], lo = Math.min(...vals) - 150, hi = Math.max(...vals) + 150;
  const X = i => L + (W - L - R) * i / (idx.length - 1), Y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  let s = `<svg class="grafico" viewBox="0 0 ${W} ${H}" role="img" aria-label="Línea de nieve y altura de los pasos">`;
  for (let v = Math.ceil(lo / 200) * 200; v <= hi; v += 200) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#1E2A44"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${miles(v)}</text>`;
  s += ejeX(idx.map(k => hs[k]), X, H);
  s += `<path d="${idx.map((k, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(m[k]).toFixed(1)}`).join('')}" fill="none" stroke="#B48CFF" stroke-width="2.2"/>`;
  pasos.forEach((p, i) => s += `<line x1="${L}" x2="${W - R}" y1="${Y(p.alt_max)}" y2="${Y(p.alt_max)}" stroke="#5FD4C4" stroke-dasharray="5 4"/><text x="${i ? W - R - 4 : L + 4}" y="${Y(p.alt_max) - 5}" text-anchor="${i ? 'end' : 'start'}" style="fill:#5FD4C4">${esc(p.nombre.split(' – ')[1])} ${miles(p.alt_max)} m</text>`);
  return s + '</svg>';
}

// ── pantallas ───────────────────────────────────────────────────────────────────────────────────────────────────
function kpis(qs = D.quebradas, titulo = 'Quebradas en Alerta o Peligro') {
  const peor = D.vias.slice().sort((a, b) => b.nivel - a.nivel)[0], lm = limiteMed(), t = qs.slice().sort((a, b) => b.nivel - a.nivel || b.ll24 - a.ll24)[0];
  return `<div class="cols c-4">${kpi(titulo, `${qs.filter(q => q.nivel >= 2).length} <span style="color:#7F91A8;font-size:18px">de ${qs.length}</span>`, 'según el umbral de cada quebrada', I.tri)}
    ${kpi('Vía más comprometida', esc(sinVia(peor.nombre)), `${badge(peor.nivel, false)} &nbsp;${esc(peor.motivo)}`, I.oct)}
    ${kpi('Línea de nieve', lm ? `~${miles(lm[0])} m` : '—', lm ? `entre ${miles(lm[1])} y ${miles(lm[2])} m en 72 h` : '', I.nieve)}
    ${kpi('Próximo pico de lluvia', t ? `${Math.round(t.ll24)} mm` : '—', t ? `${esc(t.nombre)} · ${esc(t.pico)}` : '', I.gota)}</div>`;
}
function hero(n, h, b) { return `<div class="hero n${n}" style="border:1px solid ${HEX[n]}88"><div>${svg(ICONO[n], 22, HEX[n])}</div><div><div class="h">${h}</div><div class="b">${b}</div></div></div>`; }

function pRuta(v) {
  const lugares = [...G.tramos, ...Object.keys(G.pasos_pueblo)], op = s => lugares.map(l => `<option${l === s ? ' selected' : ''}>${l}</option>`).join('');
  const malo = E.desde === E.hasta || (G.pasos_pueblo[E.desde] && G.pasos_pueblo[E.hasta] && G.pasos_pueblo[E.desde][0] === G.pasos_pueblo[E.hasta][0]);
  const ruta = malo ? null : tramosRuta(E.desde, E.hasta);
  let izq = `<div class="dos"><div><label class="campo" for="desde">Desde</label><select class="ctrl" id="desde">${op(E.desde)}</select></div>
    <div><label class="campo" for="hasta">Hasta</label><select class="ctrl" id="hasta">${op(E.hasta)}</select></div></div>`;
  if (!ruta) izq += '<div class="card nota">Elige dos lugares distintos.</div>';
  else {
    const [n, h, b, niv] = ventana(ruta), lm = limiteMed();
    izq += hero(n, h, b) + '<div class="sec">Tramos de tu ruta</div>' +
      ruta.map(r => `<div class="fila"><div style="flex:1;min-width:0"><div class="t">${esc(sinVia(r))}</div><div class="d">${esc(mayus(V[r].motivo))}</div>${franja(V[r].niveles)}</div><div>${badge(max(V[r].niveles))}</div></div>`).join('') +
      `<div class="card"><div class="sec" style="margin-top:0">Toda la ruta · próximas 72 h</div>${franja(niv, true)}${marcas(HORAS.length)}</div>
       <div class="chips">${lm ? `<span class="chip">${svg(I.nieve, 13, '#8FA1B8')} Línea de nieve ~${miles(lm[0])} m</span>` : ''}<span class="chip">${svg(I.reloj, 13, '#8FA1B8')} Hasta ${esc(D.fin_txt)}</span></div>`;
  }
  v.innerHTML = `<div class="cols c-5-7"><div>${izq}</div><div id="slot-ruta"></div></div><div style="height:18px"></div>${kpis()}`;
  document.getElementById('desde').onchange = e => { E.desde = e.target.value; pintar(); };
  document.getElementById('hasta').onchange = e => { E.hasta = e.target.value; pintar(); };
  ponerMapa('slot-ruta', ruta);
}

function pMapa(v) {
  const pesos = HORAS.map((_, k) => D.quebradas.reduce((s, q) => s + (q.niveles[k] >= 2 ? q.niveles[k] ** 2 : 0), 0));
  E.pico = pesos.indexOf(max(pesos));
  v.innerHTML = `<div class="cols c-3-8"><div id="lado"></div><div>
      <div class="cols c-2" style="gap:16px;align-items:end;margin-bottom:12px">
        <div class="deslizador"><div class="lab"><span>Hora del pronóstico</span><b id="hora-txt"></b></div><input type="range" id="hora" min="0" max="${HORAS.length - 1}" value="${E.hora}" aria-label="Hora del pronóstico"></div>
        <div><div class="campo" style="font-size:13.5px;margin-bottom:6px">Capa</div><div class="seg" id="capas">${['Nivel', 'Lluvia', 'Nieve', 'Línea de nieve'].map(m => `<button class="${m === E.modo ? 'on' : ''}">${m}</button>`).join('')}</div></div>
      </div><div id="slot-mapa"></div><div class="leyenda" id="leyenda"></div></div></div><div style="height:18px"></div>${kpis()}`;
  document.getElementById('hora').oninput = e => { E.hora = Number(e.target.value); pintarLado(); actualizarMapa(); };
  document.getElementById('capas').onclick = e => { const b = e.target.closest('button'); if (!b) return; E.modo = b.textContent; document.querySelectorAll('#capas button').forEach(x => x.classList.toggle('on', x === b)); pintarLado(); actualizarMapa(); };
  ponerMapa('slot-mapa', null); pintarLado();
}
function pintarLado() {
  const lado = document.getElementById('lado'); if (!lado) return;
  const k = E.hora, nq = D.quebradas.map(q => q.niveles[k]), na = nq.filter(n => n >= 2).length, nn = max(nq);
  document.getElementById('hora-txt').textContent = `${cuando(HORAS[k], REF)} · +${k + 1} h`;
  document.getElementById('hora').value = k;
  const q = QN[E.quebrada];
  lado.innerHTML = hero(nn, `${na} de ${nq.length} quebradas`, `en Alerta o Peligro ${cuando(HORAS[k], REF)}`) +
    `<button class="btn" id="pico">${svg(I.rayo, 15)} Ir al pico · ${cuando(HORAS[E.pico], REF)}</button>
    <div class="sec">Vías a esa hora</div>` +
    D.vias.map(x => `<div class="fila" style="padding:9px 12px;align-items:center"><div class="t" style="font-size:13.5px">${esc(sinVia(x.nombre))}</div><div>${svg(ICONO[x.niveles[k]], 17, HEX[x.niveles[k]])}</div></div>`).join('') +
    (q ? `<div class="card" style="margin-top:6px"><div style="display:flex;justify-content:space-between;gap:8px"><b>${esc(q.nombre)}</b>${badge(q.niveles[k])}</div>
      <div class="nota">${Math.round(q.ll24)} mm en 24 h (pico ${esc(q.pico)}) · umbral p90 ${Math.round(q.p90)} mm</div>${franja(q.niveles)}</div>
      <button class="btn" id="ficha">${svg(I.flecha, 15)} Ver ficha completa</button><p class="nota">Toca otra quebrada en el mapa para cambiarla.</p>` : '');
  document.getElementById('pico').onclick = () => { E.hora = E.pico; pintarLado(); actualizarMapa(); };
  const f = document.getElementById('ficha'); if (f) f.onclick = () => ir('quebradas');
  const lim = D.limite_h[k];
  document.getElementById('leyenda').innerHTML = ({ Nivel: NOMBRE.map((n, i) => `<span style="color:${HEX[i]}">■</span> ${n}`).join(' · '),
    Lluvia: 'Azul: lluvia líquida de las 24 h que terminan a esa hora (más intenso = más lluvia)',
    Nieve: 'Lila: nieve de las 24 h que terminan a esa hora (1 mm de agua ≈ 1 cm de nieve)',
    'Línea de nieve': `Blanco: terreno sobre la línea de nieve (~${lim !== null ? miles(lim) : '—'} m)` })[E.modo] + ' · Cuencas y cauce calculados del relieve de 3 km (aproximados)';
}

function pQuebradas(v) {
  const q = QN[E.quebrada] || Q[0], n = q.nivel, [cn, cm] = confianza(q);
  v.innerHTML = `<div class="cols c-5-7"><div>
      <label class="campo" for="qsel">Quebrada</label><select class="ctrl" id="qsel">${Q.map(x => `<option value="${esc(x.nombre)}"${x.nombre === q.nombre ? ' selected' : ''}>${NOMBRE[x.nivel]} · ${esc(x.nombre)}</option>`).join('')}</select>
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin:14px 0 12px"><div style="font-size:22px;font-weight:600">${esc(q.nombre)} · ${esc(q.pueblo)}</div>${badge(n)}</div>
      <div class="grid2">
        <div class="stat"><div class="v">${Math.round(q.ll24)} mm</div><div class="l">de lluvia en 24 h (pico ${esc(q.pico)})</div></div>
        <div class="stat"><div class="v">${q.pct_liq ?? '—'} %</div><div class="l">cae como lluvia (el resto, nieve)</div></div>
        <div class="stat"><div class="v">${Math.round(q.previa)} mm</div><div class="l">en los 3 días previos${q.saturado ? ' · suelo saturado' : ''}</div></div>
        <div class="stat"><div class="v">${q.area} km²</div><div class="l">de cuenca · ${q.glaciar} % sobre 4 800 m · Cordillera ${esc(q.cordillera)}</div></div></div>
      <div class="card"><div class="sec" style="margin-top:0">Umbrales de esta quebrada (lluvia en 24 h)</div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">${badge(1, false)} ≥ ${Math.round(q.p90)} mm &nbsp; ${badge(2, false)} ≥ ${Math.round(q.p97)} mm &nbsp; ${badge(3, false)} ≥ ${Math.round(q.p99)} mm</div>
        <p class="nota" style="margin:8px 0 0">Percentiles 90, 97 y 99 de la temporada de lluvias pasada (dic 2025 – mar 2026) en esta misma cuenca. Con suelo saturado, la alerta sube un nivel.</p></div>
      <div class="card" style="border-color:#5A4A1A;background:rgba(230,190,0,.06)"><div style="display:flex;gap:10px"><div>${svg(I.info, 18, '#F2D04B')}</div>
        <div><b>Confianza ${cn}</b><p class="nota" style="margin:4px 0 0">${esc(cm)}</p></div></div></div>
    </div><div>
      <div class="sec" style="margin-top:4px">Lluvia líquida acumulada en 24 h · a la izquierda de «ahora», los 3 días previos</div><div class="card" style="padding:10px">${graficoAcum(q)}</div>
      <div class="sec">Precipitación por hora</div><div class="card" style="padding:10px">${graficoBarras(q)}</div>
      <div class="sec">Nivel hora por hora · próximas 72 h</div>${franja(q.niveles, true)}${marcas(HORAS.length)}
    </div></div>
    <div class="sec" style="margin-top:22px">Todas las quebradas · ordenadas por riesgo (toca una fila)</div>
    <div class="card envoltura" style="padding:6px 8px"><table class="tabla"><thead><tr><th>Quebrada</th><th>Nivel</th><th>Lluvia 24 h</th><th>Umbral p90</th><th>Como lluvia</th><th>Pico</th><th>Cerca de</th></tr></thead><tbody>
    ${Q.map(x => `<tr class="clic" data-q="${esc(x.nombre)}"><td>${esc(x.nombre)}</td><td>${badge(x.nivel)}</td><td>${mm(x.ll24)}</td><td>${mm(x.p90)}</td><td>${x.pct_liq ?? '—'}${x.pct_liq !== null ? ' %' : ''}</td><td>${esc(x.pico)}</td><td>${esc(x.pueblo)}</td></tr>`).join('')}</tbody></table></div>`;
  document.getElementById('qsel').onchange = e => { E.quebrada = e.target.value; pintar(); };
  v.querySelector('tbody').onclick = e => { const tr = e.target.closest('tr'); if (tr) { E.quebrada = tr.dataset.q; pintar(); window.scrollTo({ top: 0, behavior: 'smooth' }); } };
}

function pTurismo(v) {
  const sil = '<svg class="sil" width="190" height="190" viewBox="0 0 24 24"><path d="M0 22 L7 9 L11 15 L16 5 L24 22 Z" fill="#C9D4E3"/></svg>';
  const cartas = D.vias.filter(x => x.tipo === 'paso de montaña').map(x => { const p = D.pasos[x.nombre];
    return `<div class="card paso">${sil}<div style="display:flex;justify-content:space-between;gap:10px;align-items:flex-start"><div>
      <div style="font-size:19px;font-weight:600">${esc(x.nombre)}</div><div class="nota">hasta ${miles(x.alt_max)} m (relieve de 3 km) · ${esc(x.motivo)}</div></div>${badge(x.nivel)}</div>
      <div class="grid3"><div class="stat"><div class="l">${svg(I.nieve, 13, '#8FA1B8')} Nieve en 24 h</div><div class="v">${Math.round(x.nieve_cm)} cm</div></div>
      <div class="stat"><div class="l">${svg(I.niebla, 13, '#8FA1B8')} Neblina</div><div class="v">${x.neblina_h} h</div><div class="l">de las próximas 72 h</div></div>
      <div class="stat"><div class="l">${svg(I.reloj, 13, '#8FA1B8')} Mejor hora para subir</div><div style="font-size:14.5px;font-weight:600;margin-top:4px">${mejorHora(p)}</div></div></div>
      ${franja(p.nivel, true)}${marcas(HORAS.length)}</div>`; }).join('');
  v.innerHTML = `<div class="cols c-2">${cartas}</div><div class="sec">Línea de nieve · si baja de la altura del paso, cae nieve sobre la vía</div>
    <div class="card" style="padding:10px">${graficoNieve()}</div><p class="nota">Mejor hora: primera ventana de 4 h de día sin neblina (humedad &lt; 95 %), sin nevada y sin alerta por quebradas.</p>${kpis()}`;
}

function pMunicipio(v) {
  const distritos = ['Todos', ...G.pueblos.map(p => p.nombre).filter(p => D.quebradas.some(q => q.pueblo === p))];
  if (!distritos.includes(E.distrito)) E.distrito = 'Todos';
  const qs = Q.filter(q => E.distrito === 'Todos' || q.pueblo === E.distrito);
  v.innerHTML = `<div style="display:flex;gap:12px;align-items:flex-end;flex-wrap:wrap;margin-bottom:14px"><div style="min-width:220px"><label class="campo" for="dist">Distrito</label>
      <select class="ctrl" id="dist">${distritos.map(d => `<option${d === E.distrito ? ' selected' : ''}>${d}</option>`).join('')}</select></div>
      <button class="btn" id="bajar" style="width:auto">${svg(I.bajar, 15)} Descargar boletín</button></div>
    ${kpis(qs, 'Quebradas del distrito en Alerta o Peligro')}
    <div class="card envoltura" style="padding:6px 8px"><table class="tabla"><thead><tr><th>Quebrada</th><th>Nivel</th><th>Lluvia 24 h</th><th>Umbral p90 / p99</th><th>Como lluvia</th><th>3 días previos</th><th>Suelo</th><th>Pico</th><th style="min-width:140px">Próximas 72 h</th></tr></thead><tbody>
    ${qs.map(q => `<tr><td>${esc(q.nombre)}</td><td>${badge(q.nivel)}</td><td>${mm(q.ll24)}</td><td>${Math.round(q.p90)} / ${Math.round(q.p99)} mm</td><td>${q.pct_liq ?? '—'}${q.pct_liq !== null ? ' %' : ''}</td><td>${mm(q.previa)}</td><td>${q.saturado ? 'Saturado' : 'Normal'}</td><td>${esc(q.pico)}</td><td>${franja(q.niveles)}</td></tr>`).join('')}</tbody></table></div>
    ${E.bt.length ? `<div class="sec">Validación con eventos pasados · boletín de las 7 a. m. del día anterior</div>
    <div class="card envoltura" style="padding:6px 8px"><table class="tabla"><thead><tr><th>Fecha</th><th>Evento</th><th>Nivel cerca</th><th>Lluvia pronosticada</th><th>Quebradas en alerta</th><th>Fuente</th></tr></thead><tbody>
    ${E.bt.map(b => `<tr><td>${esc(b.evento)}</td><td>${esc(b.lugar)}</td><td>${badge(['verde', 'amarillo', 'naranja', 'rojo'].indexOf(b.nivel_quebradas_cerca), false)}</td><td>${Math.round(b.lluvia_liquida_24h_mm)} mm (p90 ${Math.round(b.p90_mm)})</td><td>${b.quebradas_en_alerta_todo_el_valle} de ${b.de}</td><td>${esc(b.fuente)}</td></tr>`).join('')}</tbody></table></div>
    <p class="nota">Acierta en lluvias largas y no da falsas alarmas en temporada seca; no ve tormentas convectivas (granizo de nov 2026). Fechas tomadas de notas de prensa: hay que confirmarlas.</p>` : ''}`;
  document.getElementById('dist').onchange = e => { E.distrito = e.target.value; pintar(); };
  document.getElementById('bajar').onclick = () => {
    const t = D.whatsapp['municipio:' + (E.distrito === 'Todos' ? '' : E.distrito)] || D.whatsapp.todos;
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([t.replace(/\*/g, '').replace(/(^|\s)_|_(\s|$)/g, '$1$2')], { type: 'text/plain;charset=utf-8' }));
    a.download = `boletin_nan_alerta_${(E.distrito === 'Todos' ? 'callejon' : E.distrito).toLowerCase()}_${D.ahora}.txt`; a.click();
  };
}

function waHtml(t) { return esc(t).replace(/\*(.+?)\*/g, '<b>$1</b>').replace(/(^|\s)_(.+?)_(?=\s|$)/g, '$1<i>$2</i>'); }
function pWhatsapp(v) {
  const perfiles = [['transportista', 'Transportista'], ['municipio', 'Municipio / Defensa Civil'], ['turismo', 'Operador turístico'], ['todos', 'Todos']];
  const pueblos = [...new Set(D.quebradas.map(q => q.pueblo))];
  const msg = E.perfil === 'municipio' ? D.whatsapp['municipio:' + E.distritoWa] : D.whatsapp[E.perfil];
  v.innerHTML = `<div class="cols c-5-6"><div>
      <div class="campo">¿Para quién es el mensaje?</div><div class="radios" id="perfiles">${perfiles.map(([k, t]) => `<label><input type="radio" name="perfil" value="${k}"${k === E.perfil ? ' checked' : ''}> ${t}</label>`).join('')}</div>
      ${E.perfil === 'municipio' ? `<label class="campo" for="dwa">Distrito</label><select class="ctrl" id="dwa" style="margin-bottom:12px"><option value="">Todos</option>${pueblos.map(p => `<option${p === E.distritoWa ? ' selected' : ''}>${p}</option>`).join('')}</select>` : ''}
      <div class="card"><b>Un mensaje corto, solo texto</b><p class="nota" style="margin:6px 0 0">Llega aunque haya poca señal en la ruta. Cada perfil ve primero lo suyo: el transportista, las vías; el municipio, sus quebradas; el operador turístico, los pasos de montaña.</p></div>
      <a class="btn prim" href="https://wa.me/?text=${encodeURIComponent(msg)}" target="_blank" rel="noopener">${svg(I.enviar, 15, '#06231F')} Enviar por WhatsApp</a>
      <div style="height:8px"></div><button class="btn" id="copiar">Copiar el texto</button>
      <p class="nota">Siguiente fase: suscripción por ruta o distrito, con avisos solo cuando cambia el nivel (requiere la API de WhatsApp Business).</p></div>
    <div><div class="telefono"><div class="barra"><div class="av">${svg(I.tri, 18, '#06231F', 2.2)}</div><div><div style="font-weight:600;font-size:14px;color:#E9EDEF">Ñan Alerta</div><div style="font-size:11.5px;color:#8696A0">boletín automático</div></div></div>
      <div class="burbuja">${waHtml(msg)}<div class="hr">${dd(REF.getHours())}:00</div></div></div></div></div>`;
  document.getElementById('perfiles').onchange = e => { E.perfil = e.target.value; pintar(); };
  const dw = document.getElementById('dwa'); if (dw) dw.onchange = e => { E.distritoWa = e.target.value; pintar(); };
  document.getElementById('copiar').onclick = async e => { try { await navigator.clipboard.writeText(msg); e.target.textContent = 'Copiado'; } catch { e.target.textContent = 'No se pudo copiar'; } };
}

function pReportar(v) {
  const lugares = [...D.quebradas.slice().sort((a, b) => a.k - b.k).map(q => q.nombre), ...G.pueblos.map(p => 'Pueblo: ' + p.nombre)];
  v.innerHTML = `<div class="cols c-5-6"><div>
      <div class="card"><b style="font-size:16px">Reportar un huaico o una vía bloqueada</b><p class="nota" style="margin:6px 0 0">Arma el reporte y compártelo por WhatsApp con tu municipio o tu grupo. Incluye el nivel que mostraba Ñan Alerta, para calibrar los umbrales de cada quebrada. No pedimos nombre ni teléfono.</p></div>
      <form id="rep"><div class="campo">Tipo</div><div class="radios">${['Huaico', 'Derrumbe', 'Vía bloqueada', 'Desborde'].map((t, i) => `<label><input type="radio" name="tipo" value="${t}"${i ? '' : ' checked'}> ${t}</label>`).join('')}</div>
        <label class="campo" for="lugar">Dónde</label><select class="ctrl" id="lugar" style="margin-bottom:10px">${lugares.map(l => `<option>${esc(l)}</option>`).join('')}</select>
        <div class="dos"><div><label class="campo" for="dia">Día</label><input class="ctrl" type="date" id="dia" value="${REF.getFullYear()}-${dd(REF.getMonth() + 1)}-${dd(REF.getDate())}"></div>
          <div><label class="campo" for="hh">Hora (Perú)</label><input class="ctrl" type="time" id="hh" value="${dd(REF.getHours())}:00"></div></div>
        <label class="campo" for="nota">Qué pasó (opcional)</label><textarea class="ctrl" id="nota" rows="3" maxlength="400" placeholder="Ej.: el huaico cruzó la vía a la altura del km 12"></textarea>
        <div style="height:10px"></div><button class="btn prim" type="submit">${svg(I.enviar, 15, '#06231F')} Compartir reporte por WhatsApp</button></form><div id="rep-ok"></div></div>
    <div><div class="sec" style="margin-top:0">Así ayuda tu reporte</div><div class="card nota" style="line-height:1.7">
      1. Cada reporte dice dónde y cuándo pasó, y qué nivel mostraba la app.<br>2. Si hubo huaicos con la quebrada en Normal, su umbral está muy alto; si hubo Alerta sin eventos, muy bajo.<br>
      3. Con varios reportes por temporada se recalculan los umbrales de cada quebrada.<br><br>La app completa (Streamlit, en el repositorio) guarda los reportes con foto; esta versión web los comparte por WhatsApp.</div></div></div>`;
  document.getElementById('rep').onsubmit = e => {
    e.preventDefault();
    const tipo = v.querySelector('input[name=tipo]:checked').value, lugar = document.getElementById('lugar').value;
    const q = QN[lugar], txt = `*Reporte Ñan Alerta*\n${tipo} en ${lugar}\n${document.getElementById('dia').value} ${document.getElementById('hh').value} (hora Perú)` +
      (q ? `\nNivel en la app: ${NOMBRE[q.nivel]} (boletín ${D.ahora_txt})` : '') + (document.getElementById('nota').value.trim() ? `\n${document.getElementById('nota').value.trim()}` : '');
    window.open('https://wa.me/?text=' + encodeURIComponent(txt), '_blank', 'noopener');
    document.getElementById('rep-ok').innerHTML = '<div class="ok">Gracias, tu reporte ayuda a calibrar las alertas.</div>';
  };
}

const COMO = `<details class="como"><summary>¿Cómo funciona y qué tan confiable es?</summary>
<p><b>Por qué importa la escala de 3 km.</b> En la Cordillera Blanca la misma tormenta puede caer como nieve en la parte alta de la cuenca (se queda ahí) o como lluvia (baja de inmediato). Lo decide la temperatura en cada punto, que cambia ~6 °C por cada 1 000 m. El GFS de 27 km promedia valles y cumbres; nuestro modelo da la temperatura cada 3 km.</p>
<p><b>Cómo se calcula.</b> GFS (Open-Meteo) → nuestro modelo de 3 km (0.6 × modelo del equipo + 0.4 × PucpPandaPrime, 36 redes; 0.50661 en Kaggle). La lluvia del GFS (que nuestro modelo no mejora) se multiplica por la fracción líquida según nuestra temperatura (todo nieve ≤ 0 °C, todo lluvia ≥ 2 °C). Para cada hora, la lluvia líquida de las 24 h previas de cada cuenca se compara con la temporada de lluvias pasada de esa misma quebrada: Atención ≥ p90, Alerta ≥ p97, Peligro ≥ p99; con suelo saturado sube un nivel. Cada tramo de la PE-3N toma el peor nivel de las quebradas que lo cruzan; en los pasos de montaña se suma la nieve sobre la vía y la neblina.</p>
<p><b>Errores del modelo de 3 km</b> (validación 16–30 jun 2024): humedad ± 8 %, temperatura ± 0.8 °C, viento ± 1.5 m/s.</p>
<p><b>Limitaciones.</b> Los umbrales son iniciales y hay que calibrarlos con huaicos reales. El pronóstico de esta web se calcula con nuestro modelo y se publica como archivo: ver la fecha del boletín arriba. No reemplaza los avisos de SENAMHI ni de INDECI.</p></details>`;

function pintar() {
  if (!D) return;
  document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('on', b.dataset.p === E.pagina));
  document.getElementById('mapa-casa').appendChild(document.getElementById('mapa'));
  const v = document.getElementById('vista');
  ({ ruta: pRuta, mapa: pMapa, quebradas: pQuebradas, turismo: pTurismo, municipio: pMunicipio, whatsapp: pWhatsapp, reportar: pReportar })[E.pagina](v);
  v.insertAdjacentHTML('beforeend', COMO);
}

iniciar().catch(e => { document.getElementById('vista').innerHTML = `<p class="cargando">No se pudo cargar el pronóstico (${esc(e.message)}).</p>`; console.error(e); });
document.getElementById('vista').innerHTML = '<p class="cargando">Cargando el pronóstico…</p>';
