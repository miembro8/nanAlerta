"""
Ñan Alerta · alerta temprana de huaicos y cierre de vías en el Callejón de Huaylas (Áncash) — app web.

    pip install -r requirements.txt
    streamlit run app/app.py          # desde la raíz del repositorio (así toma el tema de .streamlit/config.toml)

Baja el GFS de hoy (Open-Meteo), lo pasa por nuestro modelo de 3 km (el mismo de la submission final de Kaggle,
0.50661) y arma un semáforo por quebrada y por tramo de carretera para las próximas 72 horas, hora por hora.
Pantallas: Mi ruta (ventana segura para viajar), Mapa vivo (deslizador de 72 h), Quebradas (ficha), Turismo (pasos de
montaña), Municipio (boletín PDF), WhatsApp y Reportar huaico (los reportes quedan en app/reportes/ para calibrar).
"""
import base64
import html
import io
import re
import sys
import textwrap
import urllib.parse
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
import riesgo_huaicos as rh  # noqa: E402
from datos_gfs import descargar  # noqa: E402
from modelo_final import ModeloFinal  # noqa: E402

CACHE = APP / 'cache'; CACHE.mkdir(exist_ok=True)
REPORTES = APP / 'reportes'
NOMBRE = ['Normal', 'Atención', 'Alerta', 'Peligro']
HEX = ['#2EA043', '#E6BE00', '#F07814', '#D21E1E']
RGB = [(46, 160, 67), (230, 190, 0), (240, 120, 20), (210, 30, 30)]
NIV = {n: k for k, n in enumerate(rh.NIVELES)}
DIAS = ['lun', 'mar', 'mié', 'jue', 'vie', 'sáb', 'dom']
PAGINAS = ['Mi ruta', 'Mapa vivo', 'Quebradas', 'Turismo', 'Municipio', 'WhatsApp', 'Reportar']
PASO_PUEBLO = {'Yanama': ('Yungay', 'Yungay – Llanganuco – Yanama'), 'Chacas': ('Carhuaz', 'Carhuaz – Punta Olímpica – Chacas')}

st.set_page_config(page_title='Ñan Alerta · Callejón de Huaylas', page_icon='⛰️', layout='wide', initial_sidebar_state='collapsed')


# ── íconos (trazos de línea) y estilos ────────────────────────────────────────────────────────────────────────────
def _svg(cuerpo, t=14, w=2.2, color='#8FA1B8'):
    """Ícono de línea como <img> (st.html no deja pasar <svg> en línea)."""
    s = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{t}" height="{t}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
         f'stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round">{cuerpo.replace("currentColor", color)}</svg>')
    return (f'<img src="data:image/svg+xml;base64,{base64.b64encode(s.encode()).decode()}" width="{t}" height="{t}" alt="" '
            'style="display:inline-block;vertical-align:middle">')


I_OK = '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>'
I_INFO = '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>'
I_TRI = ('<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
         '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>')
I_OCT = ('<polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/>'
         '<line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>')
I_RELOJ = '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>'
I_NIEVE = ('<line x1="2" y1="12" x2="22" y2="12"/><line x1="12" y1="2" x2="12" y2="22"/><path d="m20 16-4-4 4-4"/>'
           '<path d="m4 8 4 4-4 4"/><path d="m16 4-4 4-4-4"/><path d="m8 20 4-4 4 4"/>')
I_NIEBLA = '<path d="M4 14.9A7 7 0 1 1 15.7 8h1.8a4.5 4.5 0 0 1 2.5 8.2"/><path d="M16 17H7"/><path d="M17 21H9"/>'
I_GOTA = '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/>'
I_MONTE = '<path d="m8 3 4 8 5-5 5 15H2L8 3z"/>'
ICONO = [I_OK, I_INFO, I_TRI, I_OCT]
TXT = ['#5CD67A', '#F2D04B', '#FF9D4D', '#FF6B6B']          # color del texto de cada nivel sobre fondo oscuro

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp button, .stApp input, .stApp textarea, .stApp li { font-family: 'Inter', system-ui, sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.4rem; padding-bottom: 4.5rem; max-width: 1500px; }
.na-top { display:flex; align-items:center; gap:14px; }
.na-logo { width:50px; height:50px; border-radius:13px; background:#2BB3A3; color:#06231F; display:flex; align-items:center; justify-content:center; flex:none; }
.na-title { font-size:30px; font-weight:700; color:#5FD4C4; letter-spacing:-.6px; line-height:1.05; }
.na-sub { color:#8FA1B8; font-size:14px; margin-top:4px; }
.na-chips { display:flex; gap:8px; justify-content:flex-end; flex-wrap:wrap; margin-top:6px; }
.na-chip { display:inline-flex; align-items:center; gap:6px; padding:6px 12px; border:1px solid #24324F; border-radius:999px; color:#C9D4E3; font-size:12.5px; background:#111A2E; white-space:nowrap; }
.na-dot { width:8px; height:8px; border-radius:50%; background:#2BB3A3; display:inline-block; }
.na-card { background:#111A2E; border:1px solid #1E2A44; border-radius:16px; padding:16px 18px; margin-bottom:12px; }
.na-kpi .l { color:#8FA1B8; font-size:12.5px; display:flex; align-items:center; gap:6px; }
.na-kpi .v { font-size:27px; font-weight:600; font-variant-numeric:tabular-nums; color:#EEF3F8; margin-top:4px; line-height:1.15; }
.na-kpi .s { color:#8FA1B8; font-size:12px; margin-top:2px; }
.na-badge { display:inline-flex; align-items:center; gap:5px; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600; white-space:nowrap; }
.n0 { background:rgba(46,160,67,.15); color:#5CD67A; border:1px solid rgba(46,160,67,.45); }
.n1 { background:rgba(230,190,0,.13); color:#F2D04B; border:1px solid rgba(230,190,0,.45); }
.n2 { background:rgba(240,120,20,.15); color:#FF9D4D; border:1px solid rgba(240,120,20,.5); }
.n3 { background:rgba(210,30,30,.18); color:#FF6B6B; border:1px solid rgba(210,30,30,.55); }
.pulso { animation: pulso 1.8s ease-in-out infinite; }
@keyframes pulso { 0%,100% { box-shadow:0 0 0 0 rgba(210,30,30,.55); } 50% { box-shadow:0 0 0 7px rgba(210,30,30,0); } }
.na-row { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; padding:12px 14px; border:1px solid #1E2A44; border-radius:12px; background:#0F1729; margin-bottom:8px; }
.na-row .t { font-weight:600; color:#EEF3F8; font-size:14.5px; }
.na-row .d { color:#8FA1B8; font-size:12.5px; margin-top:3px; }
.na-strip { display:flex; height:8px; border-radius:4px; overflow:hidden; gap:1px; margin-top:9px; }
.na-strip span { flex:1; }
.na-strip.grueso { height:14px; border-radius:7px; }
.na-ticks { display:flex; justify-content:space-between; color:#7F91A8; font-size:11px; margin-top:5px; font-variant-numeric:tabular-nums; }
.na-hero { border-radius:16px; padding:16px 18px; margin:4px 0 14px 0; display:flex; gap:12px; }
.na-hero .h { font-size:18px; font-weight:600; color:#EEF3F8; }
.na-hero .b { font-size:13.5px; color:#C9D4E3; margin-top:4px; line-height:1.5; }
.na-hero.n0 { background:rgba(46,160,67,.10); } .na-hero.n1 { background:rgba(230,190,0,.09); }
.na-hero.n2 { background:rgba(240,120,20,.11); } .na-hero.n3 { background:rgba(210,30,30,.13); }
.na-sec { font-size:12px; text-transform:uppercase; letter-spacing:.08em; color:#8FA1B8; margin:16px 0 8px; font-weight:500; }
.na-grid2 { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:12px; }
.na-stat { background:#0F1729; border:1px solid #1E2A44; border-radius:12px; padding:12px 14px; }
.na-stat .v { font-size:22px; font-weight:600; color:#EEF3F8; font-variant-numeric:tabular-nums; }
.na-stat .l { font-size:12.5px; color:#8FA1B8; margin-top:2px; }
.na-tbl { width:100%; border-collapse:collapse; font-size:13px; }
.na-tbl th { color:#8FA1B8; font-weight:500; text-align:left; padding:9px 10px; border-bottom:1px solid #1E2A44; white-space:nowrap; }
.na-tbl td { padding:9px 10px; border-bottom:1px solid #16203A; color:#DCE4EE; font-variant-numeric:tabular-nums; }
.na-tbl tr:last-child td { border-bottom:none; }
.na-phone { max-width:390px; margin:0 auto; background:#0B141A; border:1px solid #2A3A58; border-radius:30px; padding:14px 12px 18px; }
.na-phone .barra { display:flex; align-items:center; gap:10px; padding:4px 6px 12px; border-bottom:1px solid #1F2C34; margin-bottom:12px; }
.na-phone .av { width:34px; height:34px; border-radius:50%; background:#2BB3A3; color:#06231F; display:flex; align-items:center; justify-content:center; }
.na-bubble { background:#005C4B; color:#E9EDEF; border-radius:12px 2px 12px 12px; padding:10px 12px; font-size:13.5px; line-height:1.5; white-space:pre-wrap; margin-left:22px; }
.na-bubble .hr { text-align:right; color:#9EC5BC; font-size:11px; margin-top:4px; }
.na-paso { position:relative; overflow:hidden; }
.na-paso .sil { position:absolute; right:-10px; bottom:-6px; opacity:.10; color:#C9D4E3; }
@media (max-width: 760px) { .na-foot { font-size:10.5px !important; padding:5px 8px !important; } .na-foot .largo { display:none; } }
.na-foot { position:fixed; bottom:0; left:0; right:0; background:rgba(11,18,32,.94); border-top:1px solid #1E2A44; color:#7F91A8; font-size:12px; text-align:center; padding:8px 12px; z-index:999; }
div[data-testid="stSegmentedControl"] button { padding-left:16px; padding-right:16px; }
</style>
"""


# ── piezas visuales ───────────────────────────────────────────────────────────────────────────────────────────────
def badge(n, pulso=True):
    return f'<span class="na-badge n{n}{" pulso" if pulso and n == 3 else ""}">{_svg(ICONO[n], 13, 2.4, TXT[n])} {NOMBRE[n]}</span>'


def franja(niv, grueso=False):
    return (f'<div class="na-strip{" grueso" if grueso else ""}">'
            + ''.join(f'<span style="background:{HEX[int(n)]}"></span>' for n in niv) + '</div>')


def marcas(n_horas):
    pasos = [0, 12, 24, 36, 48, 60, 72] if n_horas > 60 else [0, 12, 24, 36, 48]
    return '<div class="na-ticks">' + ''.join(f'<span>{"ahora" if h == 0 else f"+{h} h"}</span>' for h in pasos) + '</div>'


def kpi(etiqueta, valor, sub='', icono=I_INFO):
    return (f'<div class="na-card na-kpi"><div class="l">{_svg(icono, 14, 2)} {etiqueta}</div>'
            f'<div class="v">{valor}</div><div class="s">{sub}</div></div>')


def fila(titulo, detalle, n, niv=None):
    extra = franja(niv) if niv is not None else ''
    return (f'<div class="na-row"><div style="flex:1;min-width:0"><div class="t">{titulo}</div><div class="d">{detalle}</div>{extra}</div>'
            f'<div>{badge(n)}</div></div>')


def tabla(df, columnas):
    cab = ''.join(f'<th>{c}</th>' for c in columnas)
    cuerpo = ''.join('<tr>' + ''.join(f'<td>{v}</td>' for v in r) + '</tr>' for r in df.itertuples(index=False))
    return f'<div class="na-card" style="padding:6px 8px"><table class="na-tbl"><thead><tr>{cab}</tr></thead><tbody>{cuerpo}</tbody></table></div>'


def mm(x): return f'{x:.0f} mm' if x >= 1 else f'{x:.1f} mm'


def cuando(h, ref):
    d = (h.date() - ref.date()).days
    dia = 'hoy' if d == 0 else 'mañana' if d == 1 else f'{DIAS[h.weekday()]} {h:%d/%m}'
    return f'{dia} {h:%H}:00'


# ── datos y modelo ───────────────────────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner='Cargando el modelo de 3 km (36 redes)…')
def cargar():
    pesos = APP.parent / 'models'
    if not (pesos / 'prime' / 'configs.json').exists(): pesos = APP.parent / 'modelo_final.pt'
    static = APP.parent / 'data' / 'static.npz'
    modelo = ModeloFinal(pesos, static=static if static.exists() else None)
    return modelo, rh.Relieve(modelo.static)


@st.cache_data(ttl=3600, show_spinner=False)
def pronostico(clave):
    """clave: 'hoy:AAAAMMDDHH' (se renueva cada hora) o 'fecha:AAAA-MM-DD'. Devuelve (Y, lluvia a 3 km, times, i_ahora)."""
    modelo, _ = cargar()
    tipo, valor = clave.split(':')
    if tipo == 'hoy':
        X, lluvia, times = descargar(horas_adelante=72, dias_atras=3, cache=str(CACHE / 'gfs_hoy.npz'), cache_horas=1)
        ahora = valor
    else:
        d = date.fromisoformat(valor)
        X, lluvia, times = descargar(desde=str(d - timedelta(days=3)), hasta=str(d + timedelta(days=3)))
        ahora = f'{d:%Y%m%d}12'                                       # boletín de las 7 a. m. (hora Perú)
    Y = modelo.predecir(X, times); L3 = modelo.a_3km(lluvia)
    i = int(np.clip(np.searchsorted(times, ahora), 0, len(times) - 1))
    if tipo == 'hoy': np.savez_compressed(CACHE / 'ultimo_pronostico.npz', Y=Y, L3=L3, times=times, i=i)
    return Y, L3, times, i


@st.cache_resource(show_spinner=False)
def sombreado(_rel):
    """Relieve sombreado (a partir del relieve de 3 km suavizado) como imagen para el fondo del mapa."""
    from matplotlib.image import imsave
    from scipy.ndimage import zoom
    f = 8; z = zoom(_rel.dem.astype(float), f, order=3) * 2.5
    norte_arriba = _rel.lat[0] < _rel.lat[-1]
    if norte_arriba: z = z[::-1]
    gy, gx = np.gradient(z, 3000.0 / f)
    pend = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    az, alt_ = np.radians(315), np.radians(40)
    hs = np.clip(np.sin(alt_) * np.cos(pend) + np.cos(alt_) * np.sin(pend) * np.cos(az - asp), 0, 1)
    rgba = np.zeros(z.shape + (4,)); rgba[..., :3] = (0.25 + 0.75 * hs)[..., None] * np.array([0.78, 0.84, 0.92])
    rgba[..., 3] = 0.22 + 0.33 * (1 - hs)
    buf = io.BytesIO(); imsave(buf, rgba, format='png')
    dla, dlo = abs(float(np.diff(_rel.lat).mean())), abs(float(np.diff(_rel.lon).mean()))
    caja = [float(_rel.lon.min()) - dlo / 2, float(_rel.lat.min()) - dla / 2, float(_rel.lon.max()) + dlo / 2, float(_rel.lat.max()) + dla / 2]
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode(), caja


def pixel_poligono(rel, i, j):
    la, lo = float(rel.lat[i]), float(rel.lon[j]); dy, dx = 0.0135, 0.0137
    return [[lo - dx, la - dy], [lo + dx, la - dy], [lo + dx, la + dy], [lo - dx, la + dy]]


def mapa(rel, res, modo='Nivel', t=None, ruta=None, pueblo=None, alto=620, clave=None, al_elegir=None):
    """Mapa oscuro con relieve, cuencas, río Santa, vías y pueblos. t: hora futura (índice) o None = peor de 72 h."""
    Q, V = res['quebradas'], res['vias']
    img, caja = sombreado(rel)
    capas = [pdk.Layer('BitmapLayer', image=pdk.types.String(img), bounds=caja, opacity=1.0)]
    filas = []
    if modo == 'Nivel':
        nq = res['niveles_q'].iloc[t] if t is not None else Q.set_index('quebrada')._n
        for q in rel.quebradas:
            n = int(nq[q['nombre']]); r = Q[Q.quebrada == q['nombre']].iloc[0]
            if pueblo and r.pueblo != pueblo: continue
            tip = (f"<b>{q['nombre']}</b> · {NOMBRE[n]}<br/>{r.lluvia_liquida_24h_mm:.0f} mm de lluvia en 24 h (pico {r.pico})"
                   f"<br/>{r.pct_liquida if r.pct_liquida is not None else '—'} % cae como lluvia · {r.area_km2} km²")
            for i, j in np.argwhere(q['mascara']):
                filas.append(dict(poly=pixel_poligono(rel, i, j), color=list(RGB[n]) + [150 if n else 55], tip=tip, quebrada=q['nombre']))
    elif modo in ('Lluvia', 'Nieve'):
        campo = (res['liquida_24h_h'] if modo == 'Lluvia' else res['nieve_24h_h'])
        tope = max(float(np.percentile(campo, 99.5)), 5.0); c = campo[t if t is not None else 23]
        base = (64, 150, 255) if modo == 'Lluvia' else (190, 150, 255)
        for i in range(rel.H):
            for j in range(rel.W):
                a = int(210 * min(c[i, j] / tope, 1))
                if a > 10: filas.append(dict(poly=pixel_poligono(rel, i, j), color=list(base) + [a], quebrada='',
                                             tip=f"{c[i, j]:.1f} mm en 24 h{' de nieve (≈ cm)' if modo == 'Nieve' else ' de lluvia líquida'} · {rel.dem[i, j]:.0f} m"))
    else:                                                                   # línea de nieve
        lim = res['limite_nieve_h'][t if t is not None else 0]
        if np.isfinite(lim):
            for i, j in np.argwhere(rel.dem >= lim):
                filas.append(dict(poly=pixel_poligono(rel, i, j), color=[225, 232, 255, 120], quebrada='',
                                  tip=f'Sobre la línea de nieve (~{rh._miles(lim)} m): aquí la precipitación cae como nieve · {rel.dem[i, j]:.0f} m'))
    if filas:
        capas.append(pdk.Layer('PolygonLayer', pd.DataFrame(filas), id='cuencas', get_polygon='poly', get_fill_color='color',
                               stroked=False, pickable=True, auto_highlight=True, highlight_color=[255, 255, 255, 60]))
    rio = [[float(rel.lon[j]), float(rel.lat[i])] for i, j in rel.cauce]
    capas.append(pdk.Layer('PathLayer', pd.DataFrame([dict(path=rio, tip='Río Santa')]), get_path='path', get_color=[70, 150, 255, 220],
                           width_min_pixels=2, pickable=True))
    nv = res['niveles_vias'].iloc[t] if t is not None else V.set_index('via').nivel.map(NIV)
    vias = []
    for t_ in rel.tramos:
        nombre = f"PE-3N {t_['nombre']}"; n = int(nv[nombre]); v = V[V.via == nombre].iloc[0]
        vias.append(dict(path=[[float(rel.lon[j]), float(rel.lat[i])] for i, j in rel.cauce[t_['k0']:t_['k1'] + 1]], n=n, via=nombre,
                         tip=f"<b>{nombre}</b> · {NOMBRE[n]}<br/>{v.motivo}"))
    for nombre, pts in rh.PASOS.items():
        n = int(nv[nombre]); v = V[V.via == nombre].iloc[0]
        vias.append(dict(path=[[lo, la] for la, lo in pts], n=n, via=nombre, tip=f"<b>{nombre}</b> · {NOMBRE[n]}<br/>{v.motivo}"))
    dv = pd.DataFrame(vias)
    en_ruta = dv.via.isin(ruta) if ruta else pd.Series(True, index=dv.index)
    dv['color'] = [list(RGB[n]) + [255 if r else 90] for n, r in zip(dv.n, en_ruta)]
    dv['halo'] = [list(RGB[n]) + [70 if r else 0] for n, r in zip(dv.n, en_ruta)]
    dv['ancho'] = [7 if (r and ruta) else 5 if r else 3 for r in en_ruta]
    capas.append(pdk.Layer('PathLayer', dv, get_path='path', get_color='halo', get_width=18, width_units=pdk.types.String('pixels'), cap_rounded=True))
    capas.append(pdk.Layer('PathLayer', dv, get_path='path', get_color='color', get_width='ancho', width_units=pdk.types.String('pixels'),
                           cap_rounded=True, joint_rounded=True, pickable=True))
    pts = pd.DataFrame([dict(lon=lo, lat=la, nombre=n, tip=n) for n, (la, lo) in rh.PUEBLOS.items()])
    capas.append(pdk.Layer('ScatterplotLayer', pts, get_position='[lon, lat]', get_fill_color=[238, 243, 248], get_radius=420,
                           stroked=True, get_line_color=[11, 18, 32], line_width_min_pixels=1.5))
    capas.append(pdk.Layer('TextLayer', pts, get_position='[lon, lat]', get_text='nombre', get_size=13, get_color=[220, 228, 238],
                           get_alignment_baseline="'bottom'", get_pixel_offset=[0, -8], font_weight=600))
    if ruta:
        sel = [p for v in vias if v['via'] in ruta for p in v['path']]
        lo, la = np.array(sel)[:, 0], np.array(sel)[:, 1]
        ext = max(la.max() - la.min(), (lo.max() - lo.min()) * 1.6, 0.15)
        vista = pdk.ViewState(latitude=float(la.mean()), longitude=float(lo.mean()), zoom=float(np.clip(9.9 - np.log2(ext / 0.25), 8.3, 10.5)))
    else:
        vista = pdk.ViewState(latitude=-9.36, longitude=-77.6, zoom=8.45)
    deck = pdk.Deck(layers=capas, initial_view_state=vista, map_style='https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',
                    tooltip={'html': '{tip}', 'style': {'backgroundColor': '#111A2E', 'color': '#EEF3F8', 'fontSize': '12.5px',
                                                         'border': '1px solid #2A3A58', 'borderRadius': '10px', 'padding': '8px 10px'}})
    if al_elegir:
        return st.pydeck_chart(deck, height=alto, key=clave, on_select=al_elegir, selection_mode='single-object')
    return st.pydeck_chart(deck, height=alto, key=clave)


EJE_HORA = alt.Axis(labelExpr="['dom','lun','mar','mié','jue','vie','sáb'][day(datum.value)] + ' ' + timeFormat(datum.value, '%d %Hh')")


def grafico(c, alto):
    return c.properties(height=alto).configure_view(strokeWidth=0).configure_axis(
        gridColor='#1E2A44', domainColor='#2A3A58', labelColor='#8FA1B8', titleColor='#8FA1B8', titleFontWeight=500
    ).configure_legend(labelColor='#C9D4E3', titleColor='#8FA1B8', orient='top')


# ── rutas y ventana segura ───────────────────────────────────────────────────────────────────────────────────────
def tramos_ruta(a, b):
    """Vías (nombres de res['vias']) de un viaje entre dos pueblos, en orden."""
    pre, post = [], []
    if a in PASO_PUEBLO: a, paso = PASO_PUEBLO[a]; pre = [paso]
    if b in PASO_PUEBLO: b, paso = PASO_PUEBLO[b]; post = [paso]
    i, j = rh.TRAMOS.index(a), rh.TRAMOS.index(b)
    eje = [f'PE-3N {rh.TRAMOS[k]} – {rh.TRAMOS[k + 1]}' for k in range(min(i, j), max(i, j))]
    if i > j: eje = eje[::-1]
    ruta = pre + eje + post
    return list(dict.fromkeys(ruta))


def ventana(res, ruta):
    """Mensaje principal de 'Mi ruta': hasta cuándo se puede viajar y qué lo cambia."""
    NV, V = res['niveles_vias'][ruta], res['vias'].set_index('via')
    niv = NV.max(axis=1).values; horas = res['horas']; ref = rh.hora_peru(res['ahora'])
    def causa(k):
        v = NV.iloc[k].idxmax(); m = V.loc[v, 'motivo']
        return f"{v.replace('PE-3N ', '')}" + (f' por {m}' if m and not m.startswith('sin') else '')
    if niv.max() == 0:
        return 0, 'Ruta despejada las próximas 72 h', 'Ninguna quebrada que cruza tu ruta supera su lluvia habitual de temporada.'
    if niv.max() == 1:
        k = int(np.argmax(niv >= 1))
        return 1, 'Puedes viajar, con atención', f'Lluvia sobre lo normal en {causa(k)} desde {cuando(horas[k], ref)}. Sin señales de huaico fuerte.'
    if niv[0] >= 2:
        n = int(niv[0]); baja = np.where(niv < 2)[0]
        fin = next((int(k) for k in baja if (niv[k:k + 6] < 2).all()), None)
        cola = f'Mejora desde {cuando(horas[fin], ref)}.' if fin is not None else 'Se mantiene así las próximas 72 h.'
        return n, f'Ahora en {NOMBRE[n]}: evita viajar', f'{causa(0)}. {cola}'
    k = int(np.argmax(niv >= 2)); n = int(niv.max())
    txt = f'Desde {cuando(horas[k], ref)} sube a {NOMBRE[int(niv[k])]} en {causa(k)}.'
    if n == 3 and niv[k] < 3: txt += f' Llega a Peligro {cuando(horas[int(np.argmax(niv >= 3))], ref)}.'
    return int(niv[k]), f'Puedes viajar hasta {cuando(horas[max(k - 1, 0)], ref)}', txt


def mejor_hora(ph, ref):
    """Primera ventana de 4 h de día (06–17 h) sin neblina, sin nevada y sin alerta en un paso de montaña."""
    ok = (~ph.neblina.values) & (ph.nieve_mm_h.values < 0.1) & (ph.nivel.values < 2)
    for k in range(len(ph) - 3):
        h = ph.hora.iloc[k]
        if 6 <= h.hour <= 13 and ok[k:k + 4].all():
            return f"{cuando(h, ref)} – {(h + timedelta(hours=4)):%H}:00"
    return 'Sin una ventana clara en 72 h'


def confianza(r):
    motivos = ['la lluvia viene del GFS de 27 km (nuestro modelo mejora la temperatura, no la lluvia)',
               'no detecta bien tormentas convectivas ni granizo']
    nivel = 'media'
    if r.pct_liquida is not None and 20 <= r.pct_liquida <= 80:
        motivos.insert(0, 'la línea de nieve cruza esta cuenca, así que el error de ± 0.8 °C cambia cuánto cae como lluvia'); nivel = 'baja'
    if r.lluvia_liquida_24h_mm < 3: nivel = 'alta'; motivos = ['casi no se espera lluvia, y en días secos el pronóstico es confiable']
    return nivel, motivos


def boletin_pdf(res, pueblo, emitido):
    from matplotlib.figure import Figure
    txt = rh.texto_whatsapp(res, perfil='municipio', pueblo=pueblo, max_quebradas=14)
    for e, n in zip(rh.EMOJI.values(), NOMBRE): txt = txt.replace(e, f'[{n.upper()}]')
    txt = txt.replace('*', '').replace('_', '')
    fig = Figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.955, 'Ñan Alerta · Boletín de huaicos y vías', size=17, weight='bold', color='#0F6E64')
    fig.text(0.07, 0.932, f"{'Distrito: ' + pueblo if pueblo else 'Todo el Callejón de Huaylas'} · emitido {emitido} (hora Perú)", size=10, color='#555555')
    y = 0.9
    for linea in txt.split('\n'):
        for parte in (textwrap.wrap(linea, 100) or ['']):
            fig.text(0.07, y, parte, size=9.5, family='DejaVu Sans'); y -= 0.0175
    buf = io.BytesIO(); fig.savefig(buf, format='pdf'); return buf.getvalue()


def a_html_whatsapp(msg):
    t = html.escape(msg)
    t = re.sub(r'\*(.+?)\*', r'<b>\1</b>', t); t = re.sub(r'(?<!\w)_(.+?)_(?!\w)', r'<i>\1</i>', t)
    return t


def elegir_quebrada():
    sel = st.session_state.get('mapa_vivo')
    try: objs = sel['selection']['objects'].get('cuencas', [])
    except (KeyError, TypeError, AttributeError): objs = []
    if objs and objs[0].get('quebrada'): st.session_state['quebrada'] = objs[0]['quebrada']


def ir_a_ficha(): st.session_state['pagina'] = 'Quebradas'


# ── encabezado y fuente del pronóstico ───────────────────────────────────────────────────────────────────────────
st.html(CSS)
cab, ajustes = st.columns([5, 2], vertical_alignment='center')
with ajustes:
    with st.popover('Pronóstico', icon=':material/tune:', width='stretch'):
        fuente = st.radio('Fuente', ['Hoy (GFS en vivo)', 'Una fecha pasada'], index=0, key='fuente')
        if fuente == 'Una fecha pasada':
            fecha = st.date_input('Boletín de las 7 a. m. del día', value=date(2026, 3, 15), min_value=date(2022, 1, 5),
                                  max_value=date.today() - timedelta(days=4), key='fecha')
            clave = f'fecha:{fecha}'
        else:
            clave = f"hoy:{datetime.now(timezone.utc):%Y%m%d%H}"
        st.caption('Una fecha pasada usa el archivo de pronósticos de Open-Meteo: sirve para revisar eventos conocidos.')

modelo, rel = cargar()
try:
    with st.spinner('Bajando el GFS y corriendo nuestro modelo de 3 km (~1 minuto la primera vez)…'):
        Y, L3, times, i_ahora = pronostico(clave)
    aviso = None
except Exception as e:                                                 # sin internet o límite de la API: último guardado
    f = CACHE / 'ultimo_pronostico.npz'
    if not f.exists(): st.error(f'No se pudo bajar el GFS: {e}'); st.stop()
    d = np.load(f); Y, L3, times, i_ahora = d['Y'], d['L3'], d['times'], int(d['i'])
    aviso = f'No se pudo bajar el GFS ({e}). Se muestra el último pronóstico guardado.'
res = rh.evaluar(rel, Y, L3, times, i_ahora)
Q, V, NV, NQ, horas = res['quebradas'], res['vias'], res['niveles_vias'], res['niveles_q'], res['horas']
REF = rh.hora_peru(res['ahora'])
en_vivo = clave.startswith('hoy')

with cab:
    st.html(f'<div class="na-top"><div class="na-logo">{_svg(I_TRI, 28, 2.2, "#06231F")}</div><div><div class="na-title">Ñan Alerta</div>'
            '<div class="na-sub">Alerta temprana de huaicos y vías · Callejón de Huaylas, Áncash · IA + GFS a 3 km</div></div></div>')
with ajustes:
    st.html('<div class="na-chips">'
            + (f'<span class="na-chip"><span class="na-dot"></span>En vivo</span>' if en_vivo else '<span class="na-chip">Archivo</span>')
            + f'<span class="na-chip">{_svg(I_RELOJ, 13, 2)} Boletín {rh._texto_hora(res["ahora"])}</span></div>')
if aviso: st.warning(aviso, icon=':material/wifi_off:')

pagina = st.segmented_control('Pantalla', PAGINAS, default='Mi ruta', key='pagina', label_visibility='collapsed') or 'Mi ruta'

# indicadores comunes
n_alerta = int((Q._n >= 2).sum()); peor = V.assign(_n=V.nivel.map(NIV)).sort_values('_n', ascending=False).iloc[0]
ln = res['limite_nieve'].limite_m.iloc[i_ahora + 1:i_ahora + 73].dropna(); top = Q.iloc[0]


def fila_kpis(Qd=Q, titulo_q='Quebradas en Alerta o Peligro'):
    c = st.columns(4)
    na = int((Qd._n >= 2).sum()); t = Qd.iloc[0] if len(Qd) else None
    c[0].html(kpi(titulo_q, f'{na} <span style="color:#7F91A8;font-size:18px">de {len(Qd)}</span>',
                  'según el umbral de cada quebrada', I_TRI))
    c[1].html(kpi('Vía más comprometida', f"{peor.via.replace('PE-3N ', '')}", f"{badge(NIV[peor.nivel], False)} &nbsp;{peor.motivo}", I_OCT))
    c[2].html(kpi('Línea de nieve', f"~{rh._miles(ln.median())} m" if len(ln) else '—',
                  f"entre {rh._miles(ln.quantile(.1))} y {rh._miles(ln.quantile(.9))} m en 72 h" if len(ln) else '', I_NIEVE))
    c[3].html(kpi('Próximo pico de lluvia', f'{t.lluvia_liquida_24h_mm:.0f} mm' if t is not None else '—',
                  f'{t.quebrada} · {t.pico}' if t is not None else '', I_GOTA))


# ══ MI RUTA ═════════════════════════════════════════════════════════════════════════════════════════════════════
if pagina == 'Mi ruta':
    izq, der = st.columns([5, 7], gap='large')
    with izq:
        lugares = rh.TRAMOS + list(PASO_PUEBLO)
        c1, c2 = st.columns(2)
        a = c1.selectbox('Desde', lugares, index=lugares.index('Huaraz'), key='desde')
        b = c2.selectbox('Hasta', lugares, index=lugares.index('Caraz'), key='hasta')
        if a == b or (a in PASO_PUEBLO and b in PASO_PUEBLO and PASO_PUEBLO[a][0] == PASO_PUEBLO[b][0]):
            st.info('Elige dos lugares distintos.'); st.stop()
        ruta = tramos_ruta(a, b)
        n, titulo, cuerpo = ventana(res, ruta)
        st.html(f'<div class="na-hero n{n}" style="border:1px solid {HEX[n]}88"><div style="color:{HEX[n]};margin-top:2px">{_svg(ICONO[n], 22, 2, HEX[n])}</div>'
                f'<div><div class="h">{titulo}</div><div class="b">{cuerpo}</div></div></div>')
        st.html('<div class="na-sec">Tramos de tu ruta</div>' + ''.join(
            fila(v.replace('PE-3N ', ''), (lambda m: m[:1].upper() + m[1:])(V.set_index('via').loc[v, 'motivo']), int(NV[v].max()), NV[v].values) for v in ruta))
        st.html(f'<div class="na-card"><div class="na-sec" style="margin-top:0">Toda la ruta · próximas 72 h</div>'
                f'{franja(NV[ruta].max(axis=1).values, True)}{marcas(len(horas))}</div>')
        ch = [f'<span class="na-chip">{_svg(I_NIEVE, 13, 2)} Línea de nieve ~{rh._miles(ln.median())} m</span>' if len(ln) else '',
              f'<span class="na-chip">{_svg(I_RELOJ, 13, 2)} Hasta {rh._texto_hora(res["fin"])}</span>']
        st.html('<div style="display:flex;gap:8px;flex-wrap:wrap">' + ''.join(ch) + '</div>')
    with der:
        mapa(rel, res, ruta=ruta, alto=700, clave='mapa_ruta')

# ══ MAPA VIVO ═══════════════════════════════════════════════════════════════════════════════════════════════════
elif pagina == 'Mapa vivo':
    izq, der = st.columns([3, 8], gap='medium')
    critica = int(((NQ >= 2) * NQ ** 2).sum(axis=1).values.argmax())       # la hora con más quebradas en Alerta (Peligro pesa más)
    def ir_al_pico(): st.session_state['hora'] = critica
    with der:
        c1, c2 = st.columns([1, 1], vertical_alignment='bottom')
        k = c1.select_slider('Hora del pronóstico', options=list(range(len(horas))), value=0, key='hora',
                             format_func=lambda k: f'{cuando(horas[k], REF)} · +{k + 1} h')
        modo = c2.segmented_control('Capa', ['Nivel', 'Lluvia', 'Nieve', 'Línea de nieve'], default='Nivel', key='capa') or 'Nivel'
    nq_t = NQ.iloc[k]; nv_t = NV.iloc[k]
    with izq:
        na = int((nq_t >= 2).sum()); nn = int(nq_t.max())
        st.html(f'<div class="na-hero n{nn}" style="border:1px solid {HEX[nn]}88;margin-top:0">'
                f'<div>{_svg(ICONO[nn], 22, 2, HEX[nn])}</div><div><div class="h">{na} de {len(nq_t)} quebradas</div>'
                f'<div class="b">en Alerta o Peligro {cuando(horas[k], REF)}</div></div></div>')
        st.button(f'Ir al pico · {cuando(horas[critica], REF)}', icon=':material/bolt:', on_click=ir_al_pico, width='stretch')
        st.html('<div class="na-sec">Vías a esa hora</div>' + ''.join(
            f'<div class="na-row" style="padding:9px 12px;align-items:center"><div class="t" style="font-size:13.5px">{v.replace("PE-3N ", "")}</div>'
            f'<div style="color:{HEX[int(nv_t[v])]}">{_svg(ICONO[int(nv_t[v])], 17, 2, HEX[int(nv_t[v])])}</div></div>' for v in NV.columns))
        qs = st.session_state.get('quebrada')
        if qs in NQ.columns:
            r = Q[Q.quebrada == qs].iloc[0]
            st.html(f'<div class="na-card" style="margin-top:6px"><div style="display:flex;justify-content:space-between;gap:8px">'
                    f'<div class="t" style="font-weight:600">{qs}</div>{badge(int(nq_t[qs]))}</div>'
                    f'<div class="na-sub" style="font-size:12.5px">{r.lluvia_liquida_24h_mm:.0f} mm en 24 h (pico {r.pico}) · umbral p90 {r.umbral_amarillo_mm:.0f} mm</div>'
                    f'{franja(NQ[qs].values)}</div>')
            st.button('Ver ficha completa', icon=':material/arrow_forward:', on_click=ir_a_ficha, width='stretch')
        else:
            st.caption('Toca una quebrada en el mapa para ver su ficha.')
    with der:
        mapa(rel, res, modo=modo, t=k, alto=640, clave='mapa_vivo', al_elegir=elegir_quebrada)
        leyenda = {'Nivel': ' · '.join(f'<span style="color:{HEX[n]}">■</span> {NOMBRE[n]}' for n in range(4)),
                   'Lluvia': 'Azul: lluvia líquida de las 24 h que terminan a esa hora (más intenso = más lluvia)',
                   'Nieve': 'Lila: nieve de las 24 h que terminan a esa hora (1 mm de agua ≈ 1 cm de nieve)',
                   'Línea de nieve': f"Blanco: terreno sobre la línea de nieve (~{rh._miles(res['limite_nieve_h'][k]) if np.isfinite(res['limite_nieve_h'][k]) else '—'} m)"}[modo]
        st.html(f'<div class="na-sub" style="font-size:12.5px">{leyenda} · Cuencas y cauce calculados del relieve de 3 km (aproximados)</div>')

# ══ QUEBRADAS ═══════════════════════════════════════════════════════════════════════════════════════════════════
elif pagina == 'Quebradas':
    nombres = list(Q.quebrada)
    actual = st.session_state.get('quebrada', nombres[0])
    izq, der = st.columns([5, 7], gap='large')
    with izq:
        nombre = st.selectbox('Quebrada', nombres, index=nombres.index(actual) if actual in nombres else 0,
                              format_func=lambda q: f"{rh.EMOJI[Q.set_index('quebrada').loc[q, 'nivel']]} {q}")
        st.session_state['quebrada'] = nombre
        r = Q[Q.quebrada == nombre].iloc[0]; n = int(r._n)
        st.html(f'<div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin:6px 0 12px">'
                f'<div style="font-size:22px;font-weight:600">{nombre} · {r.pueblo}</div>{badge(n)}</div>'
                '<div class="na-grid2">'
                f'<div class="na-stat"><div class="v">{r.lluvia_liquida_24h_mm:.0f} mm</div><div class="l">de lluvia en 24 h (pico {r.pico})</div></div>'
                f'<div class="na-stat"><div class="v">{r.pct_liquida if r.pct_liquida is not None else "—"} %</div><div class="l">cae como lluvia (el resto, nieve)</div></div>'
                f'<div class="na-stat"><div class="v">{r.lluvia_previa_3d_mm:.0f} mm</div><div class="l">en los 3 días previos{" · suelo saturado" if r.suelo_saturado else ""}</div></div>'
                f'<div class="na-stat"><div class="v">{r.area_km2} km²</div><div class="l">de cuenca · {r.glaciar_pct} % sobre 4 800 m · Cordillera {r.cordillera}</div></div>'
                '</div>'
                f'<div class="na-card"><div class="na-sec" style="margin-top:0">Umbrales de esta quebrada (lluvia en 24 h)</div>'
                f'<div style="display:flex;gap:8px;flex-wrap:wrap">{badge(1, False)} ≥ {r.umbral_amarillo_mm:.0f} mm &nbsp; '
                f'{badge(2, False)} ≥ {res["series"][nombre].p97.iloc[0]:.0f} mm &nbsp; {badge(3, False)} ≥ {r.umbral_rojo_mm:.0f} mm</div>'
                f'<div class="na-sub" style="font-size:12px;margin-top:8px">Percentiles 90, 97 y 99 de la temporada de lluvias pasada '
                f'(dic 2025 – mar 2026) en esta misma cuenca. Con suelo saturado, la alerta sube un nivel.</div></div>')
        nivel_c, motivos = confianza(r)
        st.html(f'<div class="na-card" style="border-color:#5A4A1A;background:rgba(230,190,0,.06)"><div style="display:flex;gap:10px">'
                f'<div style="color:#F2D04B">{_svg(I_INFO, 18, 2, "#F2D04B")}</div><div><div style="font-weight:600">Confianza {nivel_c}</div>'
                f'<div class="na-sub" style="font-size:12.5px">{"; ".join(m[0].upper() + m[1:] if i == 0 else m for i, m in enumerate(motivos))}.</div></div></div></div>')
    with der:
        s = res['series'][nombre]; x = alt.X('hora:T', title=None, axis=EJE_HORA)
        ahora = pd.DataFrame({'hora': [REF], 't': ['ahora']})
        area = alt.Chart(s).mark_area(line={'color': '#5FD4C4', 'strokeWidth': 2}, color='#2BB3A3', opacity=0.22).encode(
            x=x, y=alt.Y('acumulado_24h_mm:Q', title='Lluvia líquida en 24 h (mm)'), tooltip=[alt.Tooltip('hora:T', format='%a %d %H:00'), alt.Tooltip('acumulado_24h_mm:Q', format='.1f')])
        um = pd.DataFrame({'mm': [s.p90.iloc[0], s.p97.iloc[0], s.p99.iloc[0]], 'u': ['p90 · Atención', 'p97 · Alerta', 'p99 · Peligro']})
        reglas = alt.Chart(um).mark_rule(strokeDash=[5, 4], strokeWidth=1.6).encode(y='mm:Q', color=alt.Color('u:N', title=None, scale=alt.Scale(
            domain=list(um.u), range=HEX[1:])))
        texto = alt.Chart(um).mark_text(align='left', dx=4, dy=-6, fontSize=11).encode(y='mm:Q', x=alt.value(4), text='u:N', color=alt.Color('u:N', legend=None, scale=alt.Scale(domain=list(um.u), range=HEX[1:])))
        regla_ahora = alt.Chart(ahora).mark_rule(color='#C9D4E3', strokeWidth=1.2, strokeDash=[2, 3]).encode(x='hora:T')
        st.html('<div class="na-sec" style="margin-top:4px">Lluvia acumulada en 24 h · a la izquierda de la línea punteada, los 3 días previos</div>')
        st.altair_chart(grafico(area + reglas + texto + regla_ahora, 290), width='stretch')
        barras = s.melt(['hora'], ['lluvia_liquida_mm', 'nieve_mm'], 'tipo', 'mm').replace({'lluvia_liquida_mm': 'Lluvia', 'nieve_mm': 'Nieve'})
        st.html('<div class="na-sec">Precipitación por hora</div>')
        st.altair_chart(grafico(alt.Chart(barras).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            x=x, y=alt.Y('mm:Q', title='mm por hora', stack=True),
            color=alt.Color('tipo:N', title=None, scale=alt.Scale(domain=['Lluvia', 'Nieve'], range=['#4C8DFF', '#B48CFF']))) + regla_ahora, 170), width='stretch')
        st.html('<div class="na-sec">Nivel hora por hora · próximas 72 h</div>' + franja(NQ[nombre].values, True) + marcas(len(horas)))
    st.html('<div class="na-sec">Todas las quebradas · ordenadas por riesgo</div>')
    st.html(tabla(Q.head(12).assign(nv=Q._n.map(badge), ll=Q.lluvia_liquida_24h_mm.map(mm), u=Q.umbral_amarillo_mm.map(mm),
                                     pl=Q.pct_liquida.map(lambda p: '—' if p is None or pd.isna(p) else f'{p:.0f} %'))[
        ['quebrada', 'nv', 'll', 'u', 'pl', 'pico', 'pueblo']], ['Quebrada', 'Nivel', 'Lluvia 24 h', 'Umbral p90', 'Como lluvia', 'Pico', 'Cerca de']))

# ══ TURISMO ═════════════════════════════════════════════════════════════════════════════════════════════════════
elif pagina == 'Turismo':
    c = st.columns(2, gap='medium')
    sil = _svg('<path d="M0 22 L7 9 L11 15 L16 5 L24 22 Z" fill="currentColor" stroke="none"/>', 190, 0, '#C9D4E3')
    for col, (nombre, ph) in zip(c, res['pasos_horario'].items()):
        v = V.set_index('via').loc[nombre]; n = NIV[v.nivel]
        col.html(f'<div class="na-card na-paso" style="padding:20px 22px"><div class="sil">{sil}</div>'
                 f'<div style="display:flex;justify-content:space-between;gap:10px;align-items:flex-start"><div>'
                 f'<div style="font-size:19px;font-weight:600">{nombre}</div><div class="na-sub">hasta {rh._miles(v.alt_max)} m (relieve de 3 km) · {v.motivo}</div></div>{badge(n)}</div>'
                 '<div class="na-grid2" style="grid-template-columns:1fr 1fr 1fr;margin-top:16px">'
                 f'<div class="na-stat"><div class="l">{_svg(I_NIEVE, 13, 2)} Nieve en 24 h</div><div class="v">{v.nieve_cm:.0f} cm</div></div>'
                 f'<div class="na-stat"><div class="l">{_svg(I_NIEBLA, 13, 2)} Neblina</div><div class="v">{v.neblina_h} h</div><div class="l">de las próximas 72 h</div></div>'
                 f'<div class="na-stat"><div class="l">{_svg(I_RELOJ, 13, 2)} Mejor hora para subir</div><div style="font-size:14.5px;font-weight:600;margin-top:4px">{mejor_hora(ph, REF)}</div></div>'
                 f'</div>{franja(ph.nivel.values, True)}{marcas(len(ph))}</div>')
    lim = res['limite_nieve'].dropna(); lim = lim[lim.hora >= REF - timedelta(days=1)]
    pasos_alt = pd.DataFrame({'m': [int(V.set_index('via').loc[p, 'alt_max']) for p in rh.PASOS], 'paso': [p.split(' – ')[1] for p in rh.PASOS]})
    linea = alt.Chart(lim).mark_line(color='#B48CFF', strokeWidth=2.2).encode(x=alt.X('hora:T', title=None, axis=EJE_HORA),
                                                                               y=alt.Y('limite_m:Q', title='Línea de nieve (m)', scale=alt.Scale(zero=False)))
    pas = alt.Chart(pasos_alt).mark_rule(strokeDash=[5, 4], color='#5FD4C4').encode(y='m:Q')
    pasos_alt['txt'] = pasos_alt.paso + ' ' + pasos_alt.m.map(rh._miles) + ' m'
    pas_t = (alt.Chart(pasos_alt.iloc[[0]]).mark_text(align='left', dx=4, dy=-7, color='#5FD4C4', fontSize=11).encode(y='m:Q', x=alt.value(4), text='txt:N')
             + alt.Chart(pasos_alt.iloc[[1]]).mark_text(align='right', dx=-4, dy=-7, color='#5FD4C4', fontSize=11).encode(
                 y='m:Q', x=alt.datum(lim.hora.max()), text='txt:N'))
    st.html('<div class="na-sec">Línea de nieve · si baja de la altura del paso, cae nieve sobre la vía</div>')
    st.altair_chart(grafico(linea + pas + pas_t, 240), width='stretch')
    st.caption('Mejor hora: primera ventana de 4 h de día sin neblina (humedad < 95 %), sin nevada y sin alerta por quebradas.')

# ══ MUNICIPIO ═══════════════════════════════════════════════════════════════════════════════════════════════════
elif pagina == 'Municipio':
    distritos = ['Todos'] + [p for p in rh.PUEBLOS if p in set(Q.pueblo)]
    c1, c2 = st.columns([2, 5], vertical_alignment='bottom')
    dist = c1.selectbox('Distrito', distritos, index=distritos.index('Huaraz') if 'Huaraz' in distritos else 0, key='distrito')
    pueblo = None if dist == 'Todos' else dist
    Qd = Q if pueblo is None else Q[Q.pueblo == pueblo]
    c2.download_button('Descargar boletín PDF', boletin_pdf(res, pueblo, rh._texto_hora(res['ahora'])),
                       file_name=f"boletin_nan_alerta_{(pueblo or 'callejon').lower()}_{res['ahora']}.pdf", mime='application/pdf',
                       icon=':material/download:')
    fila_kpis(Qd, 'Quebradas del distrito en Alerta o Peligro')
    st.html(tabla(Qd.assign(nv=Qd._n.map(badge), ll=Qd.lluvia_liquida_24h_mm.map(mm), u=Qd.apply(lambda r: f'{r.umbral_amarillo_mm:.0f} / {r.umbral_rojo_mm:.0f} mm', axis=1),
                            pv=Qd.lluvia_previa_3d_mm.map(mm), sat=Qd.suelo_saturado.map(lambda b: 'Saturado' if b else 'Normal'),
                            pl=Qd.pct_liquida.map(lambda p: '—' if p is None or pd.isna(p) else f'{p:.0f} %'),
                            fr=[franja(NQ[q].values) for q in Qd.quebrada])[
        ['quebrada', 'nv', 'll', 'u', 'pl', 'pv', 'sat', 'pico', 'fr']],
        ['Quebrada', 'Nivel', 'Lluvia 24 h', 'Umbral p90 / p99', 'Como lluvia', '3 días previos', 'Suelo', 'Pico', 'Próximas 72 h']))
    bt = APP / 'backtest_eventos.csv'
    if bt.exists():
        B = pd.read_csv(bt)
        st.html('<div class="na-sec">Validación con eventos pasados · boletín de las 7 a. m. del día anterior</div>')
        st.html(tabla(B.assign(nv=B.nivel_quebradas_cerca.map(lambda n: badge(NIV[n], False)),
                               ll=B.apply(lambda r: f'{r.lluvia_liquida_24h_mm:.0f} mm (p90 {r.p90_mm:.0f})', axis=1),
                               qa=B.apply(lambda r: f'{r.quebradas_en_alerta_todo_el_valle} de {r.de}', axis=1))[
            ['evento', 'lugar', 'nv', 'll', 'qa', 'fuente']], ['Fecha', 'Evento', 'Nivel cerca', 'Lluvia pronosticada', 'Quebradas en alerta', 'Fuente']))
        st.caption('Acierta en lluvias largas y no da falsas alarmas en temporada seca; no ve tormentas convectivas (granizo de nov 2026). '
                   'Fechas tomadas de notas de prensa: hay que confirmarlas. Los reportes de la pestaña Reportar sirven para calibrar los umbrales.')

# ══ WHATSAPP ════════════════════════════════════════════════════════════════════════════════════════════════════
elif pagina == 'WhatsApp':
    izq, der = st.columns([5, 6], gap='large')
    with izq:
        perfiles = {'Transportista': 'transportista', 'Municipio / Defensa Civil': 'municipio', 'Operador turístico': 'turismo', 'Todos': 'todos'}
        p = st.radio('¿Para quién es el mensaje?', list(perfiles), horizontal=True, key='perfil')
        pueblo = None
        if perfiles[p] == 'municipio':
            dw = st.selectbox('Distrito', ['Todos'] + [x for x in rh.PUEBLOS if x in set(Q.pueblo)], key='distrito_wa')
            pueblo = None if dw == 'Todos' else dw
        msg = rh.texto_whatsapp(res, perfil=perfiles[p], pueblo=pueblo)
        st.html('<div class="na-card"><div style="font-weight:600;margin-bottom:6px">Un mensaje corto, solo texto</div>'
                '<div class="na-sub" style="font-size:13px;line-height:1.6">Llega aunque haya poca señal en la ruta. '
                'Cada perfil ve primero lo suyo: el transportista, las vías; el municipio, sus quebradas; el operador turístico, los pasos de montaña.</div></div>')
        st.link_button('Enviar por WhatsApp', 'https://wa.me/?text=' + urllib.parse.quote(msg), icon=':material/send:', type='primary', width='stretch')
        with st.expander('Copiar el texto'):
            st.code(msg, language=None, wrap_lines=True)
        st.caption('Siguiente fase: suscripción por ruta o distrito con avisos solo cuando cambia el nivel (requiere la API de WhatsApp Business).')
    with der:
        st.html(f'<div class="na-phone"><div class="barra"><div class="av">{_svg(I_TRI, 18, 2.2, "#06231F")}</div><div>'
                f'<div style="font-weight:600;font-size:14px;color:#E9EDEF">Ñan Alerta</div><div style="font-size:11.5px;color:#8696A0">boletín automático</div></div></div>'
                f'<div class="na-bubble">{a_html_whatsapp(msg)}<div class="hr">{REF:%H:%M}</div></div></div>')

# ══ REPORTAR ════════════════════════════════════════════════════════════════════════════════════════════════════
elif pagina == 'Reportar':
    izq, der = st.columns([5, 6], gap='large')
    with izq:
        st.html('<div class="na-card"><div style="font-weight:600;font-size:16px">Reportar un huaico o una vía bloqueada</div>'
                '<div class="na-sub" style="font-size:13px;line-height:1.6">Cada reporte se guarda con el nivel que mostraba la app en ese momento. '
                'Con varios reportes se pueden ajustar los umbrales de cada quebrada. No pedimos nombre ni teléfono.</div></div>')
        with st.form('reporte', clear_on_submit=True, border=False):
            tipo = st.radio('Tipo', ['Huaico', 'Derrumbe', 'Vía bloqueada', 'Desborde'], horizontal=True)
            lugar = st.selectbox('Dónde', list(Q.sort_values('_k').quebrada) + [f'Pueblo: {p}' for p in rh.PUEBLOS])
            c1, c2 = st.columns(2)
            dia = c1.date_input('Día', value=REF.date()); hora = c2.time_input('Hora (Perú)', value=time(REF.hour, 0))
            foto = st.file_uploader('Foto (opcional)', type=['jpg', 'jpeg', 'png'])
            nota = st.text_area('Qué pasó (opcional)', max_chars=400, placeholder='Ej.: el huaico cruzó la vía a la altura del km 12')
            enviado = st.form_submit_button('Enviar reporte', type='primary', icon=':material/flag:', width='stretch')
        if enviado:
            REPORTES.mkdir(exist_ok=True)
            marca = datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S'); archivo = ''
            if foto is not None:
                archivo = f'{marca}{Path(foto.name).suffix.lower()}'; (REPORTES / archivo).write_bytes(foto.getvalue())
            qn = lugar if lugar in set(Q.quebrada) else None
            fila_r = dict(registrado_utc=marca, tipo=tipo, lugar=lugar, fecha_hora_peru=f'{dia} {hora:%H:%M}', nota=nota.strip(), foto=archivo,
                          boletin=res['ahora'], nivel_app=Q.set_index('quebrada').loc[qn, 'nivel'] if qn else '')
            f = REPORTES / 'reportes.csv'
            pd.DataFrame([fila_r]).to_csv(f, mode='a', header=not f.exists(), index=False)
            st.success('Gracias, tu reporte ayuda a calibrar las alertas.', icon=':material/check_circle:')
    with der:
        f = REPORTES / 'reportes.csv'
        st.html('<div class="na-sec" style="margin-top:0">Reportes recibidos</div>')
        if f.exists():
            R = pd.read_csv(f).fillna('').iloc[::-1]
            st.html(tabla(R.assign(nv=R.nivel_app.map(lambda n: badge(NIV[n], False) if n in NIV else '—'))[
                ['fecha_hora_peru', 'tipo', 'lugar', 'nv', 'nota']], ['Cuándo', 'Tipo', 'Dónde', 'Nivel que mostraba la app', 'Nota']))
        else:
            st.html('<div class="na-card na-sub">Todavía no hay reportes en este equipo.</div>')
        st.caption('Prototipo: los reportes se guardan en este equipo (app/reportes/). En producción irían a una base de datos compartida.')

# ── pie ──────────────────────────────────────────────────────────────────────────────────────────────────────────
if pagina in ('Mi ruta', 'Mapa vivo', 'Turismo'):
    st.html('<div style="height:6px"></div>'); fila_kpis()
with st.expander('¿Cómo funciona y qué tan confiable es?'):
    st.markdown("""
**El problema.** En temporada de lluvias (dic–mar) los huaicos cortan la carretera Huaraz – Caraz y los accesos a
Llanganuco y Chacas. Las quebradas que bajan de la Cordillera Blanca responden en horas.

**Por qué importa la escala de 3 km.** La misma tormenta puede caer como **nieve** en la parte alta de la cuenca (se
queda ahí) o como **lluvia** (baja de inmediato). Lo decide la temperatura en cada punto, y en estas montañas cambia
~6 °C por cada 1 000 m. El GFS de 27 km promedia valles y cumbres; nuestro modelo da la temperatura cada 3 km.

**Cómo se calcula.**
1. GFS de hoy (Open-Meteo) → nuestro modelo (0.6 × modelo del equipo + 0.4 × PucpPandaPrime, 36 redes; 0.50661 en Kaggle)
   → temperatura, humedad y viento a 3 km.
2. Lluvia del GFS (27 km, solo interpolada: **nuestro modelo no mejora la lluvia**) × fracción líquida según nuestra
   temperatura (todo nieve ≤ 0 °C, todo lluvia ≥ 2 °C).
3. Cuencas y cauce del río Santa calculados del relieve de 3 km (34 quebradas de ≥ 45 km²).
4. Para cada hora, la lluvia líquida media de cada cuenca en las 24 h previas se compara con la temporada de lluvias
   pasada de esa misma quebrada (GFS, dic 2025 – mar 2026): Atención ≥ p90, Alerta ≥ p97, Peligro ≥ p99. Con los 3 días
   previos muy lluviosos (suelo saturado), sube un nivel.
5. Cada tramo de la PE-3N toma el peor nivel de las quebradas que lo cruzan; en los pasos de montaña se suma la nieve
   sobre la vía (1 mm de agua ≈ 1 cm de nieve) y la neblina (humedad ≥ 95 %).

**Errores del modelo de 3 km** (validación 16–30 jun 2024): humedad ± 8 %, temperatura ± 0.8 °C, viento ± 1.5 m/s.

**Limitaciones.** Los umbrales son iniciales y hay que calibrarlos con huaicos reales (fecha y lugar). Los nombres de
las quebradas se asignan por cercanía en una grilla de 3 km. No reemplaza los avisos de SENAMHI ni de INDECI.
""")
st.html('<div class="na-foot">GFS + modelo PUCPandas de 3 km · Prototipo: no reemplaza los avisos de SENAMHI ni de INDECI<span class="largo"> · </span>'
        '<span class="largo">Para transportistas, municipios, Defensa Civil y operadores turísticos · Áncash, Perú</span></div>')
