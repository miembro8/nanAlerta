"""
Exporta el pronóstico de Ñan Alerta a JSON para la versión web estática (web/index.html, Cloudflare Pages).

    python web/exportar_pronostico.py                    # GFS de hoy → modelo de 3 km → web/datos/hoy.json
    python web/exportar_pronostico.py --fecha 2026-03-15 # boletín de las 7 a. m. de una fecha pasada
    python web/exportar_pronostico.py --desde-cache      # reutiliza app/cache/ultimo_pronostico.npz (lo guarda la app)
    npx wrangler pages deploy web --project-name nanalerta

El modelo corre aquí, en Python (Cloudflare Pages solo sirve archivos): la web lee los JSON que deja este script.
"""
import argparse
import base64
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

WEB = Path(__file__).resolve().parent
RAIZ = WEB.parent
sys.path.insert(0, str(RAIZ / 'app'))
import riesgo_huaicos as rh  # noqa: E402

DATOS = WEB / 'datos'


def _r(x, d=1):
    return [None if not np.isfinite(v) else round(float(v), d) for v in np.asarray(x, float)]


def _u8(campo, paso):
    """Campo (horas, 70, 35) en mm → bytes cuantizados (paso mm) en base64, para que el JSON sea liviano."""
    q = np.clip(np.round(np.asarray(campo) / paso), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode()


def relieve_png(rel):
    """Relieve sombreado del DEM de 3 km (suavizado) para el fondo del mapa."""
    from matplotlib.image import imsave
    from scipy.ndimage import zoom
    f = 8; z = zoom(rel.dem.astype(float), f, order=3) * 2.5
    if rel.lat[0] < rel.lat[-1]: z = z[::-1]
    gy, gx = np.gradient(z, 3000.0 / f)
    pend = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(40)
    hs = np.clip(np.sin(alt) * np.cos(pend) + np.cos(alt) * np.sin(pend) * np.cos(az - asp), 0, 1)
    rgba = np.zeros(z.shape + (4,)); rgba[..., :3] = (0.25 + 0.75 * hs)[..., None] * np.array([0.78, 0.84, 0.92])
    rgba[..., 3] = 0.22 + 0.33 * (1 - hs)
    imsave(DATOS / 'relieve.png', rgba)


def pronostico(args):
    from modelo_final import ModeloFinal
    from datos_gfs import descargar
    static = RAIZ / 'data' / 'static.npz'
    pesos = RAIZ / 'models' if (RAIZ / 'models' / 'prime' / 'configs.json').exists() else RAIZ / 'modelo_final.pt'
    modelo = ModeloFinal(pesos, static=static if static.exists() else None)
    if args.desde_cache:
        d = np.load(RAIZ / 'app' / 'cache' / 'ultimo_pronostico.npz')
        return modelo, d['Y'], d['L3'], d['times'], int(d['i'])
    if args.fecha:
        f = date.fromisoformat(args.fecha)
        X, lluvia, times = descargar(desde=str(f - timedelta(days=3)), hasta=str(f + timedelta(days=3)))
        ahora = f'{f:%Y%m%d}12'
    else:
        X, lluvia, times = descargar(horas_adelante=72, dias_atras=3)
        ahora = f"{datetime.now(timezone.utc):%Y%m%d%H}"
    print('corriendo el modelo de 3 km…', flush=True)
    Y = modelo.predecir(X, times); L3 = modelo.a_3km(lluvia)
    return modelo, Y, L3, times, int(np.clip(np.searchsorted(times, ahora), 0, len(times) - 1))


def exportar(rel, res, times, etiqueta):
    Q, V, NQ, NV = res['quebradas'], res['vias'], res['niveles_q'], res['niveles_vias']
    W = rel.W
    quebradas = []
    for q in rel.quebradas:
        r = Q[Q.quebrada == q['nombre']].iloc[0]; s = res['series'][q['nombre']]
        quebradas.append(dict(
            nombre=q['nombre'], nivel=int(r._n), ll24=float(r.lluvia_liquida_24h_mm), p90=round(float(s.p90.iloc[0]), 1),
            p97=round(float(s.p97.iloc[0]), 1), p99=round(float(s.p99.iloc[0]), 1), pico=r.pico,
            pct_liq=None if r.pct_liquida is None or pd.isna(r.pct_liquida) else int(r.pct_liquida),
            previa=float(r.lluvia_previa_3d_mm), saturado=bool(r.suelo_saturado), area=int(r.area_km2), glaciar=int(r.glaciar_pct),
            cordillera=r.cordillera, pendiente=float(r.pendiente_grados), pueblo=r.pueblo, k=int(r._k),
            pixeles=[int(i * W + j) for i, j in np.argwhere(q['mascara'])],
            niveles=[int(v) for v in NQ[q['nombre']].values],
            serie=dict(acum=_r(s.acumulado_24h_mm), liq=_r(s.lluvia_liquida_mm, 2), nieve=_r(s.nieve_mm, 2))))
    vias = []
    for t in rel.tramos:
        nombre = f"PE-3N {t['nombre']}"
        vias.append(dict(nombre=nombre, path=[[round(float(rel.lon[j]), 4), round(float(rel.lat[i]), 4)] for i, j in rel.cauce[t['k0']:t['k1'] + 1]]))
    for nombre, pts in rh.PASOS.items():
        vias.append(dict(nombre=nombre, path=[[lo, la] for la, lo in pts]))
    for v in vias:
        r = V[V.via == v['nombre']].iloc[0]
        v.update(tipo=r.tipo, nivel=rh.NIVELES.index(r.nivel), motivo=r.motivo, nieve_cm=float(r.nieve_cm), neblina_h=int(r.neblina_h),
                 alt_max=int(r.alt_max), niveles=[int(x) for x in NV[v['nombre']].values])
    pasos = {n: dict(nieve_24h=_r(p.nieve_24h_cm), nieve_h=_r(p.nieve_mm_h, 2), neblina=[int(x) for x in p.neblina], nivel=[int(x) for x in p.nivel])
             for n, p in res['pasos_horario'].items()}
    perfiles = {p: rh.texto_whatsapp(res, perfil=p) for p in ('todos', 'transportista', 'turismo')}
    perfiles.update({f'municipio:{p}': rh.texto_whatsapp(res, perfil='municipio', pueblo=p) for p in sorted(set(Q.pueblo))})
    perfiles['municipio:'] = rh.texto_whatsapp(res, perfil='municipio')
    lim = res['limite_nieve']
    return dict(
        etiqueta=etiqueta, ahora=str(res['ahora']), ahora_txt=rh._texto_hora(res['ahora']), fin_txt=rh._texto_hora(res['fin']),
        ref=f"{rh.hora_peru(res['ahora']):%Y-%m-%dT%H:00}", generado_utc=f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ}",
        horas=[f'{h:%Y-%m-%dT%H:00}' for h in res['horas']],
        horas_serie=[f'{h:%Y-%m-%dT%H:00}' for h in res['series'][rel.quebradas[0]['nombre']].hora],
        quebradas=quebradas, vias=vias, pasos=pasos, whatsapp=perfiles,
        limite=dict(horas=[f'{h:%Y-%m-%dT%H:00}' for h in lim.hora], m=_r(lim.limite_m, 0)), limite_h=_r(res['limite_nieve_h'], 0),
        campos=dict(paso=0.2, liq24=_u8(res['liquida_24h_h'], 0.2), nieve24=_u8(res['nieve_24h_h'], 0.2)))


def geografia(rel):
    dla, dlo = abs(float(np.diff(rel.lat).mean())), abs(float(np.diff(rel.lon).mean()))
    return dict(H=rel.H, W=rel.W, lat=_r(rel.lat, 4), lon=_r(rel.lon, 4), dlat=round(dla, 5), dlon=round(dlo, 5),
                dem=[int(v) for v in rel.dem.ravel()],
                caja=[float(rel.lon.min()) - dlo / 2, float(rel.lat.min()) - dla / 2, float(rel.lon.max()) + dlo / 2, float(rel.lat.max()) + dla / 2],
                rio=[[round(float(rel.lon[j]), 4), round(float(rel.lat[i]), 4)] for i, j in rel.cauce],
                pueblos=[dict(nombre=n, lat=la, lon=lo) for n, (la, lo) in rh.PUEBLOS.items()],
                tramos=rh.TRAMOS, pasos_pueblo={'Yanama': ['Yungay', 'Yungay – Llanganuco – Yanama'], 'Chacas': ['Carhuaz', 'Carhuaz – Punta Olímpica – Chacas']})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fecha'); ap.add_argument('--desde-cache', action='store_true')
    args = ap.parse_args()
    DATOS.mkdir(exist_ok=True)
    modelo, Y, L3, times, i = pronostico(args)
    rel = rh.Relieve(modelo.static)
    res = rh.evaluar(rel, Y, L3, times, i)
    nombre = f'{args.fecha}.json' if args.fecha else 'hoy.json'
    etiqueta = f'Caso {date.fromisoformat(args.fecha):%d/%m/%Y}' if args.fecha else 'Hoy'
    (DATOS / nombre).write_text(json.dumps(exportar(rel, res, times, etiqueta), ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    (DATOS / 'geografia.json').write_text(json.dumps(geografia(rel), ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    if not (DATOS / 'relieve.png').exists(): relieve_png(rel)
    bt = RAIZ / 'app' / 'backtest_eventos.csv'
    if bt.exists(): pd.read_csv(bt).to_json(DATOS / 'backtest.json', orient='records', force_ascii=False)
    indice = DATOS / 'indice.json'
    I = json.loads(indice.read_text(encoding='utf-8')) if indice.exists() else []
    I = [x for x in I if x['archivo'] != nombre] + [dict(archivo=nombre, etiqueta=etiqueta, ahora_txt=rh._texto_hora(res['ahora']))]
    I.sort(key=lambda x: (x['archivo'] != 'hoy.json', x['archivo']))
    indice.write_text(json.dumps(I, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f"listo: web/datos/{nombre} ({(DATOS / nombre).stat().st_size / 1e6:.1f} MB) · boletín {rh._texto_hora(res['ahora'])}")
