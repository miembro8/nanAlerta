"""
Alerta de huaicos y vías · Callejón de Huaylas (Áncash).

Convierte el pronóstico de 3 km de nuestro modelo (T, RH, viento) + la lluvia del GFS en un semáforo por quebrada y por
tramo de carretera para las próximas 72 horas.

Idea central: en la Cordillera Blanca la misma tormenta puede caer como NIEVE (se queda en la montaña) o como LLUVIA
(baja de inmediato por la quebrada). Lo decide la temperatura en cada punto de la cuenca, y eso es justo lo que el GFS
de 27 km no ve y nuestro modelo de 3 km sí: la línea de nieve sube y baja cientos de metros entre un día y otro.

Pasos:
  1. Relieve (static.npz, 3 km): direcciones de flujo (D8), cauce del río Santa, quebradas que le llegan y sus cuencas.
  2. Lluvia líquida = lluvia GFS (27 km, interpolada) × fracción líquida según la T de 3 km de nuestro modelo
     (todo nieve con T ≤ 0 °C, todo lluvia con T ≥ 2 °C, lineal entre ambas).
  3. Por quebrada: lluvia líquida media de la cuenca acumulada en 24 h (máximo de las próximas 72 h), comparada con los
     percentiles de esa misma cuenca en la temporada de lluvias pasada (GFS, dic 2025 – mar 2026; ver
     preparar_umbrales.py): amarillo ≥ p90, naranja ≥ p97, rojo ≥ p99. Si los 3 días previos ya fueron muy lluviosos
     (≥ p90 de 72 h: suelo saturado), una alerta sube un nivel.
  4. Por tramo de vía: el peor nivel de las quebradas que cruzan el tramo; en los pasos de montaña (Llanganuco,
     Punta Olímpica) además nieve sobre la vía y neblina (RH ≥ 95 %).

Los umbrales son iniciales (prototipo): se deben calibrar con eventos reales y no reemplazan los avisos oficiales de
SENAMHI ni de INDECI.
"""
import heapq
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

NIVELES = ['verde', 'amarillo', 'naranja', 'rojo']
EMOJI = {'verde': '🟢', 'amarillo': '🟡', 'naranja': '🟠', 'rojo': '🔴'}
COLOR = {'verde': (46, 160, 67), 'amarillo': (230, 190, 0), 'naranja': (240, 120, 20), 'rojo': (210, 30, 30)}
UMBRALES = Path(__file__).resolve().parent / 'umbrales_quebradas.csv'   # p90 / p97 / p99 de 24 h y p90 de 72 h por quebrada
UMBRAL_24H = (20.0, 26.0, 30.0)       # si falta el archivo: valores típicos de la tabla (mm en 24 h)
UMBRAL_PREVIA = 50.0                  # mm en 3 días: suelo saturado
UMBRAL_NIEVE_CM = (1.0, 5.0, 15.0)    # nieve nueva sobre la vía en 24 h → amarillo, naranja, rojo
AREA_MIN_KM2 = 45                     # quebradas de al menos 5 píxeles de 3 km
T_NIEVE, T_LLUVIA = 0.0, 2.0          # °C: partición nieve / lluvia

PUEBLOS = {'Conococha': (-10.12, -77.28), 'Cátac': (-9.80, -77.43), 'Recuay': (-9.72, -77.45), 'Huaraz': (-9.53, -77.53),
           'Marcará': (-9.32, -77.60), 'Carhuaz': (-9.28, -77.646), 'Mancos': (-9.19, -77.71), 'Yungay': (-9.139, -77.744),
           'Caraz': (-9.048, -77.81), 'Huallanca': (-8.82, -77.865), 'Yanama': (-9.02, -77.47), 'Chacas': (-9.162, -77.367)}
# Quebradas conocidas: se asigna el nombre a la cuenca del relieve de 3 km más cercana a su desembocadura (aproximado)
CONOCIDAS = {'Quilcay': (-9.51, -77.51), 'Marcará (Honda)': (-9.37, -77.57), 'Ranrahirca (Huascarán)': (-9.16, -77.70),
             'Llanganuco': (-9.13, -77.70), 'Parón': (-9.08, -77.76), 'Santa Cruz': (-8.94, -77.81),
             'Quitaracsa': (-8.78, -77.84), 'Pachacoto': (-9.89, -77.38)}
# Carretera principal (PE-3N por el fondo del valle) en tramos entre pueblos
TRAMOS = ['Conococha', 'Cátac', 'Recuay', 'Huaraz', 'Carhuaz', 'Yungay', 'Caraz', 'Huallanca']
# Pasos de montaña (trazo aproximado por puntos)
PASOS = {'Yungay – Llanganuco – Yanama': [(-9.139, -77.744), (-9.07, -77.65), (-9.05, -77.59), (-9.02, -77.47)],
         'Carhuaz – Punta Olímpica – Chacas': [(-9.282, -77.646), (-9.23, -77.60), (-9.17, -77.54), (-9.14, -77.46), (-9.162, -77.367)]}
_VEC = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def hora_peru(t_utc):
    return datetime.strptime(str(t_utc), '%Y%m%d%H') - timedelta(hours=5)


def _texto_hora(t_utc):
    d = hora_peru(t_utc); dias = ['lun', 'mar', 'mié', 'jue', 'vie', 'sáb', 'dom']
    return f"{dias[d.weekday()]} {d:%d/%m} {d:%H}:00"


class Relieve:
    """Hidrología del relieve de 3 km: cauce del Santa, quebradas y cuencas (se calcula una vez)."""

    def __init__(s, static):
        s.dem = np.asarray(static['dem'], float); s.lat = np.asarray(static['wrf_lats']); s.lon = np.asarray(static['wrf_lons'])
        H, W = s.H, s.W = s.dem.shape
        F = s._rellenar(s.dem)
        s.abajo = -np.ones((H, W, 2), int)
        for i in range(H):
            for j in range(W):
                mejor, dest = 0.0, None
                for di, dj in _VEC:
                    a, b = i + di, j + dj
                    if 0 <= a < H and 0 <= b < W:
                        pend = (F[i, j] - F[a, b]) / np.hypot(di, dj)
                        if pend > mejor: mejor, dest = pend, (a, b)
                if dest: s.abajo[i, j] = dest
        # cauce del Santa: desde la laguna de Conococha hasta Huallanca
        i, j = s.pixel(*PUEBLOS['Conococha']); s.cauce = [(i, j)]; fin = s.pixel(*PUEBLOS['Huallanca'])
        while (i, j) != fin and s.abajo[i, j][0] >= 0:
            i, j = map(int, s.abajo[i, j]); s.cauce.append((i, j))
        s.k_cauce = {p: k for k, p in enumerate(s.cauce)}
        # cada píxel → la quebrada (último píxel antes de llegar al cauce) a la que drena
        boca = np.full((H, W), -1)
        bocas = []
        for i in range(H):
            for j in range(W):
                camino, p = [], (i, j)
                while p not in s.k_cauce and s.abajo[p][0] >= 0:
                    camino.append(p); p = tuple(map(int, s.abajo[p]))
                if p in s.k_cauce and camino:
                    b = camino[-1]
                    if b not in bocas: bocas.append(b)
                    boca[i, j] = bocas.index(b)
        gy, gx = np.gradient(s.dem, 3000.0); pend = np.degrees(np.arctan(np.hypot(gy, gx)))
        filas = []
        for n, b in enumerate(bocas):
            m = boca == n; area = 9 * m.sum()
            if area < AREA_MIN_KM2: continue
            k = s.k_cauce[tuple(map(int, s.abajo[b]))]; cj = np.argwhere(m)[:, 1].mean()
            lado = 'E' if cj > s.cauce[k][1] else 'O'
            filas.append(dict(boca=b, k=k, mascara=m, area_km2=int(area), lado=lado,
                              cordillera='Blanca' if lado == 'E' else 'Negra', alt_max=int(s.dem[m].max()),
                              glaciar_pct=int(round(100 * (s.dem[m] > 4800).mean())), pendiente=round(float(pend[m].mean()), 1),
                              lat=float(s.lat[b[0]]), lon=float(s.lon[b[1]])))
        # nombres: conocidas (por cercanía, lado E) y el resto por el pueblo más cercano
        libres = list(range(len(filas)))
        for nombre, (la, lo) in CONOCIDAS.items():
            d = [(np.hypot((filas[q]['lat'] - la) / 0.027, (filas[q]['lon'] - lo) / 0.027) - filas[q]['area_km2'] / 1000, q)
                 for q in libres if filas[q]['lado'] == 'E']
            dist, q = min(d)
            if dist < 2.5: filas[q]['nombre'] = f'Qda. {nombre}'; libres.remove(q)
        for f in filas:
            pueblo = min(PUEBLOS, key=lambda p: np.hypot(PUEBLOS[p][0] - f['lat'], PUEBLOS[p][1] - f['lon']))
            f['pueblo'] = pueblo
            f.setdefault('nombre', f"Qda. {'este' if f['lado'] == 'E' else 'oeste'} · {pueblo}")
        nombres = pd.Series([f['nombre'] for f in filas])
        for nombre in nombres[nombres.duplicated(keep=False)].unique():          # repetidos: numerar de sur a norte
            for c, f in enumerate(sorted([f for f in filas if f['nombre'] == nombre], key=lambda f: f['k'])):
                f['nombre'] = f'{nombre} ({c + 1})'
        s.quebradas = sorted(filas, key=lambda f: f['k'])
        # tramos de la carretera principal
        kp = [s.k_cauce.get(s.pixel(*PUEBLOS[p]), None) for p in TRAMOS]
        kp = [k if k is not None else min(s.k_cauce.values(), key=lambda kk: np.hypot(*np.subtract(s.cauce[kk], s.pixel(*PUEBLOS[p]))))
              for k, p in zip(kp, TRAMOS)]
        s.tramos = [dict(nombre=f'{a} – {b}', k0=k0, k1=k1) for a, b, k0, k1 in zip(TRAMOS[:-1], TRAMOS[1:], kp[:-1], kp[1:])]
        s.pasos = {n: s._trazo(pts) for n, pts in PASOS.items()}

    def pixel(s, lat, lon):
        return int(np.abs(s.lat - lat).argmin()), int(np.abs(s.lon - lon).argmin())

    def latlon(s, i, j):
        return float(s.lat[i]), float(s.lon[j])

    def _rellenar(s, z):
        """Rellena depresiones (priority-flood) para que toda el agua tenga salida."""
        H, W = z.shape; out = z.copy(); vis = np.zeros_like(z, bool); cola = []
        for i in range(H):
            for j in range(W):
                if i in (0, H - 1) or j in (0, W - 1): heapq.heappush(cola, (z[i, j], i, j)); vis[i, j] = True
        while cola:
            e, i, j = heapq.heappop(cola)
            for di, dj in _VEC:
                a, b = i + di, j + dj
                if 0 <= a < H and 0 <= b < W and not vis[a, b]:
                    vis[a, b] = True; out[a, b] = max(z[a, b], e + 1e-2); heapq.heappush(cola, (out[a, b], a, b))
        return out

    def _trazo(s, puntos):
        """Píxeles por los que pasa una ruta dada por puntos (lat, lon)."""
        px = []
        for (a, b), (c, d) in zip(puntos[:-1], puntos[1:]):
            for f in np.linspace(0, 1, 25):
                p = s.pixel(a + f * (c - a), b + f * (d - b))
                if p not in px: px.append(p)
        return px


def _umbrales():
    if UMBRALES.exists():
        U = pd.read_csv(UMBRALES).set_index('quebrada')
        return {q: ((r.p90_24h, r.p97_24h, r.p99_24h), r.p90_72h) for q, r in U.iterrows()}
    return {}


def _nivel_lluvia(p24, previa, umbral24, umbral72):
    n = int(np.searchsorted(umbral24, p24, side='right'))
    if n >= 1 and previa >= umbral72: n = min(n + 1, 3)          # suelo ya saturado: la alerta sube un nivel
    return n


def evaluar(rel, Y, lluvia3, times, i_ahora, horas=72):
    """Y (N,70,35,4) de nuestro modelo, lluvia3 (N,70,35) mm/h del GFS a 3 km, times UTC 'AAAAMMDDHH'.
    i_ahora: índice de la hora actual (lo anterior es la lluvia previa). Devuelve un dict con tablas y series."""
    times = np.asarray(times).astype(str)
    T = Y[..., 1] - 273.15; RH = Y[..., 0]
    fliq = np.clip((T - T_NIEVE) / (T_LLUVIA - T_NIEVE), 0, 1)
    liq, nieve = lluvia3 * fliq, lluvia3 * (1 - fliq)
    fut = slice(i_ahora + 1, min(len(times), i_ahora + 1 + horas)); pre = slice(max(0, i_ahora + 1 - 72), i_ahora + 1)
    # límite nieve / lluvia (altura donde T = 1 °C), por hora: regresión de T contra la altura en los píxeles > 3000 m
    alto = rel.dem > 3000; z = rel.dem[alto]
    coef = [np.polyfit(z, T[h][alto], 1) for h in range(len(times))]
    lim = np.array([(1.0 - c[1]) / c[0] if c[0] < 0 else np.nan for c in coef])
    lim[(lim < 3500) | (lim > 6500)] = np.nan                     # horas sin un gradiente claro con la altura
    lim = pd.Series(lim).rolling(5, center=True, min_periods=1).median().values
    filas, series, niveles_q = [], {}, {}; U = _umbrales()
    horas = [hora_peru(t) for t in times[fut]]
    for q in rel.quebradas:
        m = q['mascara']
        l = liq[:, m].mean(1); n_ = nieve[:, m].mean(1); r = lluvia3[:, m].mean(1)
        acum = pd.Series(l).rolling(24, min_periods=1).sum().values
        a_fut = acum[fut]; k = int(a_fut.argmax()) if len(a_fut) else 0
        p24, cuando = float(a_fut.max()) if len(a_fut) else 0.0, times[fut][k] if len(a_fut) else times[-1]
        previa = float(r[pre].sum())
        total = float(r[fut].sum()); frac_liq = float(l[fut].sum() / total) if total > 0.1 else float('nan')
        u24, u72 = U.get(q['nombre'], (UMBRAL_24H, UMBRAL_PREVIA))
        n = _nivel_lluvia(p24, previa, u24, u72)
        # nivel hora por hora (lluvia líquida de las 24 h que terminan en esa hora); su máximo en las próximas 72 h es n
        n_h = np.searchsorted(np.asarray(u24, float), acum, side='right')
        if previa >= u72: n_h = np.where(n_h >= 1, np.minimum(n_h + 1, 3), n_h)
        niveles_q[q['nombre']] = n_h[fut]
        filas.append(dict(quebrada=q['nombre'], nivel=NIVELES[n], lluvia_liquida_24h_mm=round(p24, 1),
                          umbral_amarillo_mm=round(u24[0], 1), umbral_rojo_mm=round(u24[2], 1), suelo_saturado=bool(previa >= u72),
                          pico=_texto_hora(cuando), lluvia_total_72h_mm=round(total, 1),
                          pct_liquida=None if np.isnan(frac_liq) else int(round(100 * frac_liq)),
                          lluvia_previa_3d_mm=round(previa, 1), area_km2=q['area_km2'], cordillera=q['cordillera'],
                          glaciar_pct=q['glaciar_pct'], pendiente_grados=q['pendiente'], pueblo=q['pueblo'],
                          lat=q['lat'], lon=q['lon'], _n=n, _k=q['k']))
        series[q['nombre']] = pd.DataFrame({'hora': [hora_peru(t) for t in times], 'lluvia_liquida_mm': l, 'nieve_mm': n_,
                                            'acumulado_24h_mm': acum, 'p90': u24[0], 'p97': u24[1], 'p99': u24[2]})
    Q = pd.DataFrame(filas)
    NQ = pd.DataFrame(niveles_q, index=horas)
    # carretera principal
    vias, horario, pasos_h = [], {}, {}
    for t in rel.tramos:
        sel = Q[(Q._k > t['k0']) & (Q._k <= t['k1'])] if t['k1'] > t['k0'] else Q.iloc[:0]
        n = int(sel._n.max()) if len(sel) else 0
        horario[f"PE-3N {t['nombre']}"] = NQ[list(sel.quebrada)].max(1).values if len(sel) else np.zeros(len(horas), int)
        peores = sel.sort_values(['_n', 'lluvia_liquida_24h_mm'], ascending=False)
        vias.append(dict(via=f"PE-3N {t['nombre']}", tipo='valle', nivel=NIVELES[n],
                         motivo=(', '.join(peores[peores._n > 0].quebrada.head(2)) if n > 0 else 'sin quebradas en alerta'),
                         quebradas_que_cruzan=len(sel), nieve_cm=0.0, neblina_h=0, alt_max=int(max(rel.dem[rel.cauce[k]] for k in range(t['k0'], t['k1'] + 1)))))
    # pasos de montaña: nieve nueva sobre la vía (1 mm de agua ≈ 1 cm de nieve), neblina, quebradas que atraviesan
    for nombre, px in rel.pasos.items():
        ii, jj = zip(*px); alt = rel.dem[list(ii), list(jj)]; altos = alt > 4000
        nv = nieve[:, list(ii), list(jj)][:, altos]
        n24_h = pd.DataFrame(nv).rolling(24, min_periods=1).sum().values[fut].max(1)      # cm de nieve en 24 h, por hora
        nieve24 = float(n24_h.max()) if len(n24_h) else 0.0
        neb_h = (RH[fut][:, list(ii), list(jj)][:, altos] >= 95).any(1)
        neblina = int(neb_h.sum())
        n_nieve = int(np.searchsorted(UMBRAL_NIEVE_CM, nieve24, side='right'))
        cruza = [q['nombre'] for q in rel.quebradas if any(q['mascara'][p] for p in px)]
        sel = Q[Q.quebrada.isin(cruza)]; n_q = int(sel._n.max()) if len(sel) else 0
        n = max(n_nieve, n_q)
        nq_h = NQ[list(sel.quebrada)].max(1).values if len(sel) else np.zeros(len(horas), int)
        horario[nombre] = np.maximum(np.searchsorted(UMBRAL_NIEVE_CM, n24_h, side='right'), nq_h)
        pasos_h[nombre] = pd.DataFrame({'hora': horas, 'nieve_24h_cm': n24_h, 'nieve_mm_h': nv[fut].max(1),
                                        'neblina': neb_h, 'nivel': horario[nombre]})
        motivo = []
        if n_nieve: motivo.append(f'nieve ≈ {nieve24:.0f} cm en 24 h')
        if n_q: motivo.append(', '.join(sel.sort_values('_n', ascending=False).quebrada.head(1)))
        if neblina >= 6: motivo.append(f'neblina {neblina} h')
        vias.append(dict(via=nombre, tipo='paso de montaña', nivel=NIVELES[n], motivo=', '.join(motivo) or 'sin alertas',
                         quebradas_que_cruzan=len(cruza), nieve_cm=round(float(nieve24), 1), neblina_h=neblina, alt_max=int(alt.max())))
    V = pd.DataFrame(vias)
    Q = Q.sort_values(['_n', 'lluvia_liquida_24h_mm'], ascending=False).reset_index(drop=True)
    # lluvia y nieve de las 24 h que terminan en cada hora futura (para el mapa con deslizador de tiempo)
    cl, cn = np.cumsum(liq, 0), np.cumsum(nieve, 0); idx = np.arange(len(times))[fut]; ant = idx - 24
    def _ult24(c): return c[idx] - np.where(ant[:, None, None] >= 0, c[np.maximum(ant, 0)], 0)
    return dict(quebradas=Q, vias=V, series=series, limite_nieve=pd.DataFrame({'hora': [hora_peru(t) for t in times], 'limite_m': lim}),
                ahora=times[i_ahora], fin=times[fut][-1] if len(times[fut]) else times[-1],
                mapa_liquida_24h=liq[fut][:24].sum(0), mapa_nieve_24h=nieve[fut][:24].sum(0),
                horas=horas, niveles_q=NQ, niveles_vias=pd.DataFrame(horario, index=horas), pasos_horario=pasos_h,
                liquida_24h_h=_ult24(cl).astype(np.float32), nieve_24h_h=_ult24(cn).astype(np.float32),
                limite_nieve_h=lim[fut])


def _miles(x):
    return f'{x:,.0f}'.replace(',', ' ')


def texto_whatsapp(res, perfil='todos', max_quebradas=5, pueblo=None):
    """Mensaje corto para WhatsApp (sin datos personales). perfil: todos, transportista, municipio, turismo."""
    Q, V = res['quebradas'], res['vias']
    if pueblo: Q = Q[Q.pueblo == pueblo]
    lin = [f"*Ñan Alerta · huaicos y vías · Callejón de Huaylas*", f"Pronóstico del {_texto_hora(res['ahora'])} (hora Perú), próximas 72 h", '']
    alertas = Q[Q._n > 0]
    if perfil in ('todos', 'municipio'):
        if len(alertas):
            lin.append('*Quebradas' + (f' ({pueblo})' if pueblo else '') + ':*')
            for _, q in alertas.head(max_quebradas).iterrows():
                liq = f", {q.pct_liquida} % cae como lluvia" if q.pct_liquida is not None else ''
                lin.append(f"{EMOJI[q.nivel]} {q.quebrada}: {q.lluvia_liquida_24h_mm:.0f} mm en 24 h (pico {q.pico}){liq}")
        else:
            lin.append('🟢 Quebradas' + (f' de {pueblo}' if pueblo else '') + ': sin alertas por lluvia en las próximas 72 h.')
        lin.append('')
    vias = V if perfil != 'turismo' else V[V.tipo == 'paso de montaña']
    if perfil == 'turismo': vias = pd.concat([vias, V[V.tipo != 'paso de montaña']])
    lin.append('*Vías:*')
    for _, v in vias.iterrows():
        extra = f" — {v.motivo}" if v.nivel != 'verde' else ''
        lin.append(f"{EMOJI[v.nivel]} {v.via}{extra}")
    ln = res['limite_nieve'].limite_m.iloc[-72:].dropna()
    lin += ['', f"Línea de nieve: ~{_miles(ln.median())} m.s.n.m. (entre {_miles(ln.quantile(0.1))} y {_miles(ln.quantile(0.9))}); debajo, la precipitación cae como lluvia.",
            '', '_GFS + modelo PUCPandas de 3 km. Prototipo: no reemplaza los avisos de SENAMHI ni de INDECI._']
    return '\n'.join(lin)
