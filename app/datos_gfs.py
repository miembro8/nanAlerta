"""
Descarga del GFS (Open-Meteo) para el producto: las 4 variables del modelo + la lluvia, en una sola consulta.

Misma grilla, misma API y mismo formato que `gfs_forecast.py` (la del organizador), pero agrega `precipitation`
(mm en la hora anterior) en la misma consulta, para no gastar el doble de llamadas. Guarda caché para no descargar
en cada consulta. No depende de otros archivos (se puede pegar tal cual en un notebook).

    from datos_gfs import descargar
    X, lluvia, times = descargar(horas_adelante=72)   # X (N,17,13,4) · lluvia (N,17,13) mm/h · times 'YYYYMMDDHH' UTC
    X, lluvia, times = descargar(desde='2025-02-20', hasta='2025-02-23')   # fechas pasadas (archivo de pronósticos)

La serie empieza a las 00 UTC del primer día: el modelo usa el GFS de todo el día UTC.
"""
import os
import time
from datetime import datetime, timezone

import numpy as np
import requests

API = 'https://api.open-meteo.com/v1/forecast'
API_HIST = 'https://historical-forecast-api.open-meteo.com/v1/forecast'
HOURLY = 'temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation'
LATS = np.round(np.arange(-7.25, -11.25 - 1e-9, -0.25), 2)   # 17, fila 0 = norte (como el GFS de Kaggle)
LONS = np.round(np.arange(-79.0, -76.0 + 1e-9, 0.25), 2)     # 13, columna 0 = oeste


def _consulta(lats, lons, past_hours, forecast_hours, desde=None, hasta=None, intentos=5):
    params = dict(latitude=','.join(map(str, lats)), longitude=','.join(map(str, lons)), hourly=HOURLY,
                  models='gfs_global', wind_speed_unit='ms', timezone='GMT')
    if desde:
        url = API_HIST; params.update(start_date=desde, end_date=hasta or desde)
    else:
        url = API; params.update(past_hours=past_hours, forecast_hours=forecast_hours)
    for intento in range(intentos):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 200:
            js = r.json(); return js if isinstance(js, list) else [js]
        if r.status_code == 429:
            time.sleep(30 * (intento + 1)); continue
        r.raise_for_status()
    raise RuntimeError('Open-Meteo no respondió después de varios intentos (¿límite de la API?).')


def descargar(horas_adelante=72, desde=None, hasta=None, cache=None, cache_horas=1.0, bloque=50, dias_atras=0):
    """Devuelve (X, lluvia, times). Sin `desde`: pronóstico actual desde las 00 UTC de hoy (o de `dias_atras` días
    antes, para tener también la lluvia de los días previos) hasta `horas_adelante`."""
    if cache and not desde and os.path.exists(cache) and (time.time() - os.path.getmtime(cache)) / 3600 < cache_horas:
        d = np.load(cache); return d['X'], d['lluvia'], d['times']
    pasadas = datetime.now(timezone.utc).hour + 1 + 24 * dias_atras     # desde las 00 UTC de hoy (o días antes)
    LA, LO = np.meshgrid(LATS, LONS, indexing='ij'); pts = list(zip(LA.ravel().tolist(), LO.ravel().tolist()))
    serie, horas = {}, None
    for i in range(0, len(pts), bloque):
        sub = pts[i:i + bloque]
        js = _consulta([a for a, _ in sub], [b for _, b in sub], pasadas, horas_adelante, desde, hasta)
        if desde and i + bloque < len(pts): time.sleep(5)
        for (a, b), j in zip(sub, js):
            h = j['hourly']; horas = h['time']
            ws = np.array(h['wind_speed_10m'], float); wd = np.deg2rad(np.array(h['wind_direction_10m'], float))
            serie[(a, b)] = np.stack([np.array(h['relative_humidity_2m'], float), np.array(h['temperature_2m'], float) + 273.15,
                                      -ws * np.sin(wd), -ws * np.cos(wd),
                                      np.array([np.nan if x is None else x for x in h['precipitation']], float)], 1)
    A = np.stack([np.stack([serie[(LATS[r], LONS[c])] for c in range(13)], 1) for r in range(17)], 1).astype(np.float32)
    t = np.array([s.replace('-', '').replace('T', '')[:10] for s in horas])
    ok = ~np.isnan(A[..., :4]).any(axis=(1, 2, 3))                     # horas incompletas al final del pronóstico
    A, t = A[ok], t[ok]
    if not desde and (t[0][-2:] != '00') and ('00' in [x[-2:] for x in t]):   # empezar justo a las 00 UTC
        i0 = [x[-2:] for x in t].index('00'); A, t = A[i0:], t[i0:]
    X, lluvia = A[..., :4], np.nan_to_num(A[..., 4]).clip(0, None)
    if cache and not desde: np.savez_compressed(cache, X=X, lluvia=lluvia, times=t)
    return X, lluvia, t
