"""
Umbrales por quebrada a partir de la climatología del propio GFS (se corre una vez; el resultado va en el repositorio).

    python app/preparar_umbrales.py            → app/umbrales_quebradas.csv

Como SENAMHI con sus estaciones, los niveles se definen por percentiles de la lluvia en 24 h de cada cuenca en la
temporada de lluvias (dic 2025 – mar 2026): amarillo ≥ p90, naranja ≥ p97, rojo ≥ p99. Usar el mismo GFS para la
climatología y para el pronóstico compensa su sesgo (en los Andes suele llover de más).
Baja solo `precipitation` de las ~60 celdas GFS que cubren el dominio (archivo histórico de pronósticos de Open-Meteo).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
import riesgo_huaicos as rh  # noqa: E402

API_HIST = 'https://historical-forecast-api.open-meteo.com/v1/forecast'
DESDE, HASTA = '2025-12-01', '2026-03-31'
LATS = np.round(np.arange(-8.25, -10.5 - 1e-9, -0.25), 2)     # celdas GFS de 0.25° que rodean el dominio WRF
LONS = np.round(np.arange(-78.25, -77.0 + 1e-9, 0.25), 2)


def bajar_lluvia():
    LA, LO = np.meshgrid(LATS, LONS, indexing='ij'); pts = list(zip(LA.ravel().tolist(), LO.ravel().tolist()))
    serie = {}
    for i in range(0, len(pts), 30):
        sub = pts[i:i + 30]
        params = dict(latitude=','.join(str(a) for a, _ in sub), longitude=','.join(str(b) for _, b in sub),
                      hourly='precipitation', models='gfs_global', timezone='GMT', start_date=DESDE, end_date=HASTA)
        for intento in range(5):
            r = requests.get(API_HIST, params=params, timeout=120)
            if r.status_code == 200: break
            time.sleep(30 * (intento + 1))
        r.raise_for_status(); js = r.json(); js = js if isinstance(js, list) else [js]
        for (a, b), j in zip(sub, js):
            serie[(a, b)] = np.array([np.nan if x is None else x for x in j['hourly']['precipitation']], float)
        time.sleep(3)
    A = np.stack([np.stack([serie[(a, b)] for b in LONS], 1) for a in LATS], 1)     # (horas, lat, lon), fila 0 = norte
    return np.nan_to_num(A).clip(0, None)


def a_3km(A, lat_w, lon_w):
    """Bilineal de la grilla GFS (fila 0 = norte) a la grilla de 3 km (fila 0 = sur)."""
    fy = (LATS[0] - lat_w) / 0.25; fx = (lon_w - LONS[0]) / 0.25
    y0 = np.floor(fy).astype(int); x0 = np.floor(fx).astype(int); wy = (fy - y0)[None, :, None]; wx = (fx - x0)[None, None, :]
    a, b = A[:, y0], A[:, y0 + 1]
    return a[:, :, x0] * (1 - wy) * (1 - wx) + a[:, :, x0 + 1] * (1 - wy) * wx + b[:, :, x0] * wy * (1 - wx) + b[:, :, x0 + 1] * wy * wx


if __name__ == '__main__':
    st = np.load(APP.parent / 'data' / 'static.npz')
    rel = rh.Relieve(st)
    print('bajando lluvia GFS', DESDE, '→', HASTA, f'({len(LATS) * len(LONS)} celdas)…')
    L = a_3km(bajar_lluvia(), rel.lat, rel.lon)
    print('lluvia a 3 km:', L.shape)
    filas = []
    for q in rel.quebradas:
        s = pd.Series(L[:, q['mascara']].mean(1))
        d24, d72 = s.rolling(24).sum().dropna(), s.rolling(72).sum().dropna()
        filas.append(dict(quebrada=q['nombre'], p90_24h=d24.quantile(0.90), p97_24h=d24.quantile(0.97), p99_24h=d24.quantile(0.99),
                          p90_72h=d72.quantile(0.90), media_diaria=s.mean() * 24))
    U = pd.DataFrame(filas).round(1)
    U.to_csv(APP / 'umbrales_quebradas.csv', index=False)
    print(U.to_string()); print('guardado', APP / 'umbrales_quebradas.csv')
