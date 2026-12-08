"""
Prueba con huaicos reales: ¿qué habría dicho el boletín de las 7 a. m. del día anterior?

    python app/backtest_eventos.py        → app/backtest_eventos.csv

Eventos tomados de reportes de prensa (fechas y lugares a verificar con COER Áncash / INDECI), más un día seco de
control. Usa el GFS de esas fechas (archivo de pronósticos de Open-Meteo) y el mismo modelo e índice de la app.
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
import riesgo_huaicos as rh  # noqa: E402
from datos_gfs import descargar  # noqa: E402
from modelo_final import ModeloFinal  # noqa: E402

EVENTOS = [   # (fecha del evento, lugar, pueblo de las quebradas a mirar, fuente)
    ('2025-02-03', 'Huaicos en vías vecinales de la provincia de Huaraz', 'Huaraz', 'Radio RSD'),
    ('2026-11-06', 'Lluvia, granizo y huaico en la ciudad de Huaraz', 'Huaraz', 'The Rio Times'),
    ('2026-11-29', 'Huaico corta la vía Carhuaz – Hualcán', 'Carhuaz', 'Perú21'),
    ('2025-07-15', 'Control: temporada seca, sin eventos', None, '—'),
]

if __name__ == '__main__':
    modelo = ModeloFinal(APP.parent / 'models', static=APP.parent / 'data' / 'static.npz')
    rel = rh.Relieve(modelo.static); filas = []
    for fecha, lugar, pueblo, fuente in EVENTOS:
        d = date.fromisoformat(fecha) - timedelta(days=1)                     # boletín del día anterior, 7 a. m.
        X, lluvia, times = descargar(desde=str(d - timedelta(days=3)), hasta=str(d + timedelta(days=3)))
        Y = modelo.predecir(X, times); L3 = modelo.a_3km(lluvia)
        i = int(np.searchsorted(times, f'{d:%Y%m%d}12'))
        res = rh.evaluar(rel, Y, L3, times, i); Q, V = res['quebradas'], res['vias']
        cerca = Q[Q.pueblo == pueblo] if pueblo else Q
        peor = cerca.iloc[0]
        filas.append(dict(evento=fecha, lugar=lugar, fuente=fuente, boletin=f'{d} 07:00',
                          nivel_quebradas_cerca=peor.nivel, quebrada=peor.quebrada, lluvia_liquida_24h_mm=peor.lluvia_liquida_24h_mm,
                          p90_mm=peor.umbral_amarillo_mm, pico=peor.pico,
                          quebradas_en_alerta_todo_el_valle=int((Q._n >= 1).sum()), de=len(Q),
                          vias_en_alerta=', '.join(V[V.nivel != 'verde'].via.str.replace('PE-3N ', '')) or '—'))
        print(filas[-1], flush=True)
    B = pd.DataFrame(filas); B.to_csv(APP / 'backtest_eventos.csv', index=False); print(B.to_string())
