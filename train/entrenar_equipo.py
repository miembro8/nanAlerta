"""
Entrenamiento del modelo del equipo: 5 recetas × 3 semillas = 15 redes + ridge de las 00 UTC.

Es el mismo procedimiento del notebook del equipo (submission E49, 0.50372 en el público): las redes vienen de
app/modelo_final.py (mismas clases) y aquí está el bucle de entrenamiento.

    from entrenar_equipo import entrenar_equipo
    modelo, ridge00 = entrenar_equipo(X, Y, t, static, dispositivo)
    # modelo  → mismo formato que models/equipo/pesos_mejor_modelo.pt
    # ridge00 → mismo formato que models/equipo/ridge00_equipo.npz
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from modelo_final import CNN, Lector, RECETAS, _Equipo, _hora

# Cómo se entrena cada receta (red, borrador y lo que ve del día están en modelo_final.RECETAS)
COMUN = dict(epocas=15, paso=2e-3, freno=1e-3, recorte=1.0)       # freno: weight decay · recorte: clip del gradiente
ENTRENO = {
    'cnn':         dict(error='cuadratico', epocas=30, paso=2e-3, freno=1e-4, recorte=None),
    'unet':        dict(COMUN, error='rmse'),
    'unet_inicio': dict(COMUN, error='rmse'),
    'unet_dia':    dict(COMUN, error='kaggle'),
    'transformer': dict(COMUN, error='rmse', paso=1e-3),
}
SEMILLAS = (0, 1, 2)
DIVISORES = np.array([25.360, 2.0652, 2.6776, 2.0876])           # los que usa Kaggle para RH, T, U y V
PESO_LINEAL, FUERZA = 0.7, 1000.0                                 # ridge de las 00 UTC: peso en la mezcla y regularización


def entrenar_equipo(X, Y, t, static, dev, semillas=SEMILLAS, recetas=None, log=print):
    """X (N,17,13,4), Y (N,70,35,4), t 'YYYYMMDDHH' del train completo · static: dict de static.npz."""
    X = np.asarray(X, np.float32); Y = np.asarray(Y, np.float32); t = np.asarray(t).astype(str)
    eq = _Equipo(static, {}, {}, dev)                             # relieve, GFS estirado y entradas, igual que al predecir
    G, h = eq.estirar_gfs(X), _hora(t)
    a_gpu = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    modelo = {}
    for nombre in (recetas or RECETAS):
        r = dict(RECETAS[nombre], **ENTRENO[nombre]); redes = []
        media, desv = X.mean((0, 1, 2)), X.std((0, 1, 2))
        falta = Y - (G if r['usa_gfs'] else 0)                    # borrador = tabla por hora y lugar (+ GFS estirado)
        tabla = np.stack([falta[h == k].mean(0) for k in range(24)])
        escala = (falta - tabla[h]).std((0, 1, 2)); del falta
        borrador = tabla[h] + (G if r['usa_gfs'] else 0)
        entrada = eq.armar_entrada(X, t, r['dia'])
        esc, div = a_gpu(escala), a_gpu(DIVISORES)
        n_fotos = 5 + {None: 0, 'inicio': 2, 'completo': 8}[r['dia']]
        for semilla in semillas:
            torch.manual_seed(semilla); np.random.seed(semilla); inicio = time.time()
            red = r['red'](Lector(n_fotos, media, desv, simple=r['red'] is CNN, geo=eq.geo)).to(dev)
            suave = copy.deepcopy(red).eval()                     # promedio exponencial de los pesos (EMA)
            filas = np.arange(len(t)); pasos = r['epocas'] * int(np.ceil(len(filas) / 32))
            opt = torch.optim.AdamW(red.parameters(), lr=r['paso'], weight_decay=r['freno'])
            ritmo = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=r['paso'], total_steps=pasos)
            for epoca in range(r['epocas']):
                red.train(); np.random.shuffle(filas); suma = 0
                for a in range(0, len(filas), 32):
                    b = filas[a:a + 32]
                    meta = a_gpu(Y[b] - borrador[b]) / esc        # lo que le falta al borrador
                    error2 = ((red(a_gpu((entrada[b] - media) / desv), a_gpu(h[b])) - meta) ** 2).mean((0, 1, 2))
                    rmse = error2.clamp_min(1e-8).sqrt()
                    if r['error'] == 'cuadratico': perdida = error2.mean()
                    elif r['error'] == 'rmse':     perdida = rmse.mean()
                    else:                          perdida = (rmse * esc / div).sum() / (esc / div).sum()
                    opt.zero_grad(); perdida.backward()
                    if r['recorte']: nn.utils.clip_grad_norm_(red.parameters(), r['recorte'])
                    opt.step(); ritmo.step(); suma += perdida.item() * len(b)
                    with torch.no_grad():
                        for p_suave, p in zip(suave.parameters(), red.parameters()): p_suave.mul_(0.995).add_(p, alpha=0.005)
            log(f'  {nombre} · semilla {semilla} · error final {suma / len(filas):.3f} · {(time.time() - inicio) / 60:.1f} min')
            redes.append({k: v.half().cpu() for k, v in suave.state_dict().items()})
        modelo[nombre] = dict(redes=redes, media=torch.tensor(media), desv=torch.tensor(desv),
                              tabla=torch.tensor(tabla), escala=torch.tensor(escala))

    # Retoque de las 00 UTC: ridge lineal con el GFS de t−1, t y t+1 (el WRF arranca cada día desde el GFS a esa hora)
    media, desv = X.mean((0, 1, 2)), X.std((0, 1, 2))
    n = (X - media) / desv; i = np.arange(len(X))
    tres = np.concatenate([n[np.maximum(i - 1, 0)], n, n[np.minimum(i + 1, len(X) - 1)]], -1).reshape(len(X), -1)
    a00 = h == 0; A = tres[a00]
    falta = (Y - G)[a00].reshape(a00.sum(), -1); promedio = falta.mean(0)
    coef = np.linalg.solve(A @ A.T + FUERZA * np.eye(len(A)), falta - promedio)
    ridge00 = dict(A=A.astype(np.float32), coef=coef.astype(np.float32), promedio=promedio.astype(np.float32),
                   media=media.astype(np.float32), desv=desv.astype(np.float32), PESO_LINEAL=np.float32(PESO_LINEAL))
    return modelo, ridge00
