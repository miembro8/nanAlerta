# PucpPandaPrime · las 7 variantes de U-Net de la submission final (EXP06), con validación.
# Lo llama train/submission_notebook.ipynb en modo "entrenar". También corre solo: python PucpPandaPrime.py
# Variables de entorno: PRIME_DATOS (carpeta con train.npz, test.npz, static.npz, sample_submission.csv),
# PRIME_SALIDA (carpeta de salida), PRIME_VALIDAR (1/0), PRIME_ZIP (1/0).

# %% [markdown]
# # PucpPandaPrime · motor de experimentos
#
# **F(GFS 27 km, relieve, tiempo) → WRF 3 km** para RH, T, U, V.
#
# Cada experimento nuevo se corre en este mismo notebook, limpio, cambiando solo el bloque `EXPERIMENTO` de abajo.
# El registro de lo que funciona y lo que no está en `prime/REGISTRO_EXPERIMENTOS.md` (repositorio local).
#
# **Validación (calibrada con 2 submissions):** últimas 2 semanas de junio (16–30 jun), solo horas 00, 03, …, 21 UTC
# (las que evalúa Kaggle), con los denominadores oficiales del leaderboard. `score_lb` de validación + ~0.012 ≈ público.
#
# **Hallazgo clave:** el WRF se reinicia cada día a las 00 UTC desde el GFS. A esa hora, un ridge por píxel entrenado
# solo con horas 00 (vecindario 4×4 de celdas GFS) tiene RMSE/S ≈ 0.09, contra ≈ 0.37 de un modelo general.

# %%
import os
# ===================== EXPERIMENTO =====================
EXP = 'EXP06'
DESCRIPCION = ('Las 7 variantes de U-Net de la submission final. Validación (16–30 jun) para ajustar la mezcla y la '
               'corrección de sesgo; modelo final con TODO el train (incluye 16–30 jun) para predecir el test.')
SEEDS_VAL = (0, 1, 2)          # redes de validación: con ellas se ajustan los pesos de la mezcla
SEEDS_FINAL = (0, 1, 2)        # mismas semillas que en validación, para que cada miembro sea el mismo ensamble
FINAL = True
VALIDAR = os.environ.get('PRIME_VALIDAR', '1') == '1'   # 0: solo el modelo final (sin redes de validación)
BASE_NN = dict(epochs=15, lr=2e-3, wd=1e-3, bs=32, w=48, wc=128, nb=3, drop=0.1, clip=1.0, ema=0.995, swa=8,
               lags=[2, 1, 0, -1, -2], dia=True, base='gfs', stack=(), vap=False, loss='sd', amp=False)
L3 = [3, 2, 1, 0, -1, -2, -3]
CONFIGS = {   # mismos nombres que en su EXP de origen (así la mezcla local empareja validación y test)
    'N1':  dict(BASE_NN),                                   # EXP01
    'N3':  dict(BASE_NN, stack=('init', 'ridge')),          # EXP01
    'V':   dict(BASE_NN, vap=True),                         # EXP02
    'L':   dict(BASE_NN, lags=L3),                          # EXP02
    'b16': dict(BASE_NN, bs=16, lr=1.5e-3),                 # EXP03
    'lr1': dict(BASE_NN, lr=1e-3, epochs=20, swa=10),       # EXP03
    'ema': dict(BASE_NN, ema=0.998, swa=6),                 # EXP03
}
QUICK = os.environ.get('PRIME_QUICK') == '1'   # prueba local: 1 época, 1 semilla, menos datos
OOF_K = globals().get('OOF_K', 0)         # > 0: predicciones fuera de bloque en todo el train (sección 5b)
# =======================================================

import glob, os, time, json, copy, subprocess, sys

def _cuda_ok():
    # Prueba CUDA en un proceso aparte (así se puede reinstalar torch antes de importarlo aquí)
    # Ejercita todas las operaciones que usa el notebook (matmul por lotes, conv, GroupNorm, grid_sample, interpolate, backward)
    code = ("import torch, torch.nn as nn, torch.nn.functional as F; assert torch.cuda.is_available(), 'sin GPU visible'; d='cuda'\n"
            "A = torch.randn(35, 500, 173, device=d); (A.transpose(1, 2) @ A).sum().item()\n"
            "m = nn.Sequential(nn.Conv2d(30, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.GELU(), nn.Dropout2d(0.1), nn.Conv2d(48, 96, 3, 2, 1)).to(d)\n"
            "x = torch.randn(8, 30, 17, 13, device=d, requires_grad=True)\n"
            "g = torch.rand(1, 70, 35, 2, device=d) * 2 - 1\n"
            "f = F.grid_sample(x, g.expand(8, -1, -1, -1), align_corners=True)\n"
            "y = m(F.interpolate(f, size=(70, 35), mode='bilinear'))\n"
            "h = F.one_hot(torch.randint(0, 24, (8,), device=d), 24).float().sum()\n"
            "(y.pow(2).mean((0, 2, 3)).clamp_min(1e-8).sqrt().mean() + h * 0).backward()\n"
            "o = torch.optim.AdamW(m.parameters()); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step(); torch.cuda.synchronize()\n"
            "print('CUDA OK ·', torch.__version__, '·', torch.cuda.get_device_name(0))")
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    print(r.stdout.strip() or ('CUDA falla: ' + r.stderr.strip()[-300:]))
    return r.returncode == 0

if os.path.isdir('/kaggle') and not _cuda_ok():
    print('El torch de la imagen no corre en esta GPU → instalo torch 2.6.0 + CUDA 12.4 (soporta T4 y P100)')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch==2.6.0', '--index-url',
                    'https://download.pytorch.org/whl/cu124'], check=True)
    assert _cuda_ok(), 'Sigue sin CUDA: revisa Settings → Accelerator = GPU T4 e Internet = On'

import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import uniform_filter

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
# Una red por GPU a la vez (T4 x2 → 2 en paralelo). En la prueba local (CPU) se usan 2 hilos para ejercitar el paralelo.
DEVS = [f'cuda:{i}' for i in range(torch.cuda.device_count())] or ['cpu', 'cpu']
print('torch', torch.__version__, '·', torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU', '· dispositivos', DEVS)
assert dev == 'cuda' or QUICK or os.environ.get('PRIME_CPU') == '1', 'No hay GPU: activa Accelerator → GPU T4 (en CPU tarda ~10 h)'
if QUICK:
    SEEDS_VAL = SEEDS_FINAL = (0,)
    CONFIGS = dict(list(CONFIGS.items())[::3])
    for c in CONFIGS.values(): c['epochs'] = 1; c['swa'] = 1
OUT = os.environ.get('PRIME_SALIDA') or ('/kaggle/working' if os.path.isdir('/kaggle/working') else 'salidas')
os.makedirs(OUT, exist_ok=True)
print(EXP, '·', DESCRIPCION, '· device', dev)
T_START = time.time()

# %% [markdown]
# ## 1. Data y validación

# %%
def find(name):
    hits = (glob.glob(f'{os.environ.get("PRIME_DATOS", "datos")}/**/{name}', recursive=True)
            + glob.glob(f'/kaggle/input/**/{name}', recursive=True) + glob.glob(f'../data/**/{name}', recursive=True)
            + glob.glob(f'data/**/{name}', recursive=True) + glob.glob(f'github/data/{name}') + glob.glob(f'../github/data/{name}'))
    assert hits, f'No encuentro {name}'
    return hits[0]

tr = np.load(find('train.npz')); te = np.load(find('test.npz')); st = np.load(find('static.npz'))
Xtr, Ytr, ttr = tr['X'].astype(np.float32), tr['Y'].astype(np.float32), tr['times'].astype(str)
Xte, tte = te['X'].astype(np.float32), te['times'].astype(str)
dem = st['dem'].astype(np.float32)
VARS = ['RH', 'T', 'U', 'V']
S_LB = np.array([25.360, 2.0652, 2.6776, 2.0876])        # denominadores oficiales (RMSE de la climatología en el test)
hour = lambda t: np.array([int(k[-2:]) for k in t])

# Todo junto (train + test) para construir rasgos con la misma función; Y del test = 0 (nunca se usa)
XA = np.concatenate([Xtr, Xte]); TA = np.concatenate([ttr, tte]); NT = len(ttr); N = len(TA)
YA = np.concatenate([Ytr, np.zeros((len(tte), 70, 35, 4), np.float32)])
HA = hour(TA)
IS_TR = np.arange(N) < NT
VAL = IS_TR & (TA >= '2024061600')      # validación: 16–30 de junio
TRN = IS_TR & ~VAL
TEST = ~IS_TR
_DIAS = np.array([k[:8] for k in TA]); _UD = np.unique(_DIAS[IS_TR])
BLKM = [IS_TR & np.isin(_DIAS, g) for g in np.array_split(_UD, OOF_K)] if OOF_K else []   # bloques de días seguidos
if QUICK:   # subconjunto para probar rápido
    TRN = IS_TR & (TA >= '2024052000') & ~VAL

def score_lb(P, rows):
    """P: predicción para las filas `rows` (máscara). Score con horas cada 3 h y denominadores oficiales."""
    Yv = YA[rows]; e = HA[rows] % 3 == 0
    r = np.sqrt(((P[e] - Yv[e]) ** 2).mean((0, 1, 2)))
    return 1 - (r / S_LB).mean(), r

def per_hour(P, rows, name=''):
    Yv = YA[rows]; hv = HA[rows]; lines = []
    for H in range(0, 24, 3):
        m = hv == H; r = np.sqrt(((P[m] - Yv[m]) ** 2).mean((0, 1, 2))) / S_LB
        lines.append(f'{H:02d}h {r.round(3)} {r.mean():.3f}')
    print(f'  RMSE/S por hora {name}:\n    ' + '\n    '.join(lines))

print('train', Xtr.shape, Ytr.shape, ttr[0], '→', ttr[-1], '· test', Xte.shape, tte[0], '→', tte[-1])
print('filas TRN', TRN.sum(), '· VAL', VAL.sum(), '· TEST', TEST.sum())

# %% [markdown]
# ## 2. Rasgos: GFS interpolado a 3 km, agregados del día, relieve

# %%
glat, glon, wlat, wlon = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons']
fy = (wlat - glat[0]) / (glat[1] - glat[0]); fx = (wlon - glon[0]) / (glon[1] - glon[0])   # posición en la grilla GFS
y0 = np.floor(fy).astype(int); x0 = np.floor(fx).astype(int); wy = (fy - y0).astype(np.float32); wx = (fx - x0).astype(np.float32)

def interp(A):
    """Bilineal con las coordenadas reales: (n,17,13,c) → (n,70,35,c). GFS fila 0 = norte; WRF fila 0 = sur."""
    WY = wy[None, :, None, None]; WX = wx[None, None, :, None]
    a = A[:, y0]; b = A[:, y0 + 1]
    return (a[:, :, x0] * (1 - WY) * (1 - WX) + a[:, :, x0 + 1] * (1 - WY) * WX
            + b[:, :, x0] * WY * (1 - WX) + b[:, :, x0 + 1] * WY * WX).astype(np.float32)

GA = interp(XA)
TS = pd.to_datetime(TA, format='%Y%m%d%H'); POS = {k: i for i, k in enumerate(TS)}
def lagidx(lag):   # índice de la hora t − lag (si falta, la propia hora)
    return np.array([POS.get(k - pd.Timedelta(hours=lag), i) for i, k in enumerate(TS)])

DAY = TS.normalize(); DAYROWS = pd.Series(np.arange(N)).groupby(DAY).apply(np.array)
DM = np.empty_like(GA); I0 = np.empty_like(GA); ACC = np.empty_like(GA)
FIRST = np.empty(N, int); DIA = np.empty((N, 8), int); DIA1 = np.empty((N, 24), int)   # 1.ª fila del día; filas cada 3 h / 1 h
for d, ids in DAYROWS.items():
    DM[ids] = GA[ids].mean(0); I0[ids] = GA[ids[0]]; FIRST[ids] = ids[0]
    ACC[ids] = np.cumsum(GA[ids], 0) / np.arange(1, len(ids) + 1)[:, None, None, None]
    hh = HA[ids]; DIA[ids] = [ids[np.abs(hh - H).argmin()] for H in range(0, 24, 3)]
    DIA1[ids] = [ids[np.abs(hh - H).argmin()] for H in range(24)]
DFEAT = np.zeros((N, 4), np.float32)                     # clima del día: media de dominio del GFS (RH, T, U, V)
for d, ids in DAYROWS.items(): DFEAT[ids] = XA[ids].mean((0, 1, 2))

def sim_weights(rows, target, scale=1.0):
    """Peso de cada fila de entrenamiento según cuánto se parece el clima de su día (GFS) al del periodo a predecir
    (`target`: VAL o TEST). Solo usa el GFS (entradas), nunca etiquetas del periodo a predecir."""
    sd = DFEAT.std(0) + 1e-6; tgt = DFEAT[target].mean(0)
    dist = np.sqrt((((DFEAT[rows] - tgt) / sd) ** 2).mean(1)); tau = np.median(dist) * scale
    w = np.exp(-0.5 * (dist / tau) ** 2); return w / w.sum()

def neigh(A, r=1):   # celdas GFS crudas alrededor de cada píxel 3 km: (n,70,35,(2+2r)^2·c)
    return np.concatenate([A[:, np.clip(y0 + dy, 0, 16)][:, :, np.clip(x0 + dx, 0, 12)]
                           for dy in range(-r, 2 + r) for dx in range(-r, 2 + r)], -1)

# Relieve y derivados (fila 0 = sur, columna 0 = oeste)
z = lambda a: ((a - a.mean()) / a.std()).astype(np.float32)
d_y, d_x = np.gradient(dem)
curv = np.gradient(d_x, axis=1) + np.gradient(d_y, axis=0); aspect = np.arctan2(d_y, d_x)
LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
box = lambda a, k: uniform_filter(a, k, mode='nearest')
STATIC = np.stack([z(dem), z(d_x), z(d_y), z(LAT), z(LON), z(dem - box(dem, 5))]
                  + [z(dem - box(dem, k)) for k in (7, 15, 31)] + [np.sin(aspect), np.cos(aspect), z(curv)]).astype(np.float32)
DZ = (np.stack([d_x, d_y]) / 3000.0).astype(np.float32)
# Variables físicas derivadas del GFS: presión de vapor e = RH·es(T) (Tetens) y punto de rocío Td.
# Al bajar o subir por el relieve el aire conserva su vapor, no su RH: estas variables ayudan a relacionar RH con T y altura.
_T = XA[..., 1] - 273.15
_es = 6.112 * np.exp(17.67 * _T / (_T + 243.5)); _e = np.clip(XA[..., 0], 1, 100) / 100 * _es
_Td = 243.5 * np.log(_e / 6.112) / (17.67 - np.log(_e / 6.112))
XV = np.concatenate([XA, _e[..., None], _Td[..., None]], -1).astype(np.float32)   # (N,17,13,6): RH,T,U,V,e,Td
print('GA', GA.shape, '· estáticos', STATIC.shape, f'· {time.time() - T_START:.0f}s')

# %% [markdown]
# ## 3. Ridge por píxel (en GPU): modelo general y especialista de las 00 UTC
#
# - **General**: por píxel, GFS interpolado (t−3, t−1, t, t+1, t+3), media del día, GFS de las 00 UTC, promedio acumulado,
#   GFS × armónicos de la hora, one-hot de la hora y 100 componentes principales del GFS completo (régimen de gran escala).
# - **00 UTC**: solo horas 00, GFS interpolado + vecindario 4×4 de celdas GFS crudas (interpolación aprendida).
# - `oof_*`: predicciones fuera de bloque (5 bloques temporales) para usarlas como base/entrada de la red sin fuga.

# %%
def ridge_pp(Fx, shared, fm, pm, lam, keep=None):
    """Ridge independiente por píxel y variable. Fx (N,70,35,f) · shared (N,k) o None · entrena con fm, predice pm.
    keep (dict): si se da, guarda los coeficientes (mz, sz: estandarización; W: pesos + intercepto) para usarlos sin datos."""
    fi = torch.tensor(np.where(fm)[0], device=dev); pi = torch.tensor(np.where(pm)[0], device=dev)
    Sh = torch.tensor(shared, device=dev) if shared is not None else None
    out = np.empty((pm.sum(), 70, 35, 4), np.float32); n = len(fi)
    if keep is not None: keep.update(mz=[], sz=[], W=[], lam=lam)
    for i in range(70):
        Z = torch.tensor(Fx[:, i], device=dev)
        if Sh is not None: Z = torch.cat([Z, Sh[:, None].expand(-1, 35, -1)], -1)
        Z = Z.transpose(0, 1)                                     # (35, N, f)
        A = Z[:, fi]; mz = A.mean(1, keepdim=True); sz = A.std(1, keepdim=True) + 1e-6
        Z = torch.cat([(Z - mz) / sz, torch.ones_like(Z[..., :1])], -1)
        A = Z[:, fi]; Yr = torch.tensor(YA[:, i], device=dev).transpose(0, 1)[:, fi]
        AtA = (A.transpose(1, 2) @ A).cpu().double(); AtY = (A.transpose(1, 2) @ Yr).cpu().double()
        I = torch.eye(AtA.shape[-1], dtype=torch.float64) * lam * n; I[-1, -1] = 0
        W = torch.linalg.solve(AtA + I, AtY).float().to(dev)          # sistemas chicos: se resuelven en CPU
        if keep is not None:
            for k_, x_ in (('mz', mz[:, 0]), ('sz', sz[:, 0]), ('W', W)): keep[k_].append(x_.cpu().numpy())
        out[:, i] = (Z[:, pi] @ W).transpose(0, 1).cpu().numpy()
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    if keep is not None: keep.update({k_: np.stack(keep[k_]) for k_ in ('mz', 'sz', 'W')})   # (70,35,f) · (70,35,f+1,4)
    return out

ang = 2 * np.pi * HA / 24
HARM = np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], 1).astype(np.float32)
F_GLOBAL = np.concatenate([GA[lagidx(l)] for l in (3, 1, 0, -1, -3)] + [DM, I0, ACC,
                          (GA[..., None] * HARM[:, None, None, None, :]).reshape(N, 70, 35, -1)], -1)

def ridge_global(fm, pm, K=100, lam=3e-2, keep=None):
    Xf = XA.reshape(N, -1); mu = Xf[fm].mean(0); sd = Xf[fm].std(0) + 1e-6; Xn = (Xf - mu) / sd
    _, S_, Vt = np.linalg.svd(Xn[fm], full_matrices=False)
    PC = ((Xn @ Vt[:K].T) / S_[:K] * np.sqrt(fm.sum())).astype(np.float32)
    shared = np.concatenate([np.eye(24, dtype=np.float32)[HA], PC], 1)
    if keep is not None: keep.update(pca_mu=mu, pca_sd=sd, pca_V=Vt[:K], pca_S=S_[:K], pca_n=np.float32(fm.sum()))
    return ridge_pp(F_GLOBAL, shared, fm, pm, lam, keep)

def ridge_h0(fm, pm, lam=3e-2, keep=None):
    mu, sd = XA[fm].mean((0, 1, 2)), XA[fm].std((0, 1, 2)); Xn = (XA - mu) / sd
    if keep is not None: keep.update(x_mu=mu, x_sd=sd)
    return ridge_pp(np.concatenate([GA, neigh(Xn, 1)], -1), None, fm & (HA == 0), pm, lam, keep)

def oof(fn, fitset, K=5, keep=None):
    """Predicción de todas las filas: las de `fitset` fuera de bloque (K bloques temporales), el resto con todo fitset.
    keep: guarda los coeficientes del ajuste con todo `fitset` (los que predicen filas nuevas, como el test o el producto)."""
    P = fn(fitset, np.ones(N, bool), keep=keep)
    if QUICK: return P
    for b in np.array_split(np.where(fitset)[0], K):
        bm = np.zeros(N, bool); bm[b] = True
        P[bm] = fn(fitset & ~bm, bm)
    return P

t0 = time.time()
KEEP = {'RG': {}, 'R0': {}}            # coeficientes del ridge con todo el train (van al producto, sección 7)
RG = {'val': oof(ridge_global, TRN), 'final': oof(ridge_global, IS_TR, keep=KEEP['RG'])}
R0 = {'val': oof(ridge_h0, TRN), 'final': oof(ridge_h0, IS_TR, keep=KEEP['R0'])}
print(f'ridge listo en {time.time() - t0:.0f}s')
print(f'ridge general: score_lb val {score_lb(RG["val"][VAL], VAL)[0]:.4f}  (local: 0.4367 → público 0.4489)')
P = RG['val'][VAL].copy(); P[HA[VAL] == 0] = R0['val'][VAL][HA[VAL] == 0]
print(f'ridge general + 00 UTC: score_lb val {score_lb(P, VAL)[0]:.4f}  (local: 0.4514 → público 0.4630)')
per_hour(P, VAL, 'ridge')

# %% [markdown]
# ## 4. Red: U-Net a 3 km sobre una base (GFS + sesgo, o ridge)
#
# Entradas: ventana GFS t−2 … t+2 (o t−3 … t+3) + GFS del día cada 3 h, hora como one-hot (horas desde el reinicio del WRF),
# relieve y derivados, GFS de t interpolado, flujo pendiente arriba. Opciones: `vap` agrega presión de vapor e y punto de
# rocío Td a las entradas; `loss='lb'` entrena con la métrica oficial (RMSE/S); `amp` = fp16; canales a 3 km `init`/`ridge`.
# `run_jobs` reparte los entrenamientos entre las GPUs disponibles (un hilo por GPU).

# %%
LAT_T = torch.tensor(np.stack([(LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1,
                               (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1], -1)[None], dtype=torch.float32)

class Block(nn.Module):
    def __init__(s, c):
        super().__init__(); s.a = nn.Conv2d(c, c, 3, padding=1); s.b = nn.Conv2d(c, c, 3, padding=1); s.n = nn.GroupNorm(8, c)
    def forward(s, x): return x + s.b(F.gelu(s.n(s.a(F.gelu(x)))))

class Net(nn.Module):
    def __init__(s, nfr, i0, nextra, xstats, w=48, wc=128, nb=3, drop=0.1, nv=4):
        super().__init__(); s.i0 = i0
        s.register_buffer('S', torch.tensor(STATIC)[None]); s.register_buffer('DZ', torch.tensor(DZ)[None])
        s.register_buffer('LAT', LAT_T.clone())                  # malla de muestreo 3 km dentro del GFS (va con el modelo a su GPU)
        mu, sd = xstats
        s.register_buffer('mu_uv', torch.tensor(mu[2:4]).view(1, 2, 1, 1)); s.register_buffer('sd_uv', torch.tensor(sd[2:4]).view(1, 2, 1, 1))
        s.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        s.enc = nn.Sequential(nn.Conv2d(nfr * nv + 24, wc, 3, padding=1), *[Block(wc) for _ in range(nb)], nn.GELU())
        cf = wc + 8 + len(STATIC) + 4 + 1 + nextra
        s.inp = nn.Conv2d(cf, w, 3, padding=1); s.d1 = Block(w)
        s.down1 = nn.Conv2d(w, 2 * w, 3, 2, 1); s.d2 = Block(2 * w)
        s.down2 = nn.Conv2d(2 * w, 2 * w, 3, 2, 1); s.mid = nn.Sequential(Block(2 * w), Block(2 * w))
        s.up2 = nn.Conv2d(4 * w, 2 * w, 3, padding=1); s.u2 = Block(2 * w)
        s.up1 = nn.Conv2d(3 * w, w, 3, padding=1); s.u1 = Block(w)
        s.out = nn.Sequential(nn.Dropout2d(drop), nn.Conv2d(w, 4, 1))
    def forward(s, x, h, extra=None):        # x (B,nfr,17,13,4) normalizado · h (B,) hora entera · extra (B,ne,70,35)
        B = x.shape[0]
        hh = F.one_hot(h, 24).float()[..., None, None].expand(B, 24, 17, 13)
        f = s.enc(torch.cat([x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13), hh], 1))
        g = s.LAT.expand(B, -1, -1, -1)
        g0 = F.grid_sample(x[:, s.i0, ..., :4].permute(0, 3, 1, 2), g, align_corners=True)
        uv = g0[:, 2:4] * s.sd_uv + s.mu_uv
        parts = [F.grid_sample(f, g, align_corners=True), s.S.expand(B, -1, -1, -1), s.static.expand(B, -1, -1, -1),
                 g0, (uv * s.DZ).sum(1, keepdim=True) * 20]
        if extra is not None: parts.append(extra)
        a = s.d1(s.inp(torch.cat(parts, 1))); b = s.d2(s.down1(a)); c = s.mid(s.down2(b))
        b = s.u2(s.up2(torch.cat([F.interpolate(c, size=b.shape[-2:], mode='bilinear'), b], 1)))
        a = s.u1(s.up1(torch.cat([F.interpolate(b, size=a.shape[-2:], mode='bilinear'), a], 1)))
        return s.out(a).permute(0, 2, 3, 1)

def frames_index(cfg):
    idx = [lagidx(l) for l in cfg['lags']]
    if cfg.get('dia'): idx += list((DIA1 if cfg.get('dia_step') == 1 else DIA).T)
    return np.stack(idx, 1)                                     # (N, nfr)

DN = np.asarray((DAY - DAY.min()).days); NDAYS = DN.max() + 1      # número de día calendario de cada fila
_RB_CACHE, _RB_LOCK = {}, None

def recent_bias(avail, W, G):
    """Sesgo WRF − GFS interpolado por píxel y hora, para cada fila, con los días con etiqueta (`avail`) en la ventana
    [día − G − W, día − G). Si la ventana cae después del último día con etiqueta, se usan los últimos W días disponibles
    (así val/test usan el sesgo más reciente que se conoce). Solo usa etiquetas del pasado de `avail`: no hay fuga."""
    key = (int(avail.sum()), W, G)
    with _RB_LOCK:
        if key in _RB_CACHE: return _RB_CACHE[key]
        S = np.zeros((NDAYS, 24, 70, 35, 4), np.float32); C = np.zeros((NDAYS, 24), np.float32)
        Rr = YA - GA
        for i in np.where(avail)[0]: S[DN[i], HA[i]] += Rr[i]; C[DN[i], HA[i]] += 1
        cs = np.concatenate([np.zeros_like(S[:1]), np.cumsum(S, 0)]); cc = np.concatenate([np.zeros_like(C[:1]), np.cumsum(C, 0)])
        del S
        last = DN[avail].max() + 1
        hi = np.clip(np.minimum(DN - G, last), 0, NDAYS); lo = np.clip(hi - W, 0, NDAYS)
        glob_tab = np.stack([Rr[avail & (HA == k)].mean(0) for k in range(24)])
        out = np.empty_like(GA)
        for s0 in range(0, N, 256):
            ii = np.arange(s0, min(N, s0 + 256)); hh = HA[ii]
            sm = cs[hi[ii], hh] - cs[lo[ii], hh]; ct = (cc[hi[ii], hh] - cc[lo[ii], hh])[:, None, None, None]
            out[ii] = np.where(ct > 0, sm / np.maximum(ct, 1), glob_tab[hh])
        del cs
        _RB_CACHE[key] = out
        return out

import threading, queue, traceback
_RB_LOCK = threading.Lock()
INIT_LOCK = threading.Lock()

def train_nn(cfg, phase, seed, device=dev, verbose=True, tag=''):
    """phase 'val': entrena con TRN, devuelve predicción de VAL. phase 'final': entrena con todo el train, predice TEST.
    cfg['loss']: 'sd' = RMSE por variable en unidades del residuo · 'lb' = RMSE/S oficial (la métrica del leaderboard).
    cfg['amp']: precisión mixta fp16 (solo GPU)."""
    if isinstance(phase, tuple):       # ('blk', k): entrena sin el bloque k del train y predice ese bloque (fuera de muestra)
        fit = IS_TR & ~BLKM[phase[1]]; pred_rows = BLKM[phase[1]]
    else:
        fit = TRN if phase == 'val' else IS_TR; pred_rows = VAL if phase == 'val' else TEST
    rk = phase if phase in ('val', 'final') else 'final'      # ridge (ya fuera de bloque) como base/entrada
    if cfg.get('ult'):                 # entrenar solo con los últimos `ult` días con etiqueta
        last = DAY[fit].max(); fit = fit & np.asarray(DAY >= last - pd.Timedelta(days=cfg['ult'] - 1))
    rng = np.random.default_rng(seed)
    dev = device
    use_amp = bool(cfg.get('amp')) and str(dev).startswith('cuda')
    XS = XV if cfg.get('vap') else XA
    mu_x = XS[fit].mean((0, 1, 2)); sd_x = XS[fit].std((0, 1, 2))
    if cfg['base'] == 'ridge':
        B = RG[rk].copy(); B[HA == 0] = R0[rk][HA == 0]     # ridge general, y a las 00 UTC el especialista
    else:
        B = GA.copy()
    if cfg.get('rbase'):               # base = GFS + sesgo de los últimos W días (separación G), en vez del sesgo de todo el train
        B = GA + recent_bias(fit, *cfg['rbase'])
    tab = np.stack([(YA[fit & (HA == k)] - B[fit & (HA == k)]).mean(0) for k in range(24)])   # sesgo por píxel y hora
    B = B + tab[HA]
    SD = (YA[fit] - B[fit]).std((0, 1, 2)).astype(np.float32)
    ymu, ysd = YA[fit].mean((0, 1, 2)), YA[fit].std((0, 1, 2))
    extra = []
    if 'init' in cfg['stack']: extra.append((R0[rk][FIRST] - ymu) / ysd)
    if 'ridge' in cfg['stack']: extra.append((RG[rk] - ymu) / ysd)
    if cfg.get('rin'):                 # sesgo reciente como 4 canales de entrada (la red decide cuánto creerle)
        rb = recent_bias(fit, *cfg['rin']); extra.append((rb - rb[fit].mean((0, 1, 2))) / (rb[fit].std((0, 1, 2)) + 1e-6))
    EX = torch.tensor(np.concatenate(extra, -1).transpose(0, 3, 1, 2), device=dev) if extra else None
    FI = frames_index(cfg)
    Xn = torch.tensor((XS - mu_x) / sd_x, device=dev)
    Bt = torch.tensor(B, device=dev); Yt = torch.tensor(YA, device=dev); SDt = torch.tensor(SD, device=dev)
    Ht = torch.tensor(HA, device=dev).long(); FIt = torch.tensor(FI, device=dev)
    WV = torch.tensor(SD / S_LB if cfg.get('loss') == 'lb' else np.ones(4), dtype=torch.float32, device=dev)
    LW = torch.tensor(cfg.get('lw', (1, 1, 1, 1)), dtype=torch.float32, device=dev)    # (0,0,1,1) = especialista en viento
    with INIT_LOCK:                    # pesos iniciales reproducibles aunque haya 2 hilos (generador de CPU, solo esta semilla)
        torch.default_generator.manual_seed(seed)
        model = Net(FI.shape[1], cfg['lags'].index(0), 0 if EX is None else EX.shape[1], (mu_x, sd_x),
                    cfg['w'], cfg['wc'], cfg['nb'], cfg['drop'], XS.shape[-1])
    model = model.to(dev)
    if str(dev).startswith('cuda'):
        with torch.cuda.device(dev): torch.cuda.manual_seed(seed)     # dropout: generador propio de esta GPU
    ema = copy.deepcopy(model).eval()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    fwd = lambda m, b: m(Xn[FIt[b]], Ht[b], None if EX is None else EX[b])
    itr = np.where(fit)[0]
    if cfg.get('bag'):                 # bagging por días: cada semilla ve otro subconjunto de días
        dd = DAY[itr].values; ud = np.unique(dd); keep = rng.choice(ud, int(len(ud) * cfg['bag']), replace=False)
        itr = itr[np.isin(dd, keep)]
    PW = sim_weights(itr, pred_rows, cfg['sim']) if cfg.get('sim') else None   # muestreo por parecido climático
    if cfg.get('rec'):                 # peso por recencia: cada `rec` días hacia atrás, la mitad de probabilidad de muestreo
        dd = np.asarray((DAY[itr] - DAY[itr].max()).days, float); wr = np.exp(dd * np.log(2) / cfg['rec'])
        PW = wr / wr.sum() if PW is None else PW * wr / (PW * wr).sum()
    bs = cfg['bs']; steps = int(np.ceil(len(itr) / bs))
    def fwd_train(b):
        x = Xn[FIt[b]]
        if cfg.get('noise'): x = x + cfg['noise'] * torch.randn_like(x)     # ruido en el GFS de entrada (regularización)
        return model(x, Ht[b], None if EX is None else EX[b])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg['lr'], total_steps=cfg['epochs'] * steps)
    swa_state, nswa = None, 0
    def predict(m, rows):
        m.eval(); out = []
        with torch.no_grad():
            for s in range(0, len(rows), 128):
                b = torch.tensor(rows[s:s + 128], device=dev)
                out.append((Bt[b] + fwd(m, b) * SDt).cpu().numpy())
        P = np.concatenate(out); P[..., 0] = np.clip(P[..., 0], 0, 100); return P
    def step(b):
        y = (Yt[b] - Bt[b]) / SDt
        with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            out = fwd_train(b)
        per_var = (((out.float() - y) * WV) ** 2).mean((0, 1, 2))
        loss = (per_var.clamp_min(1e-8).sqrt() * LW).sum() / LW.sum()
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip']); scaler.step(opt); scaler.update(); sched.step()
        return loss
    T0 = time.time()
    for ep in range(cfg['epochs']):
        model.train(); t0 = time.time()
        order = rng.choice(itr, len(itr), p=PW) if PW is not None else rng.permutation(itr)
        for s in range(0, len(order), bs):
            b = torch.tensor(order[s:s + bs], device=dev)
            if use_amp and ep == 0 and s == 0:
                try: loss = step(b)
                except Exception as e:         # si fp16 no corre en esta GPU/torch, sigue en fp32
                    print(f'    {tag} AMP falla ({type(e).__name__}: {str(e)[:120]}) → fp32'); use_amp = False
                    scaler = torch.amp.GradScaler('cuda', enabled=False); loss = step(b)
            else:
                loss = step(b)
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()): pe.mul_(cfg['ema']).add_(p, alpha=1 - cfg['ema'])
        if ep + 1 >= cfg['swa']:
            sd_ = {k: v.detach().clone() for k, v in ema.state_dict().items()}
            if swa_state is None: swa_state = sd_
            else:
                for k in swa_state: swa_state[k] += (sd_[k] - swa_state[k]) / (nswa + 1)
            nswa += 1
        if verbose and phase == 'val' and ((ep + 1) % 5 == 0 or ep == cfg['epochs'] - 1):
            print(f'    {tag} época {ep + 1:02d} · loss {loss.item():.3f} · val EMA {score_lb(predict(ema, np.where(VAL)[0]), VAL)[0]:.4f}'
                  f' · {time.time() - t0:.1f}s/época', flush=True)
    final = copy.deepcopy(ema); final.load_state_dict(swa_state)
    P = predict(final, np.where(pred_rows)[0])
    PT = predict(final, np.where(TEST)[0]) if phase == 'val' else None      # test con el modelo de validación
    state = {k: v.detach().cpu() for k, v in final.state_dict().items()}
    del Xn, Bt, Yt, EX, model, ema, final, opt
    if str(dev).startswith('cuda'): torch.cuda.empty_cache()
    aux = dict(tab=tab, SD=SD, ymu=ymu, ysd=ysd, mu_x=mu_x, sd_x=sd_x)    # lo que el producto necesita junto a los pesos
    return dict(P=P, PT=PT, state=state, aux={k: np.asarray(v, np.float32) for k, v in aux.items()}, secs=time.time() - T0)

def run_jobs(jobs, phase):
    """jobs: lista de (config, semilla). Una red por dispositivo a la vez (T4 x2 → 2 en paralelo), las más pesadas primero.
    Devuelve {(config, semilla): dict(P=predicción, PT=test si es validación, state=pesos, secs=segundos)}."""
    cost = lambda c: c['epochs'] * (c['w'] ** 2 + 0.5 * c['wc'] ** 2) * (0.6 if c.get('amp') else 1)
    q = queue.Queue()
    for j in sorted(jobs, key=lambda j: -cost(CONFIGS[j[0]])): q.put(j)
    res, errs = {}, []
    def worker(d):
        while not errs:
            try: job = q.get_nowait(); name, sd = job[:2]; ph = job[2] if len(job) > 2 else phase   # (config, semilla[, fase])
            except queue.Empty: return
            tag = f'[{name} s{sd}{" b%d" % ph[1] if isinstance(ph, tuple) else ""} {d}]'
            try: res[job] = out = train_nn(CONFIGS[name], ph, sd, d, verbose=(ph == 'val'), tag=tag)
            except Exception: errs.append(f'{tag}\n{traceback.format_exc()}'); return
            msg = f'  {tag} {ph if isinstance(ph, str) else "fuera de bloque"} listo en {out["secs"]:.0f}s'
            if ph == 'val': msg += f' · score_lb {score_lb(out["P"], VAL)[0]:.4f}'
            print(msg, flush=True)
    ths = [threading.Thread(target=worker, args=(d,), daemon=True) for d in DEVS]
    for t in ths: t.start()
    for t in ths: t.join()
    if errs: raise RuntimeError('Falló un entrenamiento:\n' + errs[0])
    return res

# %% [markdown]
# ## 5. Experimentos en validación

# %%
RESULTS = []
VALP = {'RG': RG['val'][VAL], 'R0': R0['val'][VAL]}; TESTV = {}
if VALIDAR:
    t0 = time.time()
    VR = run_jobs([(n, sd) for n in CONFIGS for sd in SEEDS_VAL], 'val')
    print(f'validación: {len(VR)} redes en {(time.time() - t0) / 60:.1f} min con {len(DEVS)} dispositivos')
    for name in CONFIGS:
        preds = [VR[(name, sd)]['P'] for sd in SEEDS_VAL]
        VALP[name] = np.mean(preds, 0); TESTV[name] = np.mean([VR[(name, sd)]['PT'] for sd in SEEDS_VAL], 0)
        sc, r = score_lb(VALP[name], VAL)
        RESULTS.append(dict(exp=EXP, modelo=name, score_lb=round(float(sc), 4), **{f'RMSE_{v}': round(float(x), 3) for v, x in zip(VARS, r)},
                            semillas=[round(float(score_lb(p, VAL)[0]), 4) for p in preds],
                            min_por_red=round(np.mean([VR[(name, sd)]['secs'] for sd in SEEDS_VAL]) / 60, 1)))
        print(f'==> {name}: score_lb {sc:.4f} · RMSE {dict(zip(VARS, r.round(3)))} · semillas {RESULTS[-1]["semillas"]}')
        per_hour(VALP[name], VAL, name)
        np.save(f'{OUT}/val_{name}.npy', VALP[name].astype(np.float16))
        np.save(f'{OUT}/testv_{name}.npy', TESTV[name].astype(np.float16))
        if not FINAL:                      # sin modelo final: se guardan los pesos de los modelos de validación
            os.makedirs(f'{OUT}/models', exist_ok=True)
            for sd in SEEDS_VAL: torch.save(VR[(name, sd)]['state'], f'{OUT}/models/{EXP}_{name}_val_s{sd}.pt')
    del VR
np.save(f'{OUT}/val_RG.npy', VALP['RG'].astype(np.float16)); np.save(f'{OUT}/val_R0.npy', VALP['R0'].astype(np.float16))

# %% [markdown]
# ## 5b. Predicciones fuera de bloque en todo el train (solo si `OOF_K` > 0)
#
# El train se parte en `OOF_K` bloques de días seguidos; cada bloque se predice con redes entrenadas sin él.
# Se guarda el error `oof_res_{config}.npy` = WRF − predicción en todas las horas del train (para modelos del error).

# %%
if OOF_K:
    t0 = time.time()
    R_OOF = run_jobs([(n, sd, ('blk', k)) for n in CONFIGS for sd in SEEDS_VAL for k in range(OOF_K)], 'final')
    print(f'fuera de bloque: {len(R_OOF)} redes en {(time.time() - t0) / 60:.1f} min con {len(DEVS)} dispositivos')
    for name in CONFIGS:
        P = np.zeros((NT, 70, 35, 4), np.float32)
        for k in range(OOF_K): P[BLKM[k][:NT]] = np.mean([R_OOF[(name, sd, ('blk', k))]['P'] for sd in SEEDS_VAL], 0)
        sc, r = score_lb(np.concatenate([P, np.zeros((N - NT, 70, 35, 4), np.float32)])[IS_TR], IS_TR)
        sv, _ = score_lb(np.concatenate([P, np.zeros((N - NT, 70, 35, 4), np.float32)])[VAL], VAL)
        print(f'==> {name} fuera de bloque: score_lb todo el train {sc:.4f} · 16–30 jun {sv:.4f} · RMSE {dict(zip(VARS, r.round(3)))}')
        RESULTS.append(dict(exp=EXP, modelo=f'{name}_oof', score_lb=round(float(sc), 4), score_val=round(float(sv), 4)))
        np.save(f'{OUT}/oof_res_{name}.npy', (Ytr - P).astype(np.float16))   # el error es chico: float16 alcanza
    del R_OOF

# %% [markdown]
# ## 6. Mezcla por hora y variable
#
# Para cada hora evaluada (00, 03, …, 21) y variable: pesos por mínimos cuadrados (suman 1) entre los miembros.
# A las 00 UTC el ridge es el especialista R0. El score honesto se mide con validación cruzada en 2 mitades de la validación
# (pesos ajustados en una semana, medidos en la otra); los pesos finales usan las 2 semanas.

# %%
NETS = list(CONFIGS)
def nets_for(v): return [k for k in NETS if CONFIGS[k].get('lw', (1, 1, 1, 1))[v] > 0]   # especialistas: solo sus variables
def members_for(H, v): return nets_for(v) + (['R0'] if H == 0 else ['RG'])

def simplex(M, step=None):
    step = step or (0.05 if M <= 5 else 0.1)          # con muchos miembros, grilla más gruesa (menos sobreajuste)
    k = int(round(1 / step)); out = []
    def rec(pre, left, m):
        if m == 1: out.append(pre + [left]); return
        for i in range(left + 1): rec(pre + [i], left - i, m - 1)
    rec([], k, M); return np.array(out, np.float64) / k

def fit_weights(Pd, rows_mask_val):
    """Pesos ≥ 0 que suman 1, por hora evaluada y variable (búsqueda en grilla con la matriz de errores)."""
    Yv = YA[VAL]; hv = HA[VAL]; Wt = {}
    for H in range(0, 24, 3):
        m = (hv == H) & rows_mask_val; Wt[H] = []
        for v in range(4):
            mem = members_for(H, v); grid = simplex(len(mem))
            E = np.stack([(Pd[k][m][..., v] - Yv[m][..., v]).ravel() for k in mem], 1).astype(np.float64)
            Gm = E.T @ E / len(E); w = grid[np.einsum('gi,ij,gj->g', grid, Gm, grid).argmin()]
            Wt[H].append(dict(zip(mem, w)))
    return Wt

def apply_weights(Pd, Wt, hv):
    out = np.zeros_like(Pd[NETS[0]])
    for H in range(0, 24, 3):
        m = hv == H
        for v in range(4):
            out[m, ..., v] = sum(w * Pd[k][m][..., v] for k, w in Wt[H][v].items())
    for H in set(range(24)) - set(range(0, 24, 3)):   # horas no evaluadas: promedio de redes
        m = hv == H
        for v in range(4): out[m, ..., v] = np.mean([Pd[k][m][..., v] for k in nets_for(v)], 0)
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out

W_FINAL = None
if VALIDAR:
    hv = HA[VAL]; dayv = DAY[VAL]; half = np.asarray(dayv < pd.Timestamp('2024-06-23'))
    cv = np.zeros_like(VALP[NETS[0]])
    for a in (half, ~half):
        Wt = fit_weights(VALP, ~a); cv[a] = apply_weights(VALP, Wt, hv)[a]
    sc_cv, r_cv = score_lb(cv, VAL)
    avg = np.stack([np.mean([VALP[k][..., v] for k in nets_for(v)], 0) for v in range(4)], -1)
    avg0 = avg.copy(); avg0[hv == 0] = VALP['R0'][hv == 0]
    print(f'promedio de redes:                   {score_lb(avg, VAL)[0]:.4f}')
    print(f'promedio de redes + R0 a las 00 UTC: {score_lb(avg0, VAL)[0]:.4f}')
    print(f'mezcla por hora (CV 2 mitades):      {sc_cv:.4f} · RMSE {dict(zip(VARS, r_cv.round(3)))}')
    per_hour(cv, VAL, 'mezcla CV')
    W_FINAL = fit_weights(VALP, np.ones(VAL.sum(), bool))
    for H in (0, 3, 12, 21): print(f'  pesos {H:02d}h:', [{k: round(float(x), 2) for k, x in d.items()} for d in W_FINAL[H]])
    RESULTS += [dict(exp=EXP, modelo='promedio_redes+R0', score_lb=round(float(score_lb(avg0, VAL)[0]), 4)),
                dict(exp=EXP, modelo='mezcla_hora_CV', score_lb=round(float(sc_cv), 4), **{f'RMSE_{v}': round(float(x), 3) for v, x in zip(VARS, r_cv)})]
    print(pd.DataFrame(RESULTS).to_string())

# %% [markdown]
# ## 7. Modelo final (todo el train) → test → submission.csv

# %%
TESTP = {'RG': RG['final'][TEST], 'R0': R0['final'][TEST]}
os.makedirs(f'{OUT}/models', exist_ok=True)
if (FINAL or not VALIDAR) and not OOF_K:
    t0 = time.time()
    FR = run_jobs([(n, sd) for n in CONFIGS for sd in SEEDS_FINAL], 'final')
    print(f'final: {len(FR)} redes en {(time.time() - t0) / 60:.1f} min con {len(DEVS)} dispositivos')
    PROD = {f'{m}_{k}': np.asarray(v) for m in ('RG', 'R0') for k, v in KEEP[m].items()}   # todo lo del producto, en un .npz
    for name in CONFIGS:
        TESTP[name] = np.mean([FR[(name, sd)]['P'] for sd in SEEDS_FINAL], 0)
        np.save(f'{OUT}/test_{name}.npy', TESTP[name].astype(np.float16))
        for sd in SEEDS_FINAL: torch.save(FR[(name, sd)]['state'], f'{OUT}/models/{EXP}_{name}_s{sd}.pt')
        PROD.update({f'{name}_{k}': v for k, v in FR[(name, SEEDS_FINAL[0])]['aux'].items()})   # igual en las 3 semillas
    del FR
    np.savez_compressed(f'{OUT}/producto_{EXP}.npz', **PROD)
    print(f'producto_{EXP}.npz: {len(PROD)} arreglos · {os.path.getsize(f"{OUT}/producto_{EXP}.npz") / 1e6:.0f} MB')

    def ridge_apply(k, Fx, shared):
        """El ridge con los coeficientes guardados, en numpy (la misma cuenta que hará el producto con GFS nuevo)."""
        out = np.empty(Fx.shape[:3] + (4,), np.float32)
        for i in range(70):
            Z = Fx[:, i]
            if shared is not None: Z = np.concatenate([Z, np.broadcast_to(shared[:, None], (len(Z), 35, shared.shape[1]))], -1)
            Z = (Z - k['mz'][i]) / k['sz'][i]
            out[:, i] = np.einsum('npf,pfv->npv', Z, k['W'][i, :, :-1]) + k['W'][i, :, -1]
        out[..., 0] = np.clip(out[..., 0], 0, 100); return out
    kg, k0 = KEEP['RG'], KEEP['R0']
    rg = np.where(TEST)[0][::50]; r0 = np.where(TEST & (HA == 0))[0][::5]
    PCt = ((XA[rg].reshape(len(rg), -1) - kg['pca_mu']) / kg['pca_sd']) @ kg['pca_V'].T / kg['pca_S'] * np.sqrt(kg['pca_n'])
    dg = np.abs(ridge_apply(kg, F_GLOBAL[rg], np.concatenate([np.eye(24)[HA[rg]], PCt], 1).astype(np.float32)) - RG['final'][rg]).max(0)
    F0 = np.concatenate([GA[r0], neigh((XA[r0] - k0['x_mu']) / k0['x_sd'], 1)], -1)
    d0 = np.abs(ridge_apply(k0, F0, None) - R0['final'][r0]).max(0)
    print('chequeo ridge guardado vs notebook (dif. máx. por variable, debe ser ~0): RG', dg.max((0, 1)).round(4), '· R0', d0.max((0, 1)).round(4))
else:
    print('FINAL = False → el test sale de los modelos de validación (entrenados sin 16–30 jun)')
    TESTP.update(TESTV)
np.save(f'{OUT}/test_RG.npy', TESTP['RG'].astype(np.float16)); np.save(f'{OUT}/test_R0.npy', TESTP['R0'].astype(np.float16))

def write_sub(P, path):
    sample = pd.read_csv(find('sample_submission.csv'))
    pos = {k: i for i, k in enumerate(tte)}; parts = sample['id'].str.split('_', expand=True)
    ti = parts[0].map(pos).values; r = parts[1].astype(int).values; c = parts[2].astype(int).values
    sub = pd.DataFrame({'id': sample['id']})
    for k, v in enumerate(VARS): sub[v] = P[ti, r, c, k].round(3)
    assert not sub.isna().any().any(); sub.to_csv(path, index=False); print('guardado', path, sub.shape)

ht = HA[TEST]
if W_FINAL is not None: write_sub(apply_weights(TESTP, W_FINAL, ht), f'{OUT}/submission.csv')   # mezcla por hora
if all(k in TESTP for k in NETS) and NETS:
    avg_t = np.stack([np.mean([TESTP[k][..., v] for k in nets_for(v)], 0) for v in range(4)], -1); avg_t[ht == 0] = TESTP['R0'][ht == 0]
    write_sub(avg_t, f'{OUT}/submission_promedio_R0.csv')                                    # alternativa simple
# (las predicciones de test de cada red quedan en test_*.npy: la mezcla con otros EXP se arma fuera del notebook)
json.dump(dict(exp=EXP, descripcion=DESCRIPCION, configs=CONFIGS, resultados=RESULTS,
               pesos={str(H): [{k: float(x) for k, x in d.items()} for d in W_FINAL[H]] for H in (W_FINAL or {})},
               minutos=round((time.time() - T_START) / 60, 1)), open(f'{OUT}/resultados_{EXP}.json', 'w'), indent=1, default=str)
print(f'listo en {(time.time() - T_START) / 60:.1f} min')

# %% [markdown]
# ## 8. Paquete para descargar
#
# Todo lo que hace falta para mezclar con otros EXP (predicciones de validación y test + resultados) en un solo .zip.
# Con el modelo final van también los pesos de cada red (`models/*.pt`) y `producto_{EXP}.npz` (ridge, sesgo por píxel
# y hora, normalización): es lo que carga el producto para predecir con un GFS nuevo.
# En el editor interactivo: panel derecho → Output → `/kaggle/working` → este .zip → ⋮ → Download.

# %%
import zipfile
if os.environ.get('PRIME_ZIP', '1') == '1':
  ZIP = f'{OUT}/{EXP}_resultados.zip'
  with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_STORED) as z:
      for f in sorted(glob.glob(f'{OUT}/*.npy') + glob.glob(f'{OUT}/*.json') + glob.glob(f'{OUT}/producto_*.npz')):
          z.write(f, os.path.basename(f))
      for f in sorted(glob.glob(f'{OUT}/models/{EXP}_*.pt')): z.write(f, 'models/' + os.path.basename(f))   # pesos de las redes
  print('para descargar:', ZIP, f'· {os.path.getsize(ZIP) / 1e6:.0f} MB')
