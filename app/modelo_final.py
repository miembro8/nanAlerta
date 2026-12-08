"""
PUCPandas · Modelo final de downscaling: GFS (17×13, ~27 km) → mapas WRF (70×35, 3 km).

Es el mismo modelo de nuestra submission final de Kaggle (0.50661 en el leaderboard público):

    final = 0.6 × modelo del equipo + 0.4 × PucpPandaPrime

    - Modelo del equipo: 5 recetas (CNN, U-Net ×3, Transformer) × 3 semillas = 15 redes, promediadas;
      a las 00 UTC, 0.7 × ridge lineal + 0.3 × redes.
    - PucpPandaPrime: 7 variantes de U-Net × 3 semillas = 21 redes + 2 ridge por píxel, mezcladas con pesos
      por hora y variable; después, cada hora se alisa con sus vecinas.

La submission suma además una corrección de sesgo δ (`predecir(..., sesgo=True)`): el error medio de Prime en las dos
últimas semanas del train, que se apaga en 35 días desde el 1 de julio de 2024. Para fechas posteriores vale 0.

Uso:
    from modelo_final import ModeloFinal
    modelo = ModeloFinal()                   # carga models/ y data/static.npz (repositorio)
    modelo = ModeloFinal('modelo_final.pt')  # o todo desde un solo archivo (pesos + relieve)
    Y = modelo.predecir(X, times)            # X (N,17,13,4): RH %, T K, U, V m/s · times 'YYYYMMDDHH' UTC
                                             # Y (N,70,35,4), mismas unidades, FILA 0 = SUR

X debe venir en horas seguidas: el modelo mira el GFS de las horas vecinas (t−3 … t+3) y de todo el día UTC.
Para un pronóstico, pide el GFS desde las 00 UTC del primer día (ver `horas_pasadas_necesarias`).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path('.')
VARS = ['RH', 'T', 'U', 'V']
PESO_EQUIPO = 0.6


def _hora(times):
    return np.array([int(str(x)[-2:]) for x in times])


def horas_pasadas_necesarias(ahora_utc_hora):
    """Horas pasadas a pedir a Open-Meteo para que el primer día empiece a las 00 UTC (más 3 de margen)."""
    return int(ahora_utc_hora) + 3


# ═════════════════════════════════════════════════════════════════════════════
# 1. MODELO DEL EQUIPO (mismo código que el notebook del equipo)
# ═════════════════════════════════════════════════════════════════════════════
class Bloque(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.a = nn.Conv2d(c, c, 3, padding=1); s.b = nn.Conv2d(c, c, 3, padding=1); s.n = nn.GroupNorm(8, c)

    def forward(s, x): return x + s.b(F.gelu(s.n(s.a(F.gelu(x)))))


class Lector(nn.Module):
    def __init__(s, n_fotos, media, desv, simple, geo):
        super().__init__()
        s.simple = simple; s.estirar = geo['estirar']
        relieve = geo['relieve'][:6] if simple else geo['relieve']
        guardar = lambda nombre, v: s.register_buffer(nombre, torch.tensor(v, dtype=torch.float32), persistent=False)
        guardar('relieve', relieve[None]); guardar('pendiente', geo['pendiente'][None])
        guardar('media_uv', media[2:4].reshape(1, 2, 1, 1)); guardar('desv_uv', desv[2:4].reshape(1, 2, 1, 1))
        s.mapa_propio = nn.Parameter(torch.zeros(1, 8, 70, 35))
        entra = 4 * n_fotos + (2 if simple else 24)
        if simple: s.leer = nn.Sequential(nn.Conv2d(entra, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        else:      s.leer = nn.Sequential(nn.Conv2d(entra, 128, 3, padding=1), Bloque(128), Bloque(128), Bloque(128), nn.GELU())
        s.canales = 64 + 8 + 6 + 4 if simple else 128 + 8 + 12 + 4 + 1

    def forward(s, x, h):
        n = len(x)
        if s.simple: reloj = torch.stack([torch.sin(2 * np.pi * h / 24), torch.cos(2 * np.pi * h / 24)], 1)
        else:        reloj = F.one_hot(h.long(), 24).float()
        reloj = reloj[..., None, None].expand(-1, -1, 17, 13)
        leido = s.leer(torch.cat([x.permute(0, 1, 4, 2, 3).reshape(n, -1, 17, 13), reloj], 1))
        ahora = s.estirar(x[:, 2].permute(0, 3, 1, 2))
        partes = [s.estirar(leido), s.relieve.expand(n, -1, -1, -1), s.mapa_propio.expand(n, -1, -1, -1), ahora]
        if not s.simple:
            viento = ahora[:, 2:4] * s.desv_uv + s.media_uv
            partes.append((viento * s.pendiente).sum(1, keepdim=True) * 20)
        return torch.cat(partes, 1)


class CNN(nn.Module):
    def __init__(s, lector):
        super().__init__(); s.lector = lector
        s.dibujar = nn.Sequential(nn.Conv2d(lector.canales, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 4, 1))

    def forward(s, x, h): return s.dibujar(s.lector(x, h)).permute(0, 2, 3, 1)


class UNet(nn.Module):
    def __init__(s, lector, w=48):
        super().__init__(); s.lector = lector
        s.entrada = nn.Conv2d(lector.canales, w, 3, padding=1); s.b1 = Bloque(w)
        s.baja1 = nn.Conv2d(w, 2 * w, 3, 2, 1); s.b2 = Bloque(2 * w)
        s.baja2 = nn.Conv2d(2 * w, 2 * w, 3, 2, 1); s.fondo = nn.Sequential(Bloque(2 * w), Bloque(2 * w))
        s.sube2 = nn.Conv2d(4 * w, 2 * w, 3, padding=1); s.b3 = Bloque(2 * w)
        s.sube1 = nn.Conv2d(3 * w, w, 3, padding=1); s.b4 = Bloque(w)
        s.salida = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(w, 4, 1))

    def forward(s, x, h):
        agrandar = lambda chico, modelo: F.interpolate(chico, size=modelo.shape[-2:], mode='bilinear')
        a = s.b1(s.entrada(s.lector(x, h)))
        b = s.b2(s.baja1(a))
        c = s.fondo(s.baja2(b))
        b = s.b3(s.sube2(torch.cat([agrandar(c, b), b], 1)))
        a = s.b4(s.sube1(torch.cat([agrandar(b, a), a], 1)))
        return s.salida(a).permute(0, 2, 3, 1)


class Atencion(nn.Module):
    def __init__(s, c, corrimiento):
        super().__init__(); s.corrimiento = corrimiento
        s.n1 = nn.LayerNorm(c); s.atencion = nn.MultiheadAttention(c, 4, batch_first=True)
        s.n2 = nn.LayerNorm(c); s.mezcla = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        s.posicion = nn.Parameter(torch.zeros(4, 49, 49))

    def forward(s, x):
        n, c, alto, ancho = x.shape; k = s.corrimiento
        v = torch.roll(x.permute(0, 2, 3, 1), (-k, -k), (1, 2))
        v = v.reshape(n, alto // 7, 7, ancho // 7, 7, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, 49, c)
        q = s.n1(v)
        v = v + s.atencion(q, q, q, attn_mask=s.posicion.repeat(len(v), 1, 1), need_weights=False)[0]
        v = v + s.mezcla(s.n2(v))
        v = v.reshape(n, alto // 7, ancho // 7, 7, 7, c).permute(0, 1, 3, 2, 4, 5).reshape(n, alto, ancho, c)
        return torch.roll(v, (k, k), (1, 2)).permute(0, 3, 1, 2)


class GrupoAtencion(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.bloques = nn.Sequential(Atencion(c, 0), Atencion(c, 3)); s.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(s, x): return x + s.conv(s.bloques(x))


class Transformer(nn.Module):
    def __init__(s, lector, w=64):
        super().__init__(); s.lector = lector
        s.entrada = nn.Conv2d(lector.canales, w, 3, padding=1)
        s.cuerpo = nn.Sequential(*[GrupoAtencion(w) for _ in range(4)])
        s.despues = nn.Conv2d(w, w, 3, padding=1)
        s.salida = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(w, 4, 1))

    def forward(s, x, h):
        a = s.entrada(s.lector(x, h))
        return s.salida(a + s.despues(s.cuerpo(a))).permute(0, 2, 3, 1)


RECETAS = {
    'cnn':         dict(red=CNN, usa_gfs=False, dia=None),
    'unet':        dict(red=UNet, usa_gfs=True, dia=None),
    'unet_inicio': dict(red=UNet, usa_gfs=True, dia='inicio'),
    'unet_dia':    dict(red=UNet, usa_gfs=True, dia='completo'),
    'transformer': dict(red=Transformer, usa_gfs=True, dia='completo'),
}


class _Equipo:
    def __init__(s, static, modelo, ridge, dev):
        s.dev = dev
        lat_g, lon_g, lat_w, lon_w, altura = (static[k] for k in ('gfs_lats', 'gfs_lons', 'wrf_lats', 'wrf_lons', 'dem'))
        LAT, LON = np.meshgrid(lat_w, lon_w, indexing='ij')
        gy = (LAT - lat_g[0]) / (lat_g[-1] - lat_g[0]) * 2 - 1
        gx = (LON - lon_g[0]) / (lon_g[-1] - lon_g[0]) * 2 - 1
        s.PUNTOS = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
        normal = lambda a: (a - a.mean()) / a.std()
        def suavizar(a, k): return pd.DataFrame(a).rolling(k, center=True, min_periods=1).mean().T.rolling(k, center=True, min_periods=1).mean().T.values
        sube_norte, sube_este = np.gradient(altura)
        orientacion = np.arctan2(sube_norte, sube_este)
        curvatura = np.gradient(sube_este, axis=1) + np.gradient(sube_norte, axis=0)
        relieve = np.stack([normal(altura), normal(sube_este), normal(sube_norte), normal(LAT), normal(LON),
                            normal(altura - suavizar(altura, 5)), *[normal(altura - suavizar(altura, k)) for k in (7, 15, 31)],
                            np.sin(orientacion), np.cos(orientacion), normal(curvatura)])
        s.geo = dict(relieve=relieve, pendiente=np.stack([sube_este, sube_norte]) / 3000.0, estirar=s.estirar)
        s.modelo = modelo
        s.ridge = {k: np.asarray(v) for k, v in ridge.items()}
        s.redes = {}
        for nombre, guardado in s.modelo.items():
            media, desv = guardado['media'].numpy(), guardado['desv'].numpy(); r = RECETAS[nombre]; lista = []
            for pesos in guardado['redes']:
                n_fotos = 5 + {None: 0, 'inicio': 2, 'completo': 8}[r['dia']]
                red = r['red'](Lector(n_fotos, media, desv, simple=r['red'] is CNN, geo=s.geo)).to(dev)
                red.load_state_dict({k: v.float() for k, v in pesos.items()}); red.eval(); lista.append(red)
            s.redes[nombre] = lista

    def estirar(s, m):
        return F.grid_sample(m, s.PUNTOS.expand(len(m), -1, -1, -1), align_corners=True)

    def estirar_gfs(s, X):
        with torch.no_grad():
            return np.concatenate([s.estirar(torch.tensor(X[a:a + 256], device=s.dev).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).cpu().numpy()
                                   for a in range(0, len(X), 256)])

    @staticmethod
    def ventana(X, t):
        fechas = pd.to_datetime(t, format='%Y%m%d%H'); fila = {f: i for i, f in enumerate(fechas)}
        return np.stack([[X[fila.get(f + pd.Timedelta(hours=d), i)] for d in (-2, -1, 0, 1, 2)] for i, f in enumerate(fechas)])

    @staticmethod
    def fotos_del_dia(X, t, tipo):
        h = _hora(t); dia = np.array([str(f)[:8] for f in t]); salida = []
        for i in range(len(t)):
            del_dia = np.where(dia == dia[i])[0]
            if tipo == 'inicio':
                hasta_t = del_dia[h[del_dia] <= h[i]]
                salida.append([X[hasta_t[0]], X[hasta_t].mean(0)])
            else:
                salida.append([X[del_dia[np.abs(h[del_dia] - k).argmin()]] for k in range(0, 24, 3)])
        return np.array(salida)

    def armar_entrada(s, X, t, tipo):
        v = s.ventana(X, t)
        return v if tipo is None else np.concatenate([v, s.fotos_del_dia(X, t, tipo)], 1)

    def predecir(s, X, t):
        G = s.estirar_gfs(X); h = _hora(t); por_receta = []
        for nombre, redes in s.redes.items():
            r = RECETAS[nombre]; g = s.modelo[nombre]
            media, desv, tabla, escala = [g[k].numpy() for k in ('media', 'desv', 'tabla', 'escala')]
            borrador = tabla[h] + (G if r['usa_gfs'] else 0)
            entrada, respuestas = s.armar_entrada(X, t, r['dia']), []
            for red in redes:
                with torch.no_grad():
                    corr = np.concatenate([red(torch.tensor((entrada[a:a + 64] - media) / desv, dtype=torch.float32, device=s.dev),
                                               torch.tensor(h[a:a + 64], device=s.dev).float()).cpu().numpy() for a in range(0, len(X), 64)])
                p = borrador + corr * escala; p[..., 0] = p[..., 0].clip(0, 100)
                respuestas.append(p)
            por_receta.append(np.mean(respuestas, 0))
        pred = np.mean(por_receta, 0)
        a00 = h == 0                                          # retoque lineal de las 00 UTC
        if a00.any():
            R = s.ridge; n = (X - R['media']) / R['desv']; i = np.arange(len(X))
            tres = np.concatenate([n[np.maximum(i - 1, 0)], n, n[np.minimum(i + 1, len(X) - 1)]], -1).reshape(len(X), -1)
            lineal = G[a00] + (tres[a00] @ R['A'].T @ R['coef'] + R['promedio']).reshape(-1, 70, 35, 4)
            pred[a00] = R['PESO_LINEAL'] * lineal + (1 - R['PESO_LINEAL']) * pred[a00]
        pred[..., 0] = pred[..., 0].clip(0, 100)
        return pred.astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# 2. PUCPPANDAPRIME (mismo código que prime/PucpPandaPrime.py)
# ═════════════════════════════════════════════════════════════════════════════
class Block(nn.Module):
    def __init__(s, c):
        super().__init__(); s.a = nn.Conv2d(c, c, 3, padding=1); s.b = nn.Conv2d(c, c, 3, padding=1); s.n = nn.GroupNorm(8, c)

    def forward(s, x): return x + s.b(F.gelu(s.n(s.a(F.gelu(x)))))


class Net(nn.Module):
    """U-Net de Prime. Los mapas fijos (relieve S, pendiente DZ, malla LAT, mu_uv, sd_uv) vienen dentro del .pt."""
    def __init__(s, nfr, i0, nextra, w=48, wc=128, nb=3, drop=0.1, nv=4):
        super().__init__(); s.i0 = i0
        s.register_buffer('S', torch.zeros(1, 12, 70, 35)); s.register_buffer('DZ', torch.zeros(1, 2, 70, 35))
        s.register_buffer('LAT', torch.zeros(1, 70, 35, 2))
        s.register_buffer('mu_uv', torch.zeros(1, 2, 1, 1)); s.register_buffer('sd_uv', torch.ones(1, 2, 1, 1))
        s.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        s.enc = nn.Sequential(nn.Conv2d(nfr * nv + 24, wc, 3, padding=1), *[Block(wc) for _ in range(nb)], nn.GELU())
        cf = wc + 8 + 12 + 4 + 1 + nextra
        s.inp = nn.Conv2d(cf, w, 3, padding=1); s.d1 = Block(w)
        s.down1 = nn.Conv2d(w, 2 * w, 3, 2, 1); s.d2 = Block(2 * w)
        s.down2 = nn.Conv2d(2 * w, 2 * w, 3, 2, 1); s.mid = nn.Sequential(Block(2 * w), Block(2 * w))
        s.up2 = nn.Conv2d(4 * w, 2 * w, 3, padding=1); s.u2 = Block(2 * w)
        s.up1 = nn.Conv2d(3 * w, w, 3, padding=1); s.u1 = Block(w)
        s.out = nn.Sequential(nn.Dropout2d(drop), nn.Conv2d(w, 4, 1))

    def forward(s, x, h, extra=None):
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


class _Prime:

    def __init__(s, static, prime, dev):
        s.dev = dev
        glat, glon, wlat, wlon = (static[k] for k in ('gfs_lats', 'gfs_lons', 'wrf_lats', 'wrf_lons'))
        fy = (wlat - glat[0]) / (glat[1] - glat[0]); fx = (wlon - glon[0]) / (glon[1] - glon[0])
        s.y0 = np.floor(fy).astype(int); s.x0 = np.floor(fx).astype(int)
        s.wy = (fy - s.y0).astype(np.float32); s.wx = (fx - s.x0).astype(np.float32)
        s.cfg, s.mezcla = prime['configs'], prime['mezcla']
        z = {k: np.asarray(v) for k, v in prime['producto'].items()}
        s.k = {m: {k[len(m) + 1:]: v for k, v in z.items() if k.startswith(m + '_')} for m in ['RG', 'R0', *s.cfg]}
        s.redes = {}
        for nombre, c in s.cfg.items():
            nfr = len(c['lags']) + (8 if c.get('dia') else 0); nextra = 4 * len(c.get('stack', ()))
            lista = []
            for estado in prime['redes'][nombre]:
                red = Net(nfr, c['lags'].index(0), nextra, c['w'], c['wc'], c['nb'], c['drop'], 6 if c.get('vap') else 4)
                red.load_state_dict(estado); lista.append(red.to(dev).eval())
            s.redes[nombre] = lista

    def interp(s, A):
        WY = s.wy[None, :, None, None]; WX = s.wx[None, None, :, None]
        a = A[:, s.y0]; b = A[:, s.y0 + 1]
        return (a[:, :, s.x0] * (1 - WY) * (1 - WX) + a[:, :, s.x0 + 1] * (1 - WY) * WX
                + b[:, :, s.x0] * WY * (1 - WX) + b[:, :, s.x0 + 1] * WY * WX).astype(np.float32)

    def neigh(s, A, r=1):
        return np.concatenate([A[:, np.clip(s.y0 + dy, 0, 16)][:, :, np.clip(s.x0 + dx, 0, 12)]
                               for dy in range(-r, 2 + r) for dx in range(-r, 2 + r)], -1)

    @staticmethod
    def ridge_apply(k, Fx, shared):
        out = np.empty(Fx.shape[:3] + (4,), np.float32)
        for i in range(70):
            Z = Fx[:, i]
            if shared is not None: Z = np.concatenate([Z, np.broadcast_to(shared[:, None], (len(Z), 35, shared.shape[1]))], -1)
            Z = (Z - k['mz'][i]) / k['sz'][i]
            out[:, i] = np.einsum('npf,pfv->npv', Z, k['W'][i, :, :-1]) + k['W'][i, :, -1]
        out[..., 0] = np.clip(out[..., 0], 0, 100); return out

    def miembros(s, XA, times):
        """Predicción de cada miembro de la mezcla: las 7 configuraciones (promedio de 3 semillas), RG y R0."""
        N = len(XA); TS = pd.to_datetime(times, format='%Y%m%d%H'); POS = {k: i for i, k in enumerate(TS)}
        HA = np.asarray(TS.hour)
        lagidx = lambda lag: np.array([POS.get(k - pd.Timedelta(hours=lag), i) for i, k in enumerate(TS)])
        GA = s.interp(XA)
        DAYROWS = pd.Series(np.arange(N)).groupby(TS.normalize()).apply(np.array)
        DM = np.empty_like(GA); I0 = np.empty_like(GA); ACC = np.empty_like(GA); FIRST = np.empty(N, int); DIA = np.empty((N, 8), int)
        for _, ids in DAYROWS.items():
            DM[ids] = GA[ids].mean(0); I0[ids] = GA[ids[0]]; FIRST[ids] = ids[0]
            ACC[ids] = np.cumsum(GA[ids], 0) / np.arange(1, len(ids) + 1)[:, None, None, None]
            hh = HA[ids]; DIA[ids] = [ids[np.abs(hh - H).argmin()] for H in range(0, 24, 3)]
        ang = 2 * np.pi * HA / 24
        HARM = np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], 1).astype(np.float32)
        F_GLOBAL = np.concatenate([GA[lagidx(l)] for l in (3, 1, 0, -1, -3)] + [DM, I0, ACC,
                                   (GA[..., None] * HARM[:, None, None, None, :]).reshape(N, 70, 35, -1)], -1)
        kg, k0 = s.k['RG'], s.k['R0']
        PC = ((XA.reshape(N, -1) - kg['pca_mu']) / kg['pca_sd']) @ kg['pca_V'].T / kg['pca_S'] * np.sqrt(kg['pca_n'])
        P = {'RG': s.ridge_apply(kg, F_GLOBAL, np.concatenate([np.eye(24)[HA], PC], 1).astype(np.float32)),
             'R0': s.ridge_apply(k0, np.concatenate([GA, s.neigh((XA - k0['x_mu']) / k0['x_sd'], 1)], -1), None)}
        _T = XA[..., 1] - 273.15
        _es = 6.112 * np.exp(17.67 * _T / (_T + 243.5)); _e = np.clip(XA[..., 0], 1, 100) / 100 * _es
        _Td = 243.5 * np.log(_e / 6.112) / (17.67 - np.log(_e / 6.112))
        XV = np.concatenate([XA, _e[..., None], _Td[..., None]], -1).astype(np.float32)
        Ht = torch.tensor(HA, device=s.dev).long()
        for nombre, c in s.cfg.items():
            a = s.k[nombre]; XS = XV if c.get('vap') else XA
            Xn = torch.tensor((XS - a['mu_x']) / a['sd_x'], dtype=torch.float32, device=s.dev)
            FI = np.stack([lagidx(l) for l in c['lags']] + (list(DIA.T) if c.get('dia') else []), 1)
            extra = []
            if 'init' in c.get('stack', ()): extra.append((P['R0'][FIRST] - a['ymu']) / a['ysd'])
            if 'ridge' in c.get('stack', ()): extra.append((P['RG'] - a['ymu']) / a['ysd'])
            EX = torch.tensor(np.concatenate(extra, -1).transpose(0, 3, 1, 2), dtype=torch.float32, device=s.dev) if extra else None
            B = GA + a['tab'][HA]; preds = []
            for red in s.redes[nombre]:
                out = []
                with torch.no_grad():
                    for i in range(0, N, 64):
                        b = torch.arange(i, min(N, i + 64), device=s.dev)
                        fi = torch.tensor(FI[i:i + 64], device=s.dev)
                        out.append(red(Xn[fi], Ht[b], None if EX is None else EX[b]).cpu().numpy())
                p = B + np.concatenate(out) * a['SD']; p[..., 0] = np.clip(p[..., 0], 0, 100); preds.append(p)
            P[nombre] = np.mean(preds, 0).astype(np.float32)
        return P

    def mezclar(s, P, times):
        return mezclar_miembros(P, times, s.mezcla)


# ═════════════════════════════════════════════════════════════════════════════
# 3. MEZCLA DE PRIME Y CORRECCIÓN DE SESGO (las usan el entrenamiento y la submission)
# ═════════════════════════════════════════════════════════════════════════════
def _config(m):
    return m if m in ('RG', 'R0') else m.split('_', 1)[-1]                     # 'EXP03_b16' → 'b16'


def _vecinas(TS):
    """Filas de t−1 h y t+1 h dentro del mismo día UTC (sin cruzar el reinicio de las 00 UTC); si falta, la misma fila."""
    pos = {k: i for i, k in enumerate(TS)}; h1 = pd.Timedelta(hours=1)
    prv = np.array([pos.get(k - h1, i) if k.hour > 0 else i for i, k in enumerate(TS)])
    nxt = np.array([pos.get(k + h1, i) if k.hour < 23 else i for i, k in enumerate(TS)])
    return prv, nxt


def mezclar_miembros(P, times, mezcla):
    """P: dict miembro → (N,70,35,4). Pesos por hora evaluada y variable; en las demás horas, promedio de las redes
    elegibles. Después, cada hora se alisa con sus vecinas: (1−2a)·t + a·(t−1 h) + a·(t+1 h), salvo las 00 UTC."""
    TS = pd.to_datetime(np.asarray(times).astype(str), format='%Y%m%d%H'); HA = np.asarray(TS.hour)
    eleg = mezcla['elegibles']; P = {k: P[k] if k in P else P[_config(k)] for k in [*eleg, 'RG', 'R0']}
    out = np.stack([np.mean([P[m][..., v] for m in eleg if eleg[m][v]], 0) for v in range(4)], -1)
    for clave, w in mezcla['pesos'].items():
        H, var = int(clave[:2]), VARS.index(clave[3:]); m = HA == H
        if m.any(): out[m, ..., var] = sum(x * P[k][m][..., var] for k, x in w.items())
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    a = mezcla['suave']
    if a > 0:
        prv, nxt = _vecinas(TS)
        Q = (1 - 2 * a) * out + a * (out[prv] + out[nxt]); Q[HA == 0] = out[HA == 0]
        Q[..., 0] = np.clip(Q[..., 0], 0, 100); out = Q
    return out.astype(np.float32)


S_LB = np.array([25.360, 2.0652, 2.6776, 2.0876])     # denominadores oficiales de la métrica de Kaggle


def _greedy(E, pasos):
    """Selección greedy con reemplazo (Caruana): suma de a 1/pasos el miembro que más baja el error cuadrático."""
    G = E.T @ E / len(E); M = E.shape[1]; c = np.zeros(M)
    for it in range(1, pasos + 1):
        mejor = min(range(M), key=lambda j: (lambda w: w @ G @ w)((c + np.eye(M)[j]) / it)); c[mejor] += 1
    return c / pasos


def _simplex(M, paso):
    k = int(round(1 / paso)); out = []
    def rec(pre, resto, m):
        if m == 1: out.append(pre + [resto]); return
        for i in range(resto + 1): rec(pre + [i], resto - i, m - 1)
    rec([], k, M); return np.array(out, np.float64) / k


def _pesos(E, paso):
    """Pesos ≥ 0 que suman 1 y minimizan el error cuadrático de la mezcla: grilla completa si hay ≤ 6 miembros, si no greedy."""
    M = E.shape[1]
    if M > 6: return _greedy(E, int(round(1 / paso)))
    g = _simplex(M, paso); G = E.T @ E / len(E); return g[np.einsum('gi,ij,gj->g', g, G, g).argmin()]


def ajustar_mezcla(V, Yv, tv, suave=0.2, tolerancia=1.15):
    """Pesos de la mezcla de Prime a partir de las predicciones de validación (16–30 jun).
    V: dict miembro → (N,70,35,4), con las redes y los ridge 'RG' (general) y 'R0' (00 UTC). Yv: WRF real. tv: times.
    - Una red entra en una variable solo si su RMSE ahí es ≤ tolerancia × el de la mejor red (elegibles).
    - 03…21 UTC: mismos pesos para todas esas horas, entre las redes elegibles y RG.
    - 00 UTC: pesos propios, entre las redes elegibles y R0 (el WRF arranca cada día desde el GFS a esa hora)."""
    hv = _hora(tv); e3 = hv % 3 == 0
    redes = [k for k in V if k not in ('RG', 'R0')]
    rmse = {k: np.sqrt(((V[k][e3] - Yv[e3]) ** 2).mean((0, 1, 2))) for k in redes}
    mejor = np.min([rmse[k] for k in redes], 0)
    eleg = {k: rmse[k] <= tolerancia * mejor for k in redes}
    def miembros(H, v): return [k for k in redes if eleg[k][v]] + (['R0'] if H == 0 else ['RG'])
    def errores(keys, m, v): return np.stack([(V[k][m][..., v] - Yv[m][..., v]).ravel() for k in keys], 1).astype(np.float64)
    pesos = {}
    for v in range(4):
        k0 = miembros(0, v); w0 = _pesos(errores(k0, hv == 0, v), 0.1)
        k3 = miembros(3, v)
        E = np.concatenate([errores(k3, e3 & (hv == h), v) for h in range(3, 24, 3)])
        w3 = _pesos(E, 0.05 if len(k3) <= 5 else 0.1)
        for H in range(0, 24, 3):
            keys, w = (k0, w0) if H == 0 else (k3, w3)
            pesos[f'{H:02d}_{VARS[v]}'] = {k: round(float(x), 6) for k, x in zip(keys, w)}
    pesos = {f'{H:02d}_{VARS[v]}': pesos[f'{H:02d}_{VARS[v]}'] for H in range(0, 24, 3) for v in range(4)}
    return dict(metodo='por_variable', suave=suave, horas_no_evaluadas='promedio de las redes elegibles',
                elegibles={k: [bool(x) for x in eleg[k]] for k in redes}, pesos=pesos)


def sesgo_reciente(V, Yv, tv, mezcla):
    """Error medio de la mezcla de Prime en la validación (16–30 jun), por hora evaluada y píxel → (8,70,35,4)."""
    R = Yv - mezclar_miembros(V, tv, mezcla); hv = _hora(tv)
    return np.stack([R[hv == H].mean(0) for H in range(0, 24, 3)]).astype(np.float32)


def corregir_sesgo(Y, times, sesgo, alfa=0.3, decae=35.0, inicio='2024-07-01'):
    """Suma α(d)·sesgo[hora], con α = alfa·max(0, 1 − d/decae) y d = días desde `inicio`. Solo afecta las primeras
    semanas después de la validación (el test de Kaggle); para fechas posteriores α = 0 y no cambia nada."""
    TS = pd.to_datetime(np.asarray(times).astype(str), format='%Y%m%d%H'); HA = np.asarray(TS.hour)
    d = np.asarray((TS.normalize() - pd.Timestamp(inicio)).days, float)
    al = alfa * np.clip(1 - d / decae, 0, 1)
    B = np.zeros((24,) + np.shape(sesgo)[1:], np.float32); B[::3] = sesgo
    Y = Y + al[:, None, None, None] * B[HA]; Y[..., 0] = np.clip(Y[..., 0], 0, 100)
    return Y.astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# 4. MODELO FINAL
# ═════════════════════════════════════════════════════════════════════════════
def cargar_pesos(origen=RAIZ / 'models'):
    """Todos los pesos en un dict: desde la carpeta models/ del repositorio o desde un solo archivo modelo_final.pt."""
    if isinstance(origen, dict): return origen
    origen = Path(origen)
    if origen.is_file():
        return torch.load(origen, map_location='cpu', weights_only=True)
    eq, pr = origen / 'equipo', origen / 'prime'
    cfg = json.load(open(pr / 'configs.json')); z = np.load(pr / 'producto_EXP06.npz')
    leer = lambda f: torch.load(f, map_location='cpu', weights_only=True)
    P = dict(equipo=leer(eq / 'pesos_mejor_modelo.pt'),
             equipo_ridge00={k: torch.tensor(v) for k, v in np.load(eq / 'ridge00_equipo.npz').items()},
             prime=dict(configs=cfg, mezcla=json.load(open(pr / 'mezcla_pesos.json')),
                        producto={k: torch.tensor(z[k]) for k in z.files},
                        redes={n: [leer(pr / f'EXP06_{n}_s{sd}.pt') for sd in (0, 1, 2)] for n in cfg}))
    if (pr / 'sesgo_reciente.npz').exists():
        z = np.load(pr / 'sesgo_reciente.npz')
        P['prime']['sesgo'] = dict(sesgo=torch.tensor(z['sesgo']), alfa=float(z['alfa']), decae=float(z['decae']), inicio=str(z['inicio']))
    return P


def empaquetar(salida='modelo_final.pt', origen=RAIZ / 'models', static=RAIZ / 'data' / 'static.npz'):
    """Junta todos los pesos y el relieve (static.npz) en un solo archivo, para compartir el modelo fácilmente."""
    P = cargar_pesos(origen); st = np.load(static)
    P['static'] = {k: torch.tensor(st[k]) for k in ('dem', 'wrf_lats', 'wrf_lons', 'gfs_lats', 'gfs_lons')}
    torch.save(P, salida); return salida


class ModeloFinal:
    def __init__(s, pesos=RAIZ / 'models', static=None, dispositivo=None):
        """pesos: carpeta models/ del repositorio, el archivo único modelo_final.pt o el dict de `cargar_pesos`.
        static: static.npz de la competencia (si no se da, se usa el que viene dentro de modelo_final.pt
        o data/static.npz del repositorio)."""
        s.dev = dispositivo or ('cuda' if torch.cuda.is_available() else 'cpu')
        P = cargar_pesos(pesos)
        if static is None and 'static' in P: s.static = {k: np.asarray(v) for k, v in P['static'].items()}
        else: s.static = dict(np.load(static or RAIZ / 'data' / 'static.npz'))
        s.equipo = _Equipo(s.static, P['equipo'], P['equipo_ridge00'], s.dev)
        s.prime = _Prime(s.static, P['prime'], s.dev)
        s.sesgo = P['prime'].get('sesgo')

    def pixel(s, lat, lon):
        """(fila, columna) del píxel de 3 km más cercano a un punto (fila 0 = sur)."""
        return int(np.abs(s.static['wrf_lats'] - lat).argmin()), int(np.abs(s.static['wrf_lons'] - lon).argmin())

    def a_3km(s, campo):
        """Lleva un campo de la grilla GFS (N,17,13) o (N,17,13,c) a la de 3 km (N,70,35[,c]) por interpolación bilineal."""
        A = np.asarray(campo, np.float32); un = A.ndim == 3
        B = s.prime.interp(A[..., None] if un else A)
        return B[..., 0] if un else B

    def predecir(s, X, times, partes=False, sesgo=False, fp16=False):
        """X (N,17,13,4) GFS en horas seguidas · times 'YYYYMMDDHH' UTC → (N,70,35,4), fila 0 = sur.
        partes=True devuelve además las predicciones del equipo y de Prime por separado.
        sesgo=True suma la corrección δ de la submission (solo cambia algo entre el 1 de julio y el 4 de agosto de 2024).
        fp16=True redondea cada miembro de Prime a float16 antes de mezclarlos, como se guardaron en Kaggle (para
        reproducir la submission al milésimo; la diferencia es de ~0.001)."""
        X = np.asarray(X, np.float32); times = np.asarray(times).astype(str)
        assert X.shape[1:] == (17, 13, 4), f'X debe ser (N,17,13,4), llegó {X.shape}'
        E = s.equipo.predecir(X, times)
        M = s.prime.miembros(X, times)
        if fp16: M = {k: v.astype(np.float16).astype(np.float32) for k, v in M.items()}
        P = s.prime.mezclar(M, times)
        Y = PESO_EQUIPO * E + (1 - PESO_EQUIPO) * P; Y[..., 0] = np.clip(Y[..., 0], 0, 100)
        if sesgo:
            assert s.sesgo is not None, 'Estos pesos no traen la corrección de sesgo (falta models/prime/sesgo_reciente.npz)'
            d = s.sesgo; Y = corregir_sesgo(Y, times, np.asarray(d['sesgo']), d['alfa'], d['decae'], d['inicio'])
        return (Y, dict(equipo=E, prime=P, miembros_prime=M)) if partes else Y
