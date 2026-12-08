# Ñan Alerta · alerta temprana de huaicos y vías en el Callejón de Huaylas

**Hackathon IA PUCP 2026 · equipo PUCPandas**

**App web:** https://nanalerta.pages.dev · **Video pitch:** [completar] · **Integrantes:** [completar]

*Ñan* es «camino» en quechua. En temporada de lluvias los huaicos cortan la carretera Huaraz – Caraz (PE-3N) y los
accesos a Llanganuco y Chacas. Ñan Alerta da un semáforo por quebrada y por tramo de vía para las próximas 72 horas,
hora por hora. Sirve para transportistas, municipios y Defensa Civil, y operadores turísticos.

## Por qué hace falta el modelo de 3 km

En la Cordillera Blanca la misma tormenta puede caer como **nieve** en la parte alta de una cuenca, donde se queda, o
como **lluvia**, que baja de inmediato por la quebrada. Lo decide la temperatura en cada punto, y en estas montañas
cambia unos 6 °C cada 1 000 m. El GFS de 27 km promedia valles y cumbres. Nuestro modelo baja la temperatura, la
humedad y el viento a 3 km, y con eso calcula qué parte de la lluvia de cada cuenca es líquida.

## Cómo funciona

1. **GFS de hoy** (Open-Meteo) → **nuestro modelo de 3 km**. Es la submission final de Kaggle: 0.6 × modelo del
   equipo + 0.4 × PucpPandaPrime (36 redes), con **0.50661** en el leaderboard público.
2. **Lluvia líquida** = lluvia del GFS × fracción líquida según nuestra temperatura (todo nieve ≤ 0 °C, todo
   lluvia ≥ 2 °C). Nuestro modelo no mejora la lluvia, solo decide cuánto cae como lluvia.
3. **Hidrología del relieve de 3 km**: cauce del río Santa y 34 quebradas de al menos 45 km².
4. **Semáforo por hora**: la lluvia líquida de las últimas 24 h de cada cuenca se compara con la temporada de
   lluvias pasada de esa misma quebrada (GFS, dic 2025 – mar 2026):
   - Atención ≥ p90, Alerta ≥ p97, Peligro ≥ p99.
   - Con los 3 días previos muy lluviosos (suelo saturado), la alerta sube un nivel.
5. **Vías**: cada tramo de la PE-3N toma el peor nivel de las quebradas que lo cruzan. En los pasos de montaña se
   suman la nieve sobre la vía (1 mm de agua ≈ 1 cm de nieve) y la neblina (humedad ≥ 95 %).

**Errores del modelo de 3 km** (validación 16–30 jun 2024): humedad ± 8 %, temperatura ± 0.8 °C, viento ± 1.5 m/s.

## Pantallas

| Pantalla | Para quién | Qué muestra |
|---|---|---|
| Mi ruta | transportistas | ventana segura para viajar entre dos pueblos, tramo por tramo |
| Mapa vivo | todos | cuencas y vías hora por hora (72 h), con capas de lluvia, nieve y línea de nieve |
| Quebradas | municipios | ficha de cada quebrada con sus umbrales, lluvia y nieve por hora, y el nivel de confianza |
| Turismo | operadores | nieve, neblina y mejor hora para subir a Llanganuco y Punta Olímpica |
| Municipio | municipios y Defensa Civil | tabla por distrito, boletín PDF y validación con eventos pasados |
| WhatsApp | todos | mensaje corto, solo texto, según el perfil |
| Reportar | ciudadanos | reporte de huaicos para calibrar los umbrales |

## Estructura

```text
├── app/
│   ├── app.py                ← app Streamlit (corre el modelo en vivo)
│   ├── modelo_final.py       ← carga los pesos y predice a 3 km
│   ├── riesgo_huaicos.py     ← cuencas, umbrales, semáforo y mensaje de WhatsApp
│   ├── datos_gfs.py          ← GFS de Open-Meteo (hoy o una fecha pasada)
│   ├── preparar_umbrales.py  ← percentiles de lluvia por quebrada → umbrales_quebradas.csv
│   └── backtest_eventos.py   ← boletín del día anterior a eventos conocidos
├── web/                      ← versión estática (Cloudflare Pages) y exportar_pronostico.py
├── train/
│   ├── submission_notebook.ipynb  ← reproduce la submission final (0.50661), con salidas guardadas
│   ├── entrenar_equipo.py         ← entrena el modelo del equipo
│   └── PucpPandaPrime.py          ← entrena las 36 redes de PucpPandaPrime
├── models/                   ← pesos finales (equipo + prime + corrección de sesgo)
└── data/                     ← data de Kaggle (no se sube)
```

## Cómo correrlo

```bash
pip install -r requirements.txt
kaggle competitions download -c hackathon-ia-pucp-2026 && unzip hackathon-ia-pucp-2026.zip -d data/
streamlit run app/app.py
```

La app usa `data/static.npz` (relieve y grillas de la competencia) y los pesos de `models/`. La primera vez tarda
alrededor de 1 minuto en CPU: baja el GFS y corre las 36 redes.

**Reproducir la submission:** abre `train/submission_notebook.ipynb`. Con `MODO = 'cargar'` predice con los pesos de
`models/` (unos 5 min en CPU). Con `MODO = 'entrenar'` vuelve a entrenar todo desde la data oficial.

**Actualizar la web estática:** `python web/exportar_pronostico.py` y luego
`npx wrangler pages deploy web --project-name nanalerta`.

## Limitaciones

- Los umbrales son iniciales: hay que calibrarlos con huaicos reales (fecha y lugar), y la pestaña Reportar sirve
  para eso.
- La lluvia viene del GFS de 27 km, que no ve bien las tormentas convectivas ni el granizo.
- Las cuencas y los nombres de las quebradas son aproximados, porque salen de una grilla de 3 km.
- **Es un prototipo: no reemplaza los avisos de SENAMHI ni de INDECI.**
