# Golf Revenue Intelligence

Dashboard de inteligencia de negocio para la gestión de ingresos de un club de golf, construido con Streamlit y Machine Learning.

## Descripción

Plataforma analítica diseñada para **Costa del Sol Golf Club** (Málaga, España) que centraliza el análisis de reservas, jugadores y competidores en un solo panel interactivo. Permite tomar decisiones basadas en datos sobre precios, demanda y retención de clientes.

## Funcionalidades

| Sección | Descripción |
|---|---|
| **Executive Dashboard** | KPIs principales: ingresos totales, rondas, precio por ronda y ocupación. Incluye heatmap de ingresos por día y franja horaria. |
| **Revenue Analysis** | Desglose de ingresos por temporada, tipo de día (semana/fin de semana/festivo), nacionalidad y canal de captación. |
| **Dynamic Pricing** | Simulador de precio de green fee en tiempo real basado en día, hora, mes y clima. Genera una rejilla de precios semanal recomendada. |
| **Demand Forecast** | Previsión de demanda a 30 días con Gradient Boosting Regressor. Muestra histórico vs pronóstico con banda de confianza. |
| **Player Intelligence** | Análisis de jugadores: clasificación por riesgo de abandono (churn), mapa de valor, y tabla de los 10 mejores clientes por gasto. |
| **Competitor Benchmark** | Comparativa de precios, rondas anuales, rating y revenue estimado frente a los competidores del mercado. |
| **Weekly Report** | Informe narrativo semanal auto-generado listo para enviar a dirección, con métricas clave y acciones recomendadas. |

## Tecnologías

- **[Streamlit](https://streamlit.io/)** — Framework de la aplicación web
- **[Plotly](https://plotly.com/python/)** — Gráficos interactivos
- **[scikit-learn](https://scikit-learn.org/)** — Modelos de ML (GradientBoostingRegressor, RandomForestRegressor)
- **[pandas](https://pandas.pydata.org/)** / **[numpy](https://numpy.org/)** — Procesamiento de datos

## Estructura del proyecto

```
golf revenue inteligence/
├── app.py              # Aplicación principal (este archivo)
├── data_generator.py   # Generación y carga de datos de reservas, jugadores y competidores
└── README.md
```

## Instalación

1. Clona o descarga el repositorio.

2. Instala las dependencias:
   ```bash
   pip install streamlit pandas numpy plotly scikit-learn
   ```

3. Ejecuta la aplicación:
   ```bash
   streamlit run app.py
   ```

4. Abre el navegador en `http://localhost:8501`.

## Filtros disponibles

Desde la barra lateral puedes filtrar los datos por:
- **Año** — selecciona el año de análisis
- **Meses** — filtra por uno o varios meses
- **Tipo de día** — Weekday, Weekend, Holiday

## Modelo de precios dinámico

El simulador de precios aplica los siguientes multiplicadores sobre el precio base:

| Factor | Descripción |
|---|---|
| Base | €65 (semana) / €95 (fin de semana) |
| Temporada | 0.65 – 1.25 según el mes |
| Clima | 0.40 (viento fuerte) – 1.20 (soleado) |
| Franja horaria | 1.15 (09:00–12:00) / 0.88 (≥15:00) / 1.0 (resto) |

## Modelo de previsión de demanda

- **Algoritmo:** Gradient Boosting Regressor (150 estimadores, profundidad 4, tasa 0.08)
- **Features:** día de la semana, mes, es fin de semana, lag 7 días, lag 14 días, media móvil 7 días
- **Métricas reportadas:** MAE (error absoluto medio) y R²

## Análisis de retención de jugadores

Los jugadores se clasifican en tres categorías de riesgo de abandono:

- **Active** — última visita dentro del umbral normal
- **Medium Risk** — sin visita entre 1× y 2× el umbral
- **High Risk** — sin visita en más del doble del umbral (60 días para miembros, 35 días para visitantes)
