# Analítica de canales de servicio al cliente: unificación de etiquetas, Power BI y Machine Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-yellow) ![Licencia](https://img.shields.io/badge/licencia-MIT-green)

Proyecto de punta a punta para el área de servicio al cliente (SAC) de una empresa de retail con venta web y tiendas físicas:

1. **ETL:** unifica las etiquetas de 5 canales con formatos distintos (Zendesk, Oct8ne, WhatsApp, Redes sociales y Llamadas) usando un **maestro de etiquetas** con taxonomía, alias, tiendas y colecciones.
2. **Descriptivo:** tablero de Power BI con interacciones, inconformidades por promesa y causa raíz, e indicadores de entrega contra meta.
3. **Predictivo:** tres modelos de Machine Learning que responden preguntas de operación.

| Pregunta de negocio | Técnica | Resultado (muestra) |
|---|---|---|
| ¿Cuántos pedidos, interacciones e inconformidades habrá el próximo mes? ¿Cuántos asesores se necesitan? | Gradient Boosting de pronóstico directo con calendario colombiano y temporadas promocionales | WAPE 28 % vs. 35 % y 47 % de las líneas base |
| ¿Qué chats tienen alto riesgo de terminar en inconformidad, antes de que los tome un asesor? | Regresión logística sobre el recorrido del bot | ROC AUC 0,95 · el top 10 % concentra el 89 % de las inconformidades |
| ¿A qué categoría oficial corresponde una etiqueta nueva o mal escrita? | Clasificador de texto (TF-IDF de caracteres) | 96 % de exactitud · 99 % con confianza alta |

---

## 1. Flujo del proyecto

```
Zendesk ─┐
Oct8ne ──┤                     Maestro de etiquetas
WhatsApp ┼─► consolidar_etiquetas.py ◄──┘
Redes ───┤            │
Llamadas ┘            ▼
              Detalle_Casos (1 fila por interacción)
                 │                    │
                 ▼                    ▼
         Tablero Power BI      Modelos de ML (este repo) ◄── Pedidos web diarios
```

**Reglas clave del ETL** (`src/etl/consolidar_etiquetas.py`):
- En Oct8ne y WhatsApp, `||` separa bloques del recorrido y `|` separa niveles de la jerarquía. En Redes y Llamadas, `|` siempre es jerarquía.
- Los flujos automáticos derivados (`bot_calificacion*`, `bot_acepta_tyc`, `bot_no_acepta_tyc`) se quitan de la secuencia. La sesión solo se excluye si no queda otra etiqueta.
- Se elige la etiqueta humana posterior al bot. Si la sesión termina en un bot final (`bot_menu_principal`, `bot_sac`…), queda clasificada como `bot`.
- Cada etiqueta se homologa contra el maestro: ruta exacta, alias, normalización por segmentos o prefijo compatible.
- Una tabla de control valida que el número de casos del detalle coincida con los contactos válidos de cada canal.

## 2. Tablero de Power BI

Tiene tres vistas conectadas con botones de navegación y filtros por año, mes, canal y fuente.

**Canales:** interacciones etiquetadas, tasa de inconformidad global, mezcla de intención por canal y volumen por canal.
![Vista Canales](images/tablero_canales.png)

**Promesas:** inconformidades de Entrega, Producto, Servicio y Resolución, con su causa raíz principal y el canal de mayor incidencia.
![Vista Promesas](images/tablero_promesas.png)

**KPIs:** indicadores de cada promesa sobre los pedidos web (y de tienda), con semáforo contra la meta.
![Vista KPIs](images/tablero_kpis.png)

**Hallazgos de noviembre de 2026:**
- **34.431 interacciones** etiquetadas: Oct8ne (16.378) y WhatsApp (15.375) concentran el 92 %.
- **493 inconformidades**, una tasa global del **1,43 %**. Por canal, la tasa más alta está en Redes (11,98 %) y Llamadas (8,57 %), aunque su volumen es bajo.
- **Entrega** es la promesa más afectada: concentra el 66,5 % de las inconformidades y su causa raíz principal es el **faltante por sin stock** (156 casos, 70 % en WhatsApp).
- Indicadores fuera de meta: **error en despacho (0,51 %)** y **sin stock (0,83 %)**. La demora en entrega (0,28 %) cumple la meta.

Medidas DAX principales: Total interacciones, Total inconformidades, Participación por promesa, Causa raíz principal, Canal de mayor incidencia y los porcentajes de cada KPI contra su meta.

> Las capturas muestran el tablero con los datos reales. Las cifras de los notebooks y de la sección 3 salen de la muestra anonimizada, por eso no coinciden exactamente.

## 3. Modelos de Machine Learning

### 3.1 Pronóstico de demanda → carga del SAC
`src/demanda.py` · `notebooks/02_pronostico_demanda.ipynb`

- **Modelo:** Gradient Boosting con pronóstico **directo** a 31 días. Usa festivos de Colombia, quincenas, días a Black Friday y Navidad, **temporadas promocionales** detectadas automáticamente en la historia, el patrón del año anterior y el nivel base de ventas en la fecha de origen. Nunca usa información posterior al origen.
- **Backtest** en 4 meses, incluidos dos noviembres con Black Friday:

| Modelo | WAPE promedio |
|---|---|
| **Gradient Boosting** | **28,4 %** |
| Estacional anual (mismo día del año anterior × crecimiento) | 35,0 % |
| Ingenuo semanal (promedio de las últimas 4 semanas) | 47,1 % |

- El pronóstico de pedidos se convierte en **interacciones por canal, inconformidades por promesa y asesores requeridos por día** usando las tasas por cada 1.000 pedidos del mes etiquetado.

![Pronóstico](reports/figures/05_pronostico_pedidos.png)

### 3.2 Riesgo de inconformidad desde el recorrido del bot
`src/riesgo_bot.py` · `notebooks/03_riesgo_desde_bot.ipynb`

Antes de hablar con un asesor, el cliente ya navegó el bot (`bot_menu_principal > bot_sac > bot_estado_ped…`). Con **solo esos pasos** el modelo estima:

| Objetivo | ROC AUC | Regla simple "pasó por SAC" | Top 10 % de chats con mayor riesgo |
|---|---|---|---|
| Riesgo de inconformidad | **0,95** | 0,90 | concentra el **89 %** de las inconformidades (lift ×8,8) |
| Necesita asesor humano | **0,86** | 0,56 | — |

Uso: enrutar los chats de alto riesgo a asesores senior y dimensionar la cola humana.

![Riesgo](reports/figures/06_riesgo_desde_bot.png)

### 3.3 Homologación asistida
`src/homologacion_ml.py` · `notebooks/04_homologacion_asistida.ipynb`

Un clasificador de texto entrenado con el maestro (taxonomía, mapeo de Zendesk y alias) y con el detalle ya homologado sugiere el **Nivel 1** y la **ruta oficial** de cada etiqueta *Parcial* o *No homologada*.
- Validación cruzada: **96,5 %** de exactitud. Con confianza ≥ 0,60 cubre el 86 % de los casos con un **99 %** de exactitud.
- Genera `reports/sugerencias_homologacion.csv` para validar y agregar al maestro cada mes.

## 4. Estructura

```
├── data/
│   ├── maestro/Maestro_Etiquetas_Unificado.xlsx   # taxonomía, alias, tiendas, colecciones
│   ├── raw/                                       # datos reales (NO se suben)
│   └── sample/                                    # muestra anonimizada para ejecutar el proyecto
├── notebooks/            # 01 descriptivo · 02 demanda · 03 riesgo bot · 04 homologación
├── reports/              # gráficos, métricas, pronóstico diario y sugerencias
├── src/
│   ├── etl/consolidar_etiquetas.py   # unificación de canales (Google Colab)
│   ├── config.py · data_loader.py · descriptive.py
│   ├── demanda.py · riesgo_bot.py · homologacion_ml.py
│   ├── run_pipeline.py               # ejecuta todo
│   └── build_notebooks.py
└── requirements.txt
```

## 5. Cómo ejecutarlo

```bash
git clone https://github.com/Ramirez-Camilo/analitica-contactos-sac-ml.git
cd analitica-contactos-sac-ml
pip install -r requirements.txt
python src/run_pipeline.py
```

Con datos reales, coloca en `data/raw/` la salida del ETL (`Consolidado_y_Detalle_Etiquetas.xlsx`) y la serie de pedidos (`pedidos_web_diarios.csv`), o pásalos como argumentos:

```bash
python src/run_pipeline.py --detalle data/raw/Consolidado_y_Detalle_Etiquetas.xlsx --pedidos data/raw/pedidos_web_diarios.csv
```

## 6. Sobre los datos

Los datos son de una operación real, así que **no se publican**. El repositorio incluye una **muestra anonimizada**:
- `detalle_casos_muestra.csv`: registros sintéticos generados a partir de distribuciones agregadas y perturbadas. Los nombres de asesores son seudónimos, los IDs son aleatorios, el volumen está alterado y se excluyeron las combinaciones de etiquetas poco frecuentes.
- `pedidos_web_diarios_muestra.csv`: serie diaria con una escala alterada y ruido. Conserva la forma (estacionalidad y campañas), pero no los volúmenes reales.

Las métricas del README se calcularon con la muestra y son ilustrativas.

## 7. Herramientas
Python · pandas · scikit-learn · matplotlib · Jupyter · Power BI (DAX, Power Query) · Google Colab

## Autor
**Camilo Ramírez** · [LinkedIn](https://www.linkedin.com/in/tu-perfil) · [GitHub](https://github.com/Ramirez-Camilo)
