"""Crea y ejecuta los notebooks del proyecto (python src/build_notebooks.py)."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = """import sys, warnings
sys.path.append("../src")
warnings.filterwarnings("ignore")
import pandas as pd
pd.set_option("display.max_colwidth", 70)
from data_loader import load_detalle, load_pedidos
detalle = load_detalle()
pedidos = load_pedidos()"""

NOTEBOOKS = {
    "01_analisis_descriptivo.ipynb": [
        ("md", """# 01 · Análisis descriptivo de canales e inconformidades

Replica en Python los indicadores del tablero de Power BI a partir de `Detalle_Casos`, la salida del script de consolidación (`src/etl/consolidar_etiquetas.py`), que unifica Zendesk, Oct8ne, WhatsApp, Redes y Llamadas con el maestro de etiquetas."""),
        ("code", SETUP),
        ("code", "detalle[['Fecha','Canal','Etiqueta_Original','Ruta_Homologada','Nivel_1','Intencion']].head()"),
        ("md", "## 1. Indicadores principales"),
        ("code", "import descriptive as d\npd.Series(d.kpis(detalle)).to_frame('valor')"),
        ("md", "## 2. Volumen por canal"),
        ("code", "d.plot_canales(detalle);"),
        ("md", "## 3. ¿Qué busca el cliente en cada canal?"),
        ("code", "d.plot_intencion(detalle);"),
        ("md", "## 4. Inconformidades: promesa y causa raíz"),
        ("code", "d.plot_inconformidades(detalle);"),
        ("md", "## 5. Indicadores de entrega vs. meta\nMismas fórmulas y metas que las medidas DAX del tablero: casos / pedidos web del mes."),
        ("code", "entrega = d.kpis_entrega(detalle, pedidos)\nentrega"),
        ("code", "d.plot_kpis_entrega(entrega);"),
        ("md", """## Conclusiones
- Oct8ne y WhatsApp concentran más del 90 % de las interacciones, y cerca del 40 % se resuelve sin asesor (solo bot).
- La intención cambia por canal: Zendesk es el canal de *sin stock* y solicitudes, Redes es mayoritariamente comentarios y Llamadas es sobre todo estado de pedidos.
- La causa raíz principal de inconformidad es el **faltante por sin stock**, que supera su meta junto con el error de despacho. La demora en entrega está dentro de la meta."""),
    ],
    "02_pronostico_demanda.ipynb": [
        ("md", """# 02 · Pronóstico de demanda del SAC

**Pregunta:** ¿cuántos pedidos web habrá el próximo mes y cuántas interacciones, inconformidades y asesores implica?

**Método:**
1. Modelo **Gradient Boosting de pronóstico directo** (h = 1…31 días) con calendario colombiano (festivos, quincenas, Black Friday, Navidad), **temporadas promocionales** detectadas en la historia, el patrón del año anterior y el nivel base de ventas en la fecha de origen.
2. **Backtest** en 4 meses (incluidos dos noviembres con Black Friday) contra dos líneas base.
3. Conversión a carga del SAC con las tasas del mes etiquetado (interacciones e inconformidades por cada 1.000 pedidos)."""),
        ("code", SETUP + "\nimport demanda as dm"),
        ("md", "## 1. Temporadas promocionales detectadas\nPeriodos en los que la media de 7 días supera en un 45 % la base de ventas. El negocio conoce este calendario con anticipación, así que es una variable válida para pronosticar."),
        ("code", """camp = dm.detectar_campanas(pedidos)
grupos = (camp != camp.shift()).cumsum()
periodos = camp[camp == 1].groupby(grupos[camp == 1]).apply(lambda s: pd.Series({'inicio': s.index.min().date(), 'fin': s.index.max().date(), 'dias': len(s)}))
periodos.unstack().tail(8)"""),
        ("md", "## 2. Validación temporal (backtest)"),
        ("code", "bt, resumen, bt_detalle = dm.backtest(pedidos)\nbt"),
        ("code", "resumen"),
        ("md", "**WAPE**: error absoluto diario total / pedidos reales del mes. Más bajo es mejor."),
        ("md", "## 3. Pronóstico del mes siguiente"),
        ("code", "pron, modelo = dm.entrenar_y_predecir(pedidos, pedidos.index.max())\nprint(f'Pedidos web pronosticados: {pron.sum():,.0f}')\ndm.plot_pronostico(pedidos, pron, bt_detalle);"),
        ("md", "## 4. Traducción a carga del SAC"),
        ("code", "tasas = dm.tasas_sac(detalle, pedidos)\ntasas['interacciones_x1000_pedidos'].to_frame('por cada 1.000 pedidos')"),
        ("code", "canal, inc, diario = dm.proyectar_sac(pron, tasas)\npd.concat({'interacciones_esperadas': canal}, axis=1)"),
        ("code", "inc.to_frame('inconformidades_esperadas')"),
        ("code", "diario.head(10)"),
        ("md", """## Conclusiones
- El modelo supera a las dos líneas base en el promedio del backtest. Su mayor ventaja aparece en los meses con Black Friday, donde el ingenuo semanal falla por mucho.
- Aun así tiende a **subestimar** los meses de 2026 porque el negocio creció más rápido que en años anteriores. Para mejorarlo se pueden agregar variables de inversión en pauta, descuentos o la intensidad de cada campaña.
- La conversión a interacciones supone que la tasa de contacto por pedido se mantiene. Con varios meses etiquetados se puede modelar esa tasa directamente.
- El número de asesores usa el supuesto `INTERACCIONES_POR_ASESOR_DIA` de `src/config.py`, que se puede ajustar."""),
    ],
    "03_riesgo_desde_bot.ipynb": [
        ("md", """# 03 · Predicción temprana desde el recorrido del bot

Antes de que un asesor tome el chat, el cliente ya navegó el menú del bot (Oct8ne / WhatsApp). Con **solo esos pasos** (`bot_menu_principal`, `bot_sac`, `bot_estado_ped`, `bot_asesor`…) se estiman:

1. **Riesgo de inconformidad**, para priorizar esos chats con asesores senior.
2. **Necesidad de asesor humano**, para dimensionar la cola.

Modelo: regresión logística sobre unigramas y bigramas de pasos del bot (interpretable). Validación temporal: entrenamiento con los días 1–23 y prueba con los días 24 en adelante."""),
        ("code", SETUP + "\nimport riesgo_bot as rb"),
        ("code", "b = rb.preparar(detalle)\nb[['Canal','Recorrido_Bot','Nivel_1','Es_Inconformidad','Necesita_Asesor']].sample(5, random_state=1)"),
        ("md", "## 1. Resultados"),
        ("code", "res, modelos, curvas = rb.entrenar_y_evaluar(detalle)\nres"),
        ("md", """**Cómo leerlo:**
- **ROC AUC** compara con una regla simple ("pasó por el menú SAC"). El modelo la supera.
- **Lift** y **captura top 10 %**: si se prioriza el 10 % de chats con mayor riesgo, ¿qué porcentaje de las inconformidades se atiende primero?
- El **PR AUC** es bajo porque las inconformidades son muy pocas (≈1 %). Por eso el modelo sirve para **ordenar y priorizar**, no para afirmar que un chat específico será una queja."""),
        ("code", "rb.plot_resultados(curvas, modelos);"),
        ("md", "## 2. Puntuar un recorrido nuevo"),
        ("code", """for r in ['bot_menu_principal bot_acepta_tyc bot_asesoria_compra bot_trf_agente',
          'bot_menu_principal bot_acepta_tyc bot_sac bot_estado_ped bot_trf_agente',
          'bot_menu_principal bot_acepta_tyc bot_sac bot_asesor bot_trf_agente']:
    print(r, '->', rb.puntuar(modelos, r, canal='WHATSAPP'))"""),
        ("md", """## Conclusiones
- Pasar por **SAC → asesor** o **SAC → estado de pedido** multiplica el riesgo de inconformidad. Ese recorrido es una alerta temprana útil para enrutar.
- Priorizar el 10 % de chats de mayor riesgo concentra la mayoría de las inconformidades, así que un grupo pequeño de asesores expertos puede atenderlas primero.
- **Uso en producción:** el modelo es una regresión logística con texto, liviana y fácil de explicar. Puede correr en cada transferencia del bot al asesor."""),
    ],
    "04_homologacion_asistida.ipynb": [
        ("md", """# 04 · Homologación asistida con Machine Learning

El script de consolidación homologa con reglas y con el maestro de etiquetas (`data/maestro/Maestro_Etiquetas_Unificado.xlsx`). Lo que no reconoce queda como **Parcial** o **No homologada**.

Aquí se entrena un clasificador de texto (TF-IDF de n-gramas de caracteres + regresión logística) con las equivalencias del maestro (taxonomía, mapeo de Zendesk y alias) y con el detalle ya homologado. Para cada etiqueta pendiente sugiere el **Nivel 1** y la **ruta oficial** más parecida. Una persona valida la sugerencia antes de agregarla al maestro."""),
        ("code", SETUP + "\nimport homologacion_ml as hm"),
        ("code", "train, tax = hm.dataset_entrenamiento(detalle)\ntrain['origen'].value_counts()"),
        ("code", "train.sample(8, random_state=3)[['texto','Nivel_1','origen']]"),
        ("md", "## 1. Validación cruzada"),
        ("code", "pd.Series(hm.validar(train)).to_frame('valor')"),
        ("md", "Con confianza ≥ 0,60 el modelo casi no se equivoca, así que esas sugerencias pueden pasar por una validación rápida. Las de baja confianza van a revisión manual."),
        ("md", "## 2. Sugerencias para las etiquetas pendientes"),
        ("code", "sug, modelo = hm.sugerir(detalle, train, tax)\nsug"),
        ("md", """## Conclusiones
- El modelo aprende las equivalencias aunque cambien mayúsculas, tildes o la forma de escribir (por ejemplo, "SOLICITUD DE INFORMACIÓN|Cambio de direccion" → `SI|Cambio_Direccion`).
- Etiquetas que no existen en la taxonomía (como *DERECHO DE PETICION*) salen con baja confianza y sin ruta parecida. Es la señal correcta de que hay que crear una categoría nueva en el maestro.
- Cada mes, las sugerencias validadas se agregan a la hoja `03_Alias` y el modelo mejora con más ejemplos."""),
    ],
}


def build():
    NB_DIR.mkdir(exist_ok=True)
    ep = ExecutePreprocessor(timeout=900, kernel_name="python3")
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [nbf.v4.new_markdown_cell(c) if t == "md" else nbf.v4.new_code_cell(c)
                    for t, c in cells]
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                     "language": "python"}
        ep.preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
        nbf.write(nb, NB_DIR / name)
        print("Notebook ejecutado:", name)


if __name__ == "__main__":
    build()
