"""
Predicción temprana desde el recorrido del bot (Oct8ne y WhatsApp).

Cuando el cliente navega el menú del bot (bot_menu_principal > bot_sac >
bot_estado_ped > ...) todavía no ha hablado con un asesor. Con ese recorrido se
estiman dos probabilidades ANTES de que un asesor tome el chat:

  1. Riesgo de inconformidad: ¿el contacto terminará etiquetado como INC_*?
     -> priorizar esos chats con asesores senior.
  2. Necesidad de asesor humano: ¿el contacto NO se resolverá solo en el bot?
     -> dimensionar la cola humana.

Solo se usan los pasos bot_* (nunca la etiqueta que pone el asesor), así que no
hay fuga de información del resultado. Validación temporal: entrenamiento con
los días 1-23 del mes y prueba con los días 24 en adelante.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline

from config import CANALES_BOT, COLOR_ACCENT, COLOR_GREY, COLOR_MAIN, FIGURES

OBJETIVOS = {
    "riesgo_inconformidad": "Es_Inconformidad",
    "necesita_asesor": "Necesita_Asesor",
}


def preparar(detalle):
    b = detalle[detalle["Canal"].isin(CANALES_BOT)].copy()
    b["Necesita_Asesor"] = b["Nivel_1"] != "bot"
    b["texto_modelo"] = (b["Recorrido_Bot"].replace("", "sin_recorrido") + " canal_"
                         + b["Canal"].str.lower() + " dia_" + b["Fecha"].dt.dayofweek.astype(str))
    return b


def split_temporal(b, dia_corte=23):
    return b[b["Fecha"].dt.day <= dia_corte], b[b["Fecha"].dt.day > dia_corte]


def nuevo_modelo():
    # Unigramas y bigramas de pasos del bot: captura secuencias como "bot_sac bot_asesor"
    return make_pipeline(
        CountVectorizer(token_pattern=r"[^ ]+", ngram_range=(1, 2), binary=True, min_df=3),
        LogisticRegression(max_iter=3000, C=1.0))


def lift_top(y, p, top=0.10):
    corte = np.quantile(p, 1 - top)
    sel = p >= corte
    return {"tasa_base_%": round(y.mean() * 100, 2),
            f"tasa_top{int(top*100)}%_%": round(y[sel].mean() * 100, 2),
            "lift": round(y[sel].mean() / y.mean(), 1),
            f"captura_top{int(top*100)}%_%": round(y[sel].sum() / y.sum() * 100, 1)}


def entrenar_y_evaluar(detalle):
    b = preparar(detalle)
    tr, te = split_temporal(b)
    resultados, modelos, curvas = {}, {}, {}
    for nombre, col in OBJETIVOS.items():
        m = nuevo_modelo().fit(tr["texto_modelo"], tr[col])
        p = m.predict_proba(te["texto_modelo"])[:, 1]
        y = te[col].astype(int).values
        # Regla simple de comparación: "pasó por el menú SAC"
        regla = te["Recorrido_Bot"].str.contains("bot_sac").astype(int).values
        resultados[nombre] = {
            "ROC_AUC": round(roc_auc_score(y, p), 3),
            "PR_AUC": round(average_precision_score(y, p), 3),
            "ROC_AUC_regla_bot_sac": round(roc_auc_score(y, regla), 3),
            **lift_top(y, p),
        }
        modelos[nombre], curvas[nombre] = m, (y, p)
    return pd.DataFrame(resultados).T, modelos, curvas


def pasos_mas_riesgosos(modelo, n=10):
    vec, lr = modelo.named_steps["countvectorizer"], modelo.named_steps["logisticregression"]
    coef = pd.Series(lr.coef_[0], index=vec.get_feature_names_out())
    coef = coef[~coef.index.str.contains("dia_|canal_")]
    return coef.sort_values(ascending=False).head(n).round(2)


def puntuar(modelos, recorrido, canal="WHATSAPP", dia_semana=0):
    """Probabilidades para un recorrido nuevo, p. ej. 'bot_menu_principal bot_sac bot_asesor'."""
    texto = f"{recorrido} canal_{canal.lower()} dia_{dia_semana}"
    return {k: round(float(m.predict_proba([texto])[0, 1]), 3) for k, m in modelos.items()}


def plot_resultados(curvas, modelos):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    y, p = curvas["riesgo_inconformidad"]
    orden = np.argsort(-p)
    captura = np.cumsum(y[orden]) / y.sum() * 100
    pct = np.arange(1, len(y) + 1) / len(y) * 100
    axes[0].plot(pct, captura, color=COLOR_ACCENT, lw=2, label="Modelo")
    axes[0].plot([0, 100], [0, 100], "--", color=COLOR_GREY, label="Al azar")
    axes[0].axvline(10, color=COLOR_MAIN, ls=":")
    axes[0].set_xlabel("% de chats priorizados (ordenados por riesgo)")
    axes[0].set_ylabel("% de inconformidades capturadas")
    axes[0].set_title("Curva de ganancia: riesgo de inconformidad")
    axes[0].legend()
    top = pasos_mas_riesgosos(modelos["riesgo_inconformidad"], 8).sort_values()
    axes[1].barh(top.index, top.values, color=COLOR_MAIN)
    axes[1].set_title("Pasos del bot que más elevan el riesgo")
    axes[1].set_xlabel("Coeficiente (log-odds)")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "06_riesgo_desde_bot.png", bbox_inches="tight")
    return fig
