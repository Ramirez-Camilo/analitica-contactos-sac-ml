"""
Homologación asistida con Machine Learning.

El script de consolidación (src/etl/consolidar_etiquetas.py) homologa con reglas
y con el maestro de etiquetas. Las etiquetas nuevas o mal escritas quedan como
"Parcial" o "No homologada" y hay que revisarlas a mano.

Este módulo entrena un clasificador de texto (TF-IDF de n-gramas de caracteres +
regresión logística) con las equivalencias que ya existen en el maestro y en el
detalle homologado. Para cada etiqueta pendiente sugiere:
  - el Nivel 1 más probable y su confianza, y
  - la ruta oficial más parecida dentro de ese Nivel 1.
Una persona valida la sugerencia y la agrega al maestro: el modelo acelera la
revisión, no la reemplaza.
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from config import MAESTRO, RANDOM_STATE

UMBRAL_CONFIANZA = 0.60


def normalizar(texto):
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    t = t.lower().replace("|", " ").replace("_", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t)).strip()


def cargar_maestro(path=MAESTRO):
    tax = pd.read_excel(path, sheet_name="01_Taxonomia", dtype=str).fillna("")
    mapz = pd.read_excel(path, sheet_name="02_Mapeo_Zendesk", dtype=str).fillna("")
    alias = pd.read_excel(path, sheet_name="03_Alias", dtype=str).fillna("")
    return tax, mapz, alias


def dataset_entrenamiento(detalle, path=MAESTRO):
    """Pares (texto de etiqueta -> Nivel_1) desde el maestro y el detalle homologado."""
    tax, mapz, alias = cargar_maestro(path)
    filas = []
    # 1) Rutas oficiales de la taxonomía
    filas += [(r, n1, "taxonomia") for r, n1 in zip(tax["Ruta_Oficial"], tax["Nivel_1"]) if r]
    # 2) Mapeo de rutas de Zendesk (texto humano -> ruta oficial)
    ok = mapz["Nivel_1"].ne("")
    filas += [(r, n1, "mapeo_zendesk") for r, n1 in zip(mapz.loc[ok, "Ruta_Zendesk"],
                                                        mapz.loc[ok, "Nivel_1"])]
    # 3) Alias cuyo valor oficial es una ruta o un Nivel 1 conocido
    n1_por_ruta = dict(zip(tax["Ruta_Oficial"], tax["Nivel_1"]))
    niveles_1 = set(tax["Nivel_1"])
    for a, v in zip(alias["Alias_Origen"], alias["Valor_Oficial"]):
        n1 = n1_por_ruta.get(v) or (v if v in niveles_1 else v.split("|")[0]
                                    if v.split("|")[0] in niveles_1 else "")
        if a and n1:
            filas.append((a, n1, "alias"))
    # 4) Etiquetas reales ya homologadas en el detalle (sin flujos de bot)
    hom = detalle[(detalle["Estado_Homologacion"] == "Homologada")
                  & (detalle["Nivel_1"].ne("")) & (detalle["Nivel_1"].ne("bot"))
                  & (detalle["Etiqueta_Seleccionada"].ne(""))]
    hom = hom.drop_duplicates(["Etiqueta_Seleccionada", "Nivel_1"])
    filas += [(e, n1, "detalle") for e, n1 in zip(hom["Etiqueta_Seleccionada"], hom["Nivel_1"])]

    df = pd.DataFrame(filas, columns=["texto", "Nivel_1", "origen"])
    df["texto_norm"] = df["texto"].map(normalizar)
    df = df[df["texto_norm"].ne("")].drop_duplicates(["texto_norm", "Nivel_1"])
    # Clases con muy pocos ejemplos no se pueden validar: se agrupan
    conteo = df["Nivel_1"].value_counts()
    df["Nivel_1_modelo"] = df["Nivel_1"].where(df["Nivel_1"].map(conteo) >= 3, "Otro")
    return df.reset_index(drop=True), tax


def nuevo_modelo():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=1),
        LogisticRegression(max_iter=4000, C=8.0, class_weight="balanced"))


def validar(df, k=5):
    """Validación cruzada estratificada sobre textos únicos (sin repetir etiquetas entre folds)."""
    y = df["Nivel_1_modelo"]
    k = min(k, y.value_counts().min())
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE)
    pred = pd.Series(index=df.index, dtype=object)
    conf = pd.Series(index=df.index, dtype=float)
    for tr, te in skf.split(df["texto_norm"], y):
        m = nuevo_modelo().fit(df["texto_norm"].iloc[tr], y.iloc[tr])
        proba = m.predict_proba(df["texto_norm"].iloc[te])
        pred.iloc[te] = m.classes_[proba.argmax(1)]
        conf.iloc[te] = proba.max(1)
    alta = conf >= UMBRAL_CONFIANZA
    return {
        "ejemplos": len(df), "clases": int(y.nunique()), "folds": int(k),
        "accuracy": round(accuracy_score(y, pred), 3),
        "f1_macro": round(f1_score(y, pred, average="macro"), 3),
        "cobertura_confianza_alta_%": float(round(alta.mean() * 100, 1)),
        "accuracy_confianza_alta": round(accuracy_score(y[alta], pred[alta]), 3),
    }


def sugerir(detalle, df, tax):
    """Sugerencias para las etiquetas Parciales / No homologadas del detalle."""
    modelo = nuevo_modelo().fit(df["texto_norm"], df["Nivel_1_modelo"])
    pend = detalle[detalle["Estado_Homologacion"].isin(["Parcial", "No homologada"])]
    if pend.empty:
        return pd.DataFrame(), modelo
    pend = (pend.groupby(["Canal", "Etiqueta_Seleccionada", "Estado_Homologacion"])
            .size().rename("casos").reset_index())
    textos = pend["Etiqueta_Seleccionada"].map(normalizar)
    proba = modelo.predict_proba(textos)
    pend["Nivel_1_sugerido"] = modelo.classes_[proba.argmax(1)]
    pend["confianza"] = proba.max(1).round(3)

    # Ruta oficial más parecida dentro del Nivel 1 sugerido (similitud coseno)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit(
        list(tax["Ruta_Oficial"].map(normalizar)) + list(textos))
    rutas = tax[tax["Ruta_Oficial"].ne("")]
    sim = cosine_similarity(vec.transform(textos), vec.transform(rutas["Ruta_Oficial"].map(normalizar)))
    sugeridas, sims = [], []
    for i, n1 in enumerate(pend["Nivel_1_sugerido"]):
        mask = (rutas["Nivel_1"] == n1).values
        s = np.where(mask, sim[i], -1) if mask.any() else sim[i]
        j = int(s.argmax())
        sugeridas.append(rutas["Ruta_Oficial"].iloc[j])
        sims.append(round(float(sim[i, j]), 3))
    pend["Ruta_oficial_sugerida"] = [r if v >= 0.35 else "(sin ruta parecida: definir en el maestro)"
                                     for r, v in zip(sugeridas, sims)]
    pend["similitud_ruta"] = sims
    pend["accion"] = np.where(pend["confianza"] >= UMBRAL_CONFIANZA,
                              "Validar y agregar al maestro", "Revisión manual")
    return pend.sort_values("casos", ascending=False).reset_index(drop=True), modelo
