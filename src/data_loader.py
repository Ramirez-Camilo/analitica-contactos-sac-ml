"""Carga de datos: detalle de casos etiquetados y pedidos web diarios."""
import re

import numpy as np
import pandas as pd

from config import (NIVELES_INCONFORMIDAD, PROMESA, RAW_DETALLE, RAW_PEDIDOS,
                    SAMPLE_DETALLE, SAMPLE_PEDIDOS)

TEXT_COLS = ["Mes", "Canal", "Registro_ID", "ID_Caso", "ID_Referencia", "Asesor",
             "Etiqueta_Original", "Etiqueta_Seleccionada", "Etiquetas_Adicionales",
             "Ruta_Homologada", "Nivel_1", "Nivel_2", "Nivel_3", "Nivel_4", "Tienda",
             "Coleccion", "Estado_Homologacion", "Observacion_Homologacion"]


def grupo_intencion(nivel_1):
    """Agrupa el Nivel 1 en intenciones de negocio."""
    n = str(nivel_1)
    if n in NIVELES_INCONFORMIDAD or n == "COM_NEG":
        return "Inconformidad"
    if n == "AC":
        return "Asesoria_compra"
    if n.startswith("SI"):
        return "Solicitud_info"
    if n in ("Sin_stock", "Reasignación de sin stock"):
        return "Sin_stock"
    if n == "bot":
        return "Resuelto_en_bot"
    return "Otros"


def recorrido_bot(etiqueta_original):
    """Extrae solo los pasos del bot (bot_*) en orden; descarta la etiqueta humana."""
    bloques = re.split(r"\s*\|\|\s*", str(etiqueta_original or ""))
    return " ".join(b.strip().lower() for b in bloques if b.strip().lower().startswith("bot_"))


def load_detalle(path=None):
    if path is None:
        path = RAW_DETALLE if RAW_DETALLE.exists() else SAMPLE_DETALLE
    print(f"Detalle de casos: {path.name if hasattr(path, 'name') else path}")
    if str(path).endswith(".xlsx"):
        df = pd.read_excel(path, sheet_name="Detalle_Casos", dtype=object)
    else:
        df = pd.read_csv(path, dtype=object)
    for c in TEXT_COLS:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str).str.strip()
    df["Fecha"] = pd.to_datetime(df["Fecha"], errors="coerce").dt.normalize()
    df["Cantidad_Bot"] = pd.to_numeric(df.get("Cantidad_Bot", 0), errors="coerce").fillna(0)
    df["Es_Inconformidad"] = df["Nivel_1"].isin(NIVELES_INCONFORMIDAD)
    df["Promesa"] = df["Nivel_1"].map(PROMESA).fillna("")
    df["Intencion"] = df["Nivel_1"].map(grupo_intencion)
    df["Recorrido_Bot"] = df["Etiqueta_Original"].map(recorrido_bot)
    return df


def load_pedidos(path=None):
    if path is None:
        path = RAW_PEDIDOS if RAW_PEDIDOS.exists() else SAMPLE_PEDIDOS
    print(f"Pedidos web: {path.name if hasattr(path, 'name') else path}")
    df = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_excel(path)
    cols = {c.lower(): c for c in df.columns}
    if "pedidos_web" in cols:                       # serie diaria ya agregada
        s = df.set_index(pd.to_datetime(df[cols["fecha"]]))[cols["pedidos_web"]]
    else:                                           # base de ventas a nivel de línea
        s = df.groupby(pd.to_datetime(df[cols["fecha"]]).dt.normalize())[cols["orden"]].nunique()
    s = s.sort_index().asfreq("D").fillna(0).astype(float)
    s.name = "pedidos_web"
    return s
