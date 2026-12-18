"""
Pronóstico de demanda: pedidos web diarios -> interacciones e inconformidades esperadas.

1. Se pronostican los pedidos web del mes siguiente con un modelo de Gradient
   Boosting sobre variables de calendario (día de la semana, festivos de
   Colombia, Black Friday, Navidad, quincenas), el mismo día del año anterior y
   el nivel reciente de ventas.
2. Se valida con backtest en varios meses (incluido un noviembre con Black
   Friday) contra dos líneas base.
3. Con las tasas del mes etiquetado (interacciones por pedido, inconformidades
   por cada 1.000 pedidos) se traduce el pronóstico a carga del SAC.
"""
import holidays
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from config import (COLOR_ACCENT, COLOR_GREY, COLOR_MAIN, FIGURES,
                    INTERACCIONES_POR_ASESOR_DIA, PROMESA, RANDOM_STATE)

HORIZONTE = 31  # días
FEATURES = ["dia_semana", "dia_mes", "mes", "semana_anio", "festivo", "dias_a_black_friday",
            "dias_a_navidad", "quincena", "campana", "dia_de_campana", "lag_364", "lag_371", "h"]


def detectar_campanas(serie, umbral=1.45, min_dias=4):
    """
    Marca los días de temporadas promocionales (rebajas, Black Friday, etc.):
    periodos donde la media móvil de 7 días supera en un 45 % la base de ventas.
    En la práctica el calendario comercial se conoce con anticipación; esta
    detección lo reconstruye para la historia.
    """
    base = serie.rolling(120, center=True, min_periods=30).quantile(0.3)
    ratio = serie.rolling(7, center=True, min_periods=3).mean() / base
    flag = ratio > umbral
    grupos = (flag != flag.shift()).cumsum()
    largo = flag.groupby(grupos).transform("size")
    return (flag & (largo >= min_dias)).astype(int)


def calendario_campanas(serie, hasta, campanas_futuras=None):
    """Campañas históricas detectadas + las planeadas para el horizonte.
    Si no se indican campañas futuras, se asume el mismo calendario del año anterior."""
    idx = pd.date_range(serie.index.min(), hasta + pd.Timedelta(days=HORIZONTE))
    hist = detectar_campanas(serie).reindex(idx)
    fut = idx[idx > serie.index.max()]
    if campanas_futuras is not None:
        plan = pd.Series(0, index=fut)
        for ini, fin in campanas_futuras:
            plan[ini:fin] = 1
    else:
        plan = pd.Series(hist.shift(364).reindex(fut).fillna(0).values, index=fut)
    hist.loc[fut] = plan.values
    return hist.fillna(0).astype(int)


def black_friday(year):
    nov = pd.date_range(f"{year}-11-01", f"{year}-11-30")
    return nov[nov.dayofweek == 4][3]          # cuarto viernes de noviembre


def calendario(idx):
    co = holidays.Colombia(years=range(idx.min().year, idx.max().year + 2))
    f = pd.DataFrame(index=idx)
    f["dia_semana"] = idx.dayofweek
    f["dia_mes"] = idx.day
    f["mes"] = idx.month
    f["semana_anio"] = idx.isocalendar().week.values.astype(int)
    f["festivo"] = [int(d in co) for d in idx.date]
    bf = {y: black_friday(y) for y in range(idx.min().year, idx.max().year + 2)}
    f["dias_a_black_friday"] = [(d - bf[d.year]).days if abs((d - bf[d.year]).days) <= 10 else 99
                                for d in idx]
    f["dias_a_navidad"] = [(pd.Timestamp(d.year, 12, 24) - d).days if d.month == 12 else 99
                           for d in idx]
    f["quincena"] = idx.day.isin([1, 2, 15, 16, 30, 31]).astype(int)
    return f


def _nivel_base(y, campanas):
    """Nivel base (log): mediana móvil de 8 semanas de los días SIN campaña."""
    y_base = y.where(campanas.reindex(y.index).fillna(0) == 0)
    return y_base.rolling(56, min_periods=15).median().ffill()


def construir_dataset(serie, campanas, origenes, con_objetivo=True):
    """
    Enfoque de pronóstico DIRECTO: para cada fecha de origen se crean HORIZONTE
    filas (h = 1..31). Las variables son el calendario de la fecha objetivo, el
    nivel base conocido en el origen y el patrón del año anterior. Así el modelo
    nunca usa información posterior al origen.
    """
    idx = pd.date_range(serie.index.min(), max(origenes) + pd.Timedelta(days=HORIZONTE))
    y = np.log1p(serie.reindex(idx))
    camp = campanas.reindex(idx).fillna(0).astype(int)
    nivel = _nivel_base(y, camp)
    cal = calendario(idx)
    cal["campana"] = camp.values
    inicio = (cal["campana"].diff() == 1).cumsum()
    cal["dia_de_campana"] = np.where(cal["campana"] == 1,
                                     cal.groupby(inicio).cumcount().clip(upper=45), -1)
    filas = []
    for o in origenes:
        fechas = pd.date_range(o + pd.Timedelta(days=1), periods=HORIZONTE)
        f = cal.loc[fechas].copy()
        f["h"] = np.arange(1, HORIZONTE + 1)
        f["origen"] = o
        f["nivel"] = nivel.get(o, np.nan)
        # Patrón del año anterior relativo al nivel base de ese momento
        f["lag_364"] = y.reindex(fechas - pd.Timedelta(days=364)).values - nivel.get(
            o - pd.Timedelta(days=364), np.nan)
        f["lag_371"] = y.reindex(fechas - pd.Timedelta(days=371)).values - nivel.get(
            o - pd.Timedelta(days=364), np.nan)
        if con_objetivo:
            f["y"] = y.reindex(fechas).values
        filas.append(f)
    return pd.concat(filas)


def entrenar_y_predecir(serie, origen, campanas_futuras=None, campanas=None):
    """Entrena con datos hasta `origen` y pronostica los HORIZONTE días siguientes.
    `campanas`: calendario de campañas. En el backtest se usa el calendario real del
    mes evaluado, porque el negocio planea sus campañas con anticipación."""
    hist = serie[serie.index <= origen]
    if campanas is None:
        campanas = calendario_campanas(hist, origen, campanas_futuras)
    # Orígenes de entrenamiento: cada 7 días, con el horizonte completo dentro de la historia
    inicio = pd.Timestamp("2020-07-01")
    orig_train = pd.date_range(inicio, origen - pd.Timedelta(days=HORIZONTE), freq="7D")
    train = construir_dataset(hist, campanas, list(orig_train)).dropna(
        subset=["y", "nivel", "lag_364"])
    model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.04, max_leaf_nodes=31,
                                          min_samples_leaf=30, l2_regularization=1.0,
                                          random_state=RANDOM_STATE)
    model.fit(train[FEATURES], train["y"] - train["nivel"])
    fut = construir_dataset(hist, campanas, [origen], con_objetivo=False)
    yhat = model.predict(fut[FEATURES]) + fut["nivel"].values
    return pd.Series(np.expm1(yhat), index=fut.index), model


def baselines(serie, origen):
    fut = pd.date_range(origen + pd.Timedelta(days=1), periods=HORIZONTE)
    hist = serie[serie.index <= origen]
    # 1) Ingenuo semanal: promedio de las últimas 4 semanas del mismo día de la semana
    ult = hist.tail(28)
    perfil = ult.groupby(ult.index.dayofweek).mean()
    ingenuo = pd.Series([perfil[d.dayofweek] for d in fut], index=fut)
    # 2) Estacional anual: mismo día (364 días antes) ajustado por el crecimiento interanual
    crec = hist.tail(90).sum() / hist.shift(364).tail(90).sum()
    estacional = pd.Series([hist.get(d - pd.Timedelta(days=364), np.nan) * crec for d in fut],
                           index=fut)
    return ingenuo, estacional


def wape(real, pred):
    return float(np.abs(real - pred).sum() / real.sum() * 100)


def backtest(serie, origenes=None):
    if origenes is None:
        ult = serie.index.max()
        meses = [ult - pd.DateOffset(months=k) for k in (0, 1, 2, 12)]   # meses a evaluar
        origenes = [pd.Timestamp(m.year, m.month, 1) - pd.Timedelta(days=1) for m in meses]
    filas, detalle = [], []
    campanas_reales = detectar_campanas(serie)
    for o in origenes:
        pred, _ = entrenar_y_predecir(serie, o, campanas=campanas_reales)
        ing, est = baselines(serie, o)
        real = serie.reindex(pred.index).dropna()
        mes = f"{(o + pd.Timedelta(days=1)):%Y-%m}"
        for nombre, p in [("Gradient Boosting", pred), ("Ingenuo semanal", ing),
                          ("Estacional anual", est)]:
            filas.append({"mes_evaluado": mes, "modelo": nombre,
                          "WAPE_%": round(wape(real, p.reindex(real.index)), 1),
                          "error_total_mes_%": round((p.reindex(real.index).sum() / real.sum() - 1)
                                                     * 100, 1)})
        detalle.append(pd.DataFrame({"real": real, "gbm": pred.reindex(real.index),
                                     "mes": mes}))
    res = pd.DataFrame(filas)
    resumen = res.groupby("modelo")[["WAPE_%"]].mean().round(1).sort_values("WAPE_%")
    return res, resumen, pd.concat(detalle)


def tasas_sac(detalle, serie):
    """Interacciones e inconformidades por cada 1.000 pedidos web en el mes etiquetado."""
    ini, fin = detalle["Fecha"].min(), detalle["Fecha"].max()
    pedidos = serie[ini:fin].sum()
    canal = detalle.groupby("Canal")["Registro_ID"].nunique() / pedidos * 1000
    inc = (detalle[detalle["Es_Inconformidad"]].groupby("Promesa")["Registro_ID"].nunique()
           / pedidos * 1000)
    humanas = detalle[detalle["Nivel_1"] != "bot"]
    return {"pedidos_mes": int(pedidos),
            "interacciones_x1000_pedidos": canal.round(1),
            "inconformidades_x1000_pedidos": inc.round(2),
            "interacciones_humanas_x1000_pedidos": round(humanas["Registro_ID"].nunique()
                                                         / pedidos * 1000, 1)}


def proyectar_sac(pronostico, tasas):
    total = pronostico.sum()
    canal = (tasas["interacciones_x1000_pedidos"] * total / 1000).round(0)
    inc = (tasas["inconformidades_x1000_pedidos"] * total / 1000).round(0)
    humanas_dia = pronostico * tasas["interacciones_humanas_x1000_pedidos"] / 1000
    asesores = np.ceil(humanas_dia / INTERACCIONES_POR_ASESOR_DIA)
    return canal, inc, pd.DataFrame({"pedidos": pronostico.round(0),
                                     "interacciones_humanas": humanas_dia.round(0),
                                     "asesores_requeridos": asesores})


def plot_pronostico(serie, pronostico, bt_detalle):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5))
    s = serie[serie.index >= serie.index.max() - pd.Timedelta(days=150)]
    axes[0].plot(s.index, s.values, color=COLOR_MAIN, lw=1.4, label="Real")
    axes[0].plot(pronostico.index, pronostico.values, color=COLOR_ACCENT, lw=2,
                 label="Pronóstico")
    axes[0].axvline(serie.index.max(), color=COLOR_GREY, ls=":")
    axes[0].set_title("Pedidos web diarios: últimos 5 meses y pronóstico del mes siguiente")
    axes[0].legend()
    meses_nov = sorted(m for m in bt_detalle["mes"].unique() if m.endswith("-11"))
    mes_ej = meses_nov[-1] if meses_nov else bt_detalle["mes"].max()
    ejemplo = bt_detalle[bt_detalle["mes"] == mes_ej]
    axes[1].plot(ejemplo.index, ejemplo["real"], color=COLOR_MAIN, marker=".", label="Real")
    axes[1].plot(ejemplo.index, ejemplo["gbm"], color=COLOR_ACCENT, marker=".",
                 label="Pronóstico (backtest)")
    axes[1].set_title(f"Backtest en un mes con Black Friday ({ejemplo['mes'].iloc[0]})")
    axes[1].legend()
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "05_pronostico_pedidos.png", bbox_inches="tight")
    return fig
