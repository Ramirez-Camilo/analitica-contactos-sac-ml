"""Análisis descriptivo: replica en Python los indicadores del tablero de Power BI."""
import matplotlib.pyplot as plt
import pandas as pd

from config import COLOR_ACCENT, COLOR_GREY, COLOR_MAIN, COLOR_OK, FIGURES

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.titleweight": "bold",
                     "axes.titlesize": 12, "font.size": 10})

# Indicadores de entrega vs. pedidos web (metas tomadas de las medidas DAX del tablero).
# Nota: en el tablero, el error en despacho se divide por los pedidos de las fuentes
# con despacho; aquí se usa el total de pedidos web como aproximación.
KPIS_ENTREGA = {
    "% Demora en entrega": (("INC_ENT", ["Q_Demora_Ent", "Q_Demora_Ent_Servientrega",
                                         "Q_Demora_Ent_Zubale"]), 0.0050),
    "% Error en despacho": (("INC_ENT", ["Q_Err_Despacho"]), 0.0006),
    "% Faltante sin stock": (("INC_ENT", ["Q_Faltante_SinStock"]), 0.0015),
}


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")


def kpis(detalle):
    inc = detalle[detalle["Es_Inconformidad"]]
    causa = inc.groupby("Nivel_2")["Registro_ID"].nunique().sort_values(ascending=False)
    canal_inc = inc.groupby("Canal")["Registro_ID"].nunique().sort_values(ascending=False)
    return {
        "periodo": f"{detalle['Fecha'].min():%Y-%m-%d} a {detalle['Fecha'].max():%Y-%m-%d}",
        "total_interacciones": int(detalle["Registro_ID"].nunique()),
        "resueltas_en_bot_%": round((detalle["Nivel_1"] == "bot").mean() * 100, 1),
        "total_inconformidades": int(inc["Registro_ID"].nunique()),
        "inconformidades_%_interacciones": round(inc["Registro_ID"].nunique()
                                                  / detalle["Registro_ID"].nunique() * 100, 2),
        "causa_raiz_principal": f"{causa.index[0]} ({causa.iloc[0]} casos)" if len(causa) else "",
        "canal_mayor_incidencia": canal_inc.index[0] if len(canal_inc) else "",
        "homologadas_%": round((detalle["Estado_Homologacion"] == "Homologada").mean() * 100, 2),
    }


def kpis_entrega(detalle, pedidos):
    ini, fin = detalle["Fecha"].min(), detalle["Fecha"].max()
    total_pedidos = pedidos[ini:fin].sum()
    filas = []
    for nombre, ((n1, n2), meta) in KPIS_ENTREGA.items():
        casos = detalle[(detalle["Nivel_1"] == n1) & detalle["Nivel_2"].isin(n2)]["Registro_ID"].nunique()
        valor = casos / total_pedidos if total_pedidos else 0
        filas.append({"indicador": nombre, "casos": casos, "pedidos_web": int(total_pedidos),
                      "valor_%": round(valor * 100, 3), "meta_%": meta * 100,
                      "cumple": valor <= meta})
    return pd.DataFrame(filas)


def plot_canales(detalle):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1, 1.5]})
    c = detalle.groupby("Canal")["Registro_ID"].nunique().sort_values()
    axes[0].barh(c.index, c.values, color=COLOR_MAIN)
    for i, v in enumerate(c.values):
        axes[0].text(v, i, f" {v:,}", va="center", fontsize=9)
    axes[0].set_title("Interacciones por canal")
    diario = detalle.pivot_table(index="Fecha", columns="Canal", values="Registro_ID",
                                 aggfunc="nunique").fillna(0)
    diario.plot(ax=axes[1], lw=1.6)
    axes[1].set_title("Interacciones diarias por canal")
    axes[1].set_xlabel("")
    axes[1].legend(fontsize=8, ncol=5)
    _save(fig, "01_interacciones_canal")
    return fig


def plot_intencion(detalle):
    t = pd.crosstab(detalle["Canal"], detalle["Intencion"], normalize="index") * 100
    orden = ["Resuelto_en_bot", "Asesoria_compra", "Solicitud_info", "Sin_stock",
             "Inconformidad", "Otros"]
    t = t[[c for c in orden if c in t.columns]]
    fig, ax = plt.subplots(figsize=(11, 4))
    t.plot.barh(stacked=True, ax=ax, colormap="Set2", width=0.75)
    ax.set_xlabel("% de interacciones del canal")
    ax.set_title("Intención del cliente por canal")
    ax.legend(fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    _save(fig, "02_intencion_canal")
    return fig


def plot_inconformidades(detalle):
    inc = detalle[detalle["Es_Inconformidad"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    p = inc.groupby("Promesa")["Registro_ID"].nunique().sort_values()
    axes[0].barh(p.index, p.values, color=COLOR_ACCENT)
    axes[0].set_title("Inconformidades por promesa")
    r = inc.groupby("Nivel_2")["Registro_ID"].nunique().sort_values().tail(8)
    axes[1].barh(r.index, r.values, color=COLOR_MAIN)
    axes[1].set_title("Causas raíz principales (Nivel 2)")
    fig.tight_layout()
    _save(fig, "03_inconformidades")
    return fig


def plot_kpis_entrega(tabla):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    colores = [COLOR_OK if c else COLOR_ACCENT for c in tabla["cumple"]]
    ax.barh(tabla["indicador"], tabla["valor_%"], color=colores, label="Real")
    ax.scatter(tabla["meta_%"], tabla["indicador"], color="black", marker="|", s=400,
               label="Meta", zorder=3)
    for i, (v, m) in enumerate(zip(tabla["valor_%"], tabla["meta_%"])):
        ax.text(max(v, m), i, f"  {v:.2f}% (meta {m:.2f}%)", va="center", fontsize=9)
    ax.set_xlabel("% sobre pedidos web del mes")
    ax.set_title("Indicadores de entrega vs. meta")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, max(tabla["valor_%"].max(), tabla["meta_%"].max()) * 1.8)
    _save(fig, "04_kpis_entrega")
    return fig
