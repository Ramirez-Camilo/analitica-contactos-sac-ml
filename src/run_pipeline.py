"""
Ejecuta todo el proyecto: descriptivo -> pronóstico de demanda -> riesgo desde el
bot -> homologación asistida. Guarda gráficos en reports/figures y resultados en
reports/.

Uso:
    python src/run_pipeline.py
    python src/run_pipeline.py --detalle ruta/Detalle.xlsx --pedidos ruta/pedidos.csv
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")

import demanda as dm
import descriptive as d
import homologacion_ml as hm
import riesgo_bot as rb
from config import REPORTS
from data_loader import load_detalle, load_pedidos


def main(path_detalle=None, path_pedidos=None):
    detalle = load_detalle(path_detalle)
    pedidos = load_pedidos(path_pedidos)
    REPORTS.mkdir(exist_ok=True)

    print("\n=== 1. Descriptivo ===")
    k = d.kpis(detalle)
    for key, v in k.items():
        print(f"  {key}: {v}")
    entrega = d.kpis_entrega(detalle, pedidos)
    print(entrega.to_string(index=False))
    for plot in (d.plot_canales, d.plot_intencion, d.plot_inconformidades):
        plot(detalle)
    d.plot_kpis_entrega(entrega)

    print("\n=== 2. Pronóstico de demanda ===")
    bt, bt_resumen, bt_detalle = dm.backtest(pedidos)
    print(bt.to_string(index=False))
    print(bt_resumen.to_string())
    origen = pedidos.index.max()
    pron, _ = dm.entrenar_y_predecir(pedidos, origen)
    tasas = dm.tasas_sac(detalle, pedidos)
    canal, inc, diario = dm.proyectar_sac(pron, tasas)
    print(f"Pedidos web pronosticados ({pron.index.min():%Y-%m-%d} a {pron.index.max():%Y-%m-%d}): "
          f"{pron.sum():,.0f}")
    print("Interacciones esperadas por canal:\n" + canal.to_string())
    print("Inconformidades esperadas por promesa:\n" + inc.to_string())
    print(f"Asesores requeridos (pico diario): {int(diario['asesores_requeridos'].max())}")
    diario.to_csv(REPORTS / "pronostico_diario.csv")
    dm.plot_pronostico(pedidos, pron, bt_detalle)

    print("\n=== 3. Riesgo desde el recorrido del bot ===")
    res_bot, modelos, curvas = rb.entrenar_y_evaluar(detalle)
    print(res_bot.to_string())
    rb.plot_resultados(curvas, modelos)

    print("\n=== 4. Homologación asistida ===")
    train, tax = hm.dataset_entrenamiento(detalle)
    val = hm.validar(train)
    print(val)
    sug, _ = hm.sugerir(detalle, train, tax)
    sug.to_csv(REPORTS / "sugerencias_homologacion.csv", index=False, encoding="utf-8-sig")
    print(sug.head(10).to_string(index=False))

    metricas = {
        "kpis": k,
        "kpis_entrega": entrega.to_dict(orient="records"),
        "pronostico_backtest": bt.to_dict(orient="records"),
        "pronostico_wape_promedio": bt_resumen["WAPE_%"].to_dict(),
        "pronostico_pedidos_mes_siguiente": round(float(pron.sum())),
        "interacciones_esperadas": canal.to_dict(),
        "inconformidades_esperadas": inc.to_dict(),
        "riesgo_bot": res_bot.to_dict(orient="index"),
        "homologacion_validacion": val,
    }
    with open(REPORTS / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2, default=str)
    print("\nListo: reports/figures, reports/metricas.json, reports/pronostico_diario.csv "
          "y reports/sugerencias_homologacion.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--detalle")
    ap.add_argument("--pedidos")
    a = ap.parse_args()
    main(a.detalle, a.pedidos)
