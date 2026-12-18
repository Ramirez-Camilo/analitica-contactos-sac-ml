"""Configuración central: rutas, archivos y parámetros de negocio."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_SAMPLE = ROOT / "data" / "sample"
MAESTRO = ROOT / "data" / "maestro" / "Maestro_Etiquetas_Unificado.xlsx"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# Archivos de muestra (anonimizados) incluidos en el repositorio
SAMPLE_DETALLE = DATA_SAMPLE / "detalle_casos_muestra.csv"
SAMPLE_PEDIDOS = DATA_SAMPLE / "pedidos_web_diarios_muestra.csv"

# Archivos reales (NO se suben a GitHub). Si existen, el pipeline los usa.
#  - Detalle: salida del script src/etl/consolidar_etiquetas.py (hoja Detalle_Casos)
#  - Pedidos: CSV con columnas fecha, pedidos_web   (o una base de ventas con
#    columnas Fecha y Orden; se cuentan órdenes únicas por día)
RAW_DETALLE = DATA_RAW / "Consolidado_y_Detalle_Etiquetas.xlsx"
RAW_PEDIDOS = DATA_RAW / "pedidos_web_diarios.csv"

# Categorías de negocio (igual que las medidas DAX del tablero)
NIVELES_INCONFORMIDAD = ["INC_ENT", "INC_PROD", "INC_RES", "INC_SERV"]
PROMESA = {
    "INC_ENT": "Inconformidad_Entrega",
    "INC_PROD": "Inconformidad_Producto",
    "INC_RES": "Inconformidad_Resolucion",
    "INC_SERV": "Inconformidad_Servicio",
}
CANALES_BOT = ["OCT8NE", "WHATSAPP"]

# Supuesto para dimensionar el equipo: interacciones que atiende un asesor por día
INTERACCIONES_POR_ASESOR_DIA = 80

RANDOM_STATE = 42
COLOR_MAIN = "#3D405B"
COLOR_ACCENT = "#E07A5F"
COLOR_OK = "#81B29A"
COLOR_GREY = "#9E9E9E"
