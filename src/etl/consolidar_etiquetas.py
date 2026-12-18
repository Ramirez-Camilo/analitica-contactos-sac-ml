# CONSOLIDACIÓN DE ETIQUETAS SAC
# Zendesk + Oct8ne + WhatsApp + Redes + Llamadas
# Maestro: Maestro_Etiquetas_Unificado.xlsx
#
# REGLAS CLAVE
# - Detalle_Casos = UNA fila por registro original con etiqueta.
# - OCT8NE / WHATSAPP: '||' separa bloques externos; '|' separa niveles.
# - REDES / LLAMADAS: NUNCA interpretan '||'; '|' es jerarquía.
# - BOT: se eliminan de la SECUENCIA los flujos derivados bot_calificacion* y
#   bot_acepta/no_acepta_tyc. La sesión solo se excluye si, después de retirarlos,
#   no queda ninguna otra etiqueta/bloque. Otros bot_* conservan la interacción como 'bot'.
# - El resumen se deriva del detalle ancho, sin multiplicar casos.
# ============================================================

import os
import re
import unicodedata
import warnings
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache

import pandas as pd

warnings.filterwarnings("ignore")

try:
    from google.colab import files
except Exception:
    class files:
        @staticmethod
        def download(ruta):
            print(f"Archivo listo: {ruta}")

# ============================================================
# 1. CONFIGURACIÓN
# ============================================================
CARPETA_DATOS = "/content" if os.path.isdir("/content") else "/mnt/data"
SALIDA = os.path.join(CARPETA_DATOS, "Consolidado_y_Detalle_Etiquetas.xlsx")

# None = se infiere por la moda mensual de cada fuente.
# Para fijarlo: "2026-08"
MES_OBJETIVO = "2026-11"

# True = solo toma el mes objetivo. Recomendado para consolidación mensual.
FILTRAR_POR_MES = True

# False = excluye filas cuyo campo principal de etiquetas está vacío.
# Esto hace que WhatsApp/Oct8ne coincidan con los registros realmente etiquetados.
INCLUIR_SIN_ETIQUETA = False

DETENER_SI_HAY_MULTIPLES_ARCHIVOS = True

# Para noviembre se fuerza el archivo completo de Oct8ne para evitar
# seleccionar por accidente una exportación parcial.
ARCHIVO_OCT8NE_FORZADO = "Octaine_Noviembre.csv"
ARCHIVO_WHATSAPP_FORZADO = "WhatsApp_Noviembre.csv"

MESES_ES = {
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril",
    5: "Mayo", 6: "Junio", 7: "Julio", 8: "Agosto",
    9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"
}
VALORES_VACIOS = {"", "nan", "none", "nat", "<na>", "n/a", "na", "null", "-"}
EXTENSIONES_VALIDAS = {".xlsx", ".xls", ".csv"}

# ============================================================
# 2. TEXTO, COLUMNAS, FECHAS Y ARCHIVOS
# ============================================================
@lru_cache(maxsize=200000)
def _reparar_mojibake_str(texto):
    marcadores = ("Ã", "Â", "â€", "â€™", "â€œ", "â€", "ðŸ", "�")
    def puntaje(s):
        return sum(s.count(m) for m in marcadores)
    for _ in range(2):
        if puntaje(texto) == 0:
            break
        candidatos = []
        for encoding in ("cp1252", "latin-1"):
            try:
                candidatos.append(texto.encode(encoding).decode("utf-8"))
            except Exception:
                pass
        if not candidatos:
            break
        candidato = min(candidatos, key=puntaje)
        if puntaje(candidato) < puntaje(texto):
            texto = candidato
        else:
            break
    return texto


def limpiar_texto(valor):
    if valor is None or pd.isna(valor):
        return ""
    texto = _reparar_mojibake_str(str(valor)).replace("\xa0", " ").strip()
    texto = re.sub(r"\s+", " ", texto)
    return "" if texto.casefold() in VALORES_VACIOS else texto


@lru_cache(maxsize=200000)
def quitar_acentos(texto):
    texto = unicodedata.normalize("NFKD", str(texto))
    return "".join(c for c in texto if not unicodedata.combining(c))


@lru_cache(maxsize=200000)
def clave_general(texto):
    texto = quitar_acentos(limpiar_texto(texto)).lower()
    return re.sub(r"[^a-z0-9]+", "", texto)


clave_columna = clave_general


def limpiar_id(valor):
    texto = limpiar_texto(valor)
    texto = re.sub(r"\.0$", "", texto)
    return texto


def titulo_asesor(valor, por_defecto="Sin Asesor"):
    texto = limpiar_texto(valor)
    return texto.title() if texto else por_defecto


def buscar_columna(df, candidatos, obligatorio=True):
    if isinstance(candidatos, str):
        candidatos = [candidatos]
    mapa = {clave_columna(c): c for c in df.columns}
    for cand in candidatos:
        k = clave_columna(cand)
        if k in mapa:
            return mapa[k]
    for cand in candidatos:
        k = clave_columna(cand)
        for kc, original in mapa.items():
            if k and (k in kc or kc in k):
                return original
    if obligatorio:
        raise KeyError(f"No se encontró columna {candidatos}. Disponibles: {list(df.columns)}")
    return None


def parsear_fecha_robusta(serie):
    """
    Corrige el problema de Zendesk con fechas ISO YYYY-MM-DD.
    - ISO -> yearfirst=True (sin dayfirst).
    - Fechas tipo DD/MM/YYYY -> dayfirst=True.
    - Serial de Excel -> origen 1899-12-30.
    """
    s = serie.copy()
    resultado = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")

    numerico = pd.to_numeric(s, errors="coerce")
    mask_serial = numerico.between(20000, 60000, inclusive="both")
    if mask_serial.any():
        resultado.loc[mask_serial] = pd.to_datetime(
            numerico.loc[mask_serial], unit="D", origin="1899-12-30", errors="coerce"
        )

    texto = s.astype("string").fillna("").str.strip()
    texto = texto.str.replace(r"\s+[A-Za-z]{2,6}\s+[+-]\d{4}$", "", regex=True)

    pendientes = resultado.isna() & texto.ne("")
    iso = pendientes & texto.str.match(r"^\d{4}-\d{1,2}-\d{1,2}(?:[T\s]|$)")
    if iso.any():
        try:
            resultado.loc[iso] = pd.to_datetime(texto.loc[iso], errors="coerce", format="mixed")
        except TypeError:
            resultado.loc[iso] = pd.to_datetime(texto.loc[iso], errors="coerce")

    resto = resultado.isna() & texto.ne("")
    if resto.any():
        try:
            resultado.loc[resto] = pd.to_datetime(
                texto.loc[resto], errors="coerce", dayfirst=True, format="mixed"
            )
        except TypeError:
            resultado.loc[resto] = pd.to_datetime(
                texto.loc[resto], errors="coerce", dayfirst=True
            )

    try:
        if resultado.dt.tz is not None:
            resultado = resultado.dt.tz_localize(None)
    except Exception:
        pass
    return resultado


def leer_csv_robusto(ruta):
    errores = []
    for encoding in ["utf-8-sig", "utf-8", "cp1252", "latin-1"]:
        for sep in [";", ","]:
            try:
                df = pd.read_csv(ruta, sep=sep, encoding=encoding, dtype=object, low_memory=False)
                if df.shape[1] > 1:
                    return df
            except Exception as e:
                errores.append(str(e))
    raise ValueError(f"No fue posible leer {ruta}. Último error: {errores[-1] if errores else 'desconocido'}")


def leer_tabla(ruta, sheet_name=0):
    ext = os.path.splitext(ruta)[1].lower()
    if ext == ".csv":
        return leer_csv_robusto(ruta)
    return pd.read_excel(ruta, sheet_name=sheet_name, dtype=object)


def listar_archivos():
    archivos = []
    for nombre in os.listdir(CARPETA_DATOS):
        ruta = os.path.join(CARPETA_DATOS, nombre)
        if os.path.isfile(ruta) and os.path.splitext(nombre)[1].lower() in EXTENSIONES_VALIDAS:
            if os.path.abspath(ruta) != os.path.abspath(SALIDA):
                archivos.append(ruta)
    return archivos


NOMBRES_ARCHIVOS = listar_archivos()


def buscar_archivo(incluye, excluye=None, exacto=None):
    excluye = excluye or []
    if exacto:
        for ruta in NOMBRES_ARCHIVOS:
            if os.path.basename(ruta).casefold() == exacto.casefold():
                return ruta
    if isinstance(incluye, str):
        incluye = [incluye]
    candidatos = []
    for ruta in NOMBRES_ARCHIVOS:
        base = clave_general(os.path.basename(ruta))
        if any(clave_general(x) in base for x in incluye) and not any(
            clave_general(x) in base for x in excluye
        ):
            candidatos.append(ruta)
    if not candidatos:
        raise FileNotFoundError(f"No encontré archivo para {incluye}.")
    if len(candidatos) > 1 and DETENER_SI_HAY_MULTIPLES_ARCHIVOS:
        raise ValueError(
            f"Hay varios candidatos para {incluye}: " + ", ".join(os.path.basename(x) for x in candidatos)
        )
    return candidatos[0]


ruta_oct8ne_forzada = os.path.join(CARPETA_DATOS, ARCHIVO_OCT8NE_FORZADO)
ruta_whatsapp_forzada = os.path.join(CARPETA_DATOS, ARCHIVO_WHATSAPP_FORZADO)

if not os.path.isfile(ruta_oct8ne_forzada):
    raise FileNotFoundError(
        f"No encontré el archivo obligatorio de Oct8ne: {ARCHIVO_OCT8NE_FORZADO}"
    )
if not os.path.isfile(ruta_whatsapp_forzada):
    raise FileNotFoundError(
        f"No encontré el archivo obligatorio de WhatsApp: {ARCHIVO_WHATSAPP_FORZADO}"
    )

ARCHIVOS = {
    "zendesk": buscar_archivo("zendesk", excluye=["etiquetas"]),
    "oct8ne": ruta_oct8ne_forzada,
    "whatsapp": ruta_whatsapp_forzada,
    "redes": buscar_archivo("redes", excluye=["smoketest"]),
    "llamadas": buscar_archivo("llamadas", excluye=["smoketest"]),
    "maestro": buscar_archivo("maestroetiquetasunificado", exacto="Maestro_Etiquetas_Unificado.xlsx"),
}

print("Archivos detectados:")
for k, v in ARCHIVOS.items():
    print(f"  {k:10s}: {os.path.basename(v)}")

# ============================================================
# 3. LEER FUENTES E INFERIR MES
# ============================================================
zendesk = leer_tabla(ARCHIVOS["zendesk"])
oct8ne = leer_tabla(ARCHIVOS["oct8ne"])
whatsapp = leer_tabla(ARCHIVOS["whatsapp"])
redes = leer_tabla(ARCHIVOS["redes"])

print("\nVALIDACIÓN DE ARCHIVOS FUENTE")
print(f"  Oct8ne   : {os.path.basename(ARCHIVOS['oct8ne'])} -> {len(oct8ne):,} filas")
print(f"  WhatsApp : {os.path.basename(ARCHIVOS['whatsapp'])} -> {len(whatsapp):,} filas")

# Control opcional: número de filas esperado en la exportación completa de Oct8ne.
# Evita consolidar por accidente una exportación parcial. None = no validar.
FILAS_ESPERADAS_OCT8NE = None
if FILAS_ESPERADAS_OCT8NE is not None and len(oct8ne) != FILAS_ESPERADAS_OCT8NE:
    raise ValueError(
        f"Oct8ne tiene {len(oct8ne):,} filas, pero se esperaban {FILAS_ESPERADAS_OCT8NE:,}. "
        f"Revisa que hayas subido el archivo {ARCHIVO_OCT8NE_FORZADO} completo."
    )


def leer_llamadas(ruta):
    if os.path.splitext(ruta)[1].lower() == ".csv":
        return leer_csv_robusto(ruta)
    xls = pd.ExcelFile(ruta)
    hojas = [s for s in xls.sheet_names if "master" not in clave_general(s) and "maestro" not in clave_general(s)]
    bloques = []
    for hoja in hojas:
        temp = pd.read_excel(ruta, sheet_name=hoja, dtype=object)
        temp["__HOJA_ORIGEN__"] = hoja
        bloques.append(temp)
    return pd.concat(bloques, ignore_index=True, sort=False)


llamadas = leer_llamadas(ARCHIVOS["llamadas"])

# Fechas por canal
c_z_fecha = buscar_columna(zendesk, ["Ticket creado - Marca de tiempo", "Ticket creado - Fecha"])
fecha_z = parsear_fecha_robusta(zendesk[c_z_fecha])

c_o_fecha = buscar_columna(oct8ne, "Fecha")
c_o_hora = buscar_columna(oct8ne, "Hora", False)
if c_o_hora:
    fecha_o = parsear_fecha_robusta(
        oct8ne[c_o_fecha].astype("string").fillna("") + " " + oct8ne[c_o_hora].astype("string").fillna("")
    )
else:
    fecha_o = parsear_fecha_robusta(oct8ne[c_o_fecha])

c_w_fecha = buscar_columna(whatsapp, ["StartDateUtc", "Start Date Utc"])
fecha_w = parsear_fecha_robusta(whatsapp[c_w_fecha])

c_r_fecha = buscar_columna(redes, ["Date", "Fecha"])
fecha_r = parsear_fecha_robusta(redes[c_r_fecha])

c_l_fecha = buscar_columna(llamadas, "FECHA")
fecha_l = parsear_fecha_robusta(llamadas[c_l_fecha])


def periodo_modal(serie):
    x = serie.dropna()
    if x.empty:
        return None
    return x.dt.to_period("M").value_counts().index[0]


def inferir_periodo():
    if MES_OBJETIVO:
        return pd.Period(MES_OBJETIVO, freq="M")
    modos = [periodo_modal(s) for s in [fecha_z, fecha_o, fecha_w, fecha_r, fecha_l]]
    modos = [x for x in modos if x is not None]
    if not modos:
        raise ValueError("No fue posible inferir el mes.")
    return pd.Series(modos).value_counts().index[0]


PERIODO = inferir_periodo()
MES_TEXTO = f"{MESES_ES[PERIODO.month]} {PERIODO.year}"
print(f"\nMes objetivo: {MES_TEXTO}")

# ============================================================
# 4. CARGAR MAESTRO UNIFICADO
# ============================================================
RUTA_MAESTRO = ARCHIVOS["maestro"]
taxonomia = pd.read_excel(RUTA_MAESTRO, sheet_name="01_Taxonomia", dtype=object)
mapeo_zendesk = pd.read_excel(RUTA_MAESTRO, sheet_name="02_Mapeo_Zendesk", dtype=object)
alias_maestro = pd.read_excel(RUTA_MAESTRO, sheet_name="03_Alias", dtype=object)
tiendas_maestro = pd.read_excel(RUTA_MAESTRO, sheet_name="04_Tiendas", dtype=object)
colecciones_maestro = pd.read_excel(RUTA_MAESTRO, sheet_name="05_Colecciones", dtype=object)

RUTAS_OFICIALES = [limpiar_texto(x) for x in taxonomia["Ruta_Oficial"].dropna() if limpiar_texto(x)]
RUTA_POR_CLAVE = {clave_general(r): r for r in RUTAS_OFICIALES}
SEGMENTOS_RUTA = {r: [limpiar_texto(x) for x in r.split("|") if limpiar_texto(x)] for r in RUTAS_OFICIALES}

TIENDAS = {
    clave_general(x): limpiar_texto(x)
    for x in tiendas_maestro["Tienda_Oficial"].dropna()
    if limpiar_texto(x)
}
COLECCIONES = {
    clave_general(x): limpiar_texto(x)
    for x in colecciones_maestro["Coleccion_Oficial"].dropna()
    if limpiar_texto(x)
}

# Alias de segmento: los "Segmento normalizado" son normalizaciones de texto y
# se pueden usar en TODOS los canales aunque la columna Fuente diga ZENDESK.
ALIAS_SEGMENTO = {}
ALIAS_SIMPLE = {}
for _, row in alias_maestro.iterrows():
    a = limpiar_texto(row.get("Alias_Origen"))
    v = limpiar_texto(row.get("Valor_Oficial"))
    tipo = limpiar_texto(row.get("Tipo"))
    fuente = limpiar_texto(row.get("Fuente")).upper()
    if not a or not v:
        continue
    k = clave_general(a)
    if clave_general(tipo) == clave_general("Segmento normalizado") and "|" not in v:
        ALIAS_SEGMENTO[k] = v
    if fuente in {"", "GLOBAL", "TODOS", "TODAS"} or clave_general(tipo) == clave_general("Segmento normalizado"):
        ALIAS_SIMPLE[k] = v

# Compatibilidad con etiquetas reales encontradas en las bases históricas.
ALIAS_SIMPLE.update({
    clave_general("Asesoría_compra"): "AC|Asesoria",
    clave_general("ASESORIA_COMPRA"): "AC|Asesoria",
    clave_general("PREMIO Mario Hernández"): "Premio",
    clave_general("CAMBIOS"): "SI|Cambio_Producto",
    clave_general("REASIGNACIONES SIN STOCK"): "Reasignación de sin stock",
    clave_general("RESARCIMIENTO"): "Resarcimientos",
    clave_general("SIN STOCK"): "Sin_stock",
})

ALIAS_SEGMENTO.update({
    clave_general("Q_Serv_Tienda"): "Q_Servicio_Tienda",
    clave_general("Estado_pedidos_Marketplac"): "Estado_Ped_Mktplace",
})

# Alias humanos presentes en el export actual de Zendesk.
ALIAS_ZENDESK_HUMANO = {
    clave_general("ASESORIA EN COMPRA"): "AC",
    clave_general("SOLICITUD DE INFORMACIÓN"): "SI",
    clave_general("INCONFORMIDAD ENTREGA"): "INC_ENT",
    clave_general("INCONFORMIDAD PRODUCTO"): "INC_PROD",
    clave_general("INCONFORMIDAD SERVICIO"): "INC_SERV",
    clave_general("INCONFORMIDAD RESOLUCION"): "INC_RES",
    clave_general("Asesoría"): "Asesoria",
    clave_general("Cotizaciones"): "Cotizaciones",
    clave_general("Estado pedidos Marketplaces"): "Estado_Ped_Mktplace",
    clave_general("Devoluciones Dinero"): "DEV_De_Dinero",
    clave_general("DEVOLUCION DE DINERO"): "DEV_De_Dinero",
    clave_general("Bono Web"): "Bono_Web",
    clave_general("Estado de pedidos"): "Estado_Pedidos",
    clave_general("Taller"): "Taller",
    clave_general("Garantías"): "Garantias",
    clave_general("Arreglos"): "Arreglos",
    clave_general("Información casos abiertos"): "info_casos_abiertos",
    clave_general("Recursos Humanos"): "Recursos_Humanos",
    clave_general("Retracto"): "Retracto",
    clave_general("Web"): "Web",
    clave_general("Tienda Física"): "Tienda",
    clave_general("Facturación Electrónica"): "Factura_Electronica",
    clave_general("Presidencia"): "Presidencia",
    clave_general("Contabilidad"): "Contabilidad",
    clave_general("Bonos de regalo"): "Bonos_de_regalo",
    clave_general("Supresión de datos"): "Supresion_de_datos",
    clave_general("Código Descuento WEB"): "Cod_Desc_Web",
    clave_general("Cancelaciones"): "CANC",
    clave_general("ADDI - SISTECRÉDITO"): "Addi-sistecredito",
    clave_general("Devoluciones Producto"): "DEV_Producto",
    clave_general("Cedi"): "Cedi",
    clave_general("Atención en tienda"): "Q_Servicio_Tienda",
    clave_general("Casos taller"): "Q_Servicio_Taller",
    clave_general("Atención SAC"): "Q_Servicio_SAC",
    clave_general("Calidad"): "Q_Calidad_Prod",
    clave_general("Estado producto"): "Q_Prod_Mal_Estado",
    clave_general("Error de despacho"): "Q_Err_Despacho",
    clave_general("Demora en entrega"): "Q_Demora_Ent",
    clave_general("Novedad transportadora"): "Q_Ent_No_Ident",
    clave_general("entrega incompleta"): "Q_Err_Despacho",
    clave_general("OTRA REFERENCIA"): "Referencia",
    clave_general("OTRO COLOR"): "Color",
    clave_general("INCOMPLETO"): "Incompleto",
    clave_general("Mensajeria - servientrega"): "servientrega",
    clave_general("Entrega No identificada"): "Q_Ent_No_Ident",
}

# Índice de ocurrencia de segmentos para resolver etiquetas aisladas.
RUTAS_POR_SEGMENTO = defaultdict(list)
for ruta, segs in SEGMENTOS_RUTA.items():
    for pos, seg in enumerate(segs):
        RUTAS_POR_SEGMENTO[clave_general(seg)].append((ruta, pos))


def niveles_desde_ruta(ruta):
    segs = [limpiar_texto(x) for x in limpiar_texto(ruta).split("|") if limpiar_texto(x)]
    segs += [""] * (4 - len(segs))
    return segs[:4]


def prefijo_comun_para_segmento(segmento):
    candidatos = RUTAS_POR_SEGMENTO.get(clave_general(segmento), [])
    if not candidatos:
        return "", ""
    posiciones = {pos for _, pos in candidatos}
    if len(posiciones) != 1:
        return "", ""
    pos = next(iter(posiciones))
    prefijos = [SEGMENTOS_RUTA[r][:pos + 1] for r, _ in candidatos]
    primero = [clave_general(x) for x in prefijos[0]]
    if not all([clave_general(x) for x in p] == primero for p in prefijos):
        return "", ""
    ruta = "|".join(prefijos[0])
    estado = "Homologada" if clave_general(ruta) in RUTA_POR_CLAVE else "Parcial"
    return ruta, estado


def es_bot(valor):
    texto = quitar_acentos(limpiar_texto(valor)).casefold().strip()
    texto = re.sub(r"[\s\-]+", "_", texto)
    return texto.startswith("bot_")


def resolver_simple(raw):
    raw = limpiar_texto(raw)
    if not raw:
        return "", ["", "", "", ""], "Sin etiqueta", ""

    if es_bot(raw):
        if clave_general(raw) == clave_general("bot_calificacion"):
            return "bot_calificacion", ["bot_calificacion", "", "", ""], "Homologada", "Excepción BOT"
        return "bot", ["bot", "", "", ""], "Homologada", "BOT consolidado"

    # Dimensiones exactas antes de intentar taxonomía.
    k = clave_general(raw)
    if k in TIENDAS:
        return "", ["", "", "", ""], "Homologada", "Tienda"
    if k in COLECCIONES:
        return "", ["", "", "", ""], "Homologada", "Coleccion"

    if k in RUTA_POR_CLAVE:
        ruta = RUTA_POR_CLAVE[k]
        return ruta, niveles_desde_ruta(ruta), "Homologada", ""

    objetivo = ALIAS_SIMPLE.get(k, raw)
    if "|" in objetivo:
        ko = clave_general(objetivo)
        if ko in RUTA_POR_CLAVE:
            ruta = RUTA_POR_CLAVE[ko]
            return ruta, niveles_desde_ruta(ruta), "Homologada", "Alias de ruta"
        return objetivo, niveles_desde_ruta(objetivo), "Parcial", "Alias parcial"

    if clave_general(objetivo) in RUTA_POR_CLAVE:
        ruta = RUTA_POR_CLAVE[clave_general(objetivo)]
        return ruta, niveles_desde_ruta(ruta), "Homologada", ""

    ruta, estado = prefijo_comun_para_segmento(objetivo)
    if ruta:
        return ruta, niveles_desde_ruta(ruta), estado, "Etiqueta aislada resuelta por maestro"

    return "", ["", "", "", ""], "No homologada", f"Sin equivalencia para: {raw}"


def resolver_ruta(raw, fuente="GLOBAL"):
    raw = limpiar_texto(raw)
    if not raw:
        return resolver_simple(raw)

    if "|" not in raw:
        return resolver_simple(raw)

    # Exacta primero.
    if clave_general(raw) in RUTA_POR_CLAVE:
        ruta = RUTA_POR_CLAVE[clave_general(raw)]
        return ruta, niveles_desde_ruta(ruta), "Homologada", ""

    partes = [limpiar_texto(x) for x in raw.split("|") if limpiar_texto(x)]
    mapeadas = []
    for parte in partes:
        k = clave_general(parte)
        valor = ALIAS_SEGMENTO.get(k, parte)
        if fuente == "ZENDESK":
            valor = ALIAS_ZENDESK_HUMANO.get(k, valor)
        # Un segmento nunca debe convertirse aquí en una ruta completa.
        if "|" in valor:
            valor = valor.split("|")[-1]
        mapeadas.append(valor)

    candidata = "|".join(mapeadas)
    kc = clave_general(candidata)
    if kc in RUTA_POR_CLAVE:
        ruta = RUTA_POR_CLAVE[kc]
        return ruta, niveles_desde_ruta(ruta), "Homologada", "Normalización por segmentos"

    # Correcciones contextuales comunes.
    candidata2 = candidata
    if "Q_Prod_vs_Foto" in candidata2:
        candidata2 = candidata2.replace("|Materiales|", "|Material|")
        if candidata2.endswith("|Materiales"):
            candidata2 = candidata2[:-len("Materiales")] + "Material"
    if clave_general(candidata2) in RUTA_POR_CLAVE:
        ruta = RUTA_POR_CLAVE[clave_general(candidata2)]
        return ruta, niveles_desde_ruta(ruta), "Homologada", "Normalización contextual"

    # Buscar el prefijo oficial más largo compatible.
    claves = [clave_general(x) for x in mapeadas]
    compatibles = []
    for ruta, segs in SEGMENTOS_RUTA.items():
        s_keys = [clave_general(x) for x in segs]
        limite = min(len(claves), len(s_keys))
        coincidencias = 0
        for i in range(limite):
            if claves[i] == s_keys[i]:
                coincidencias += 1
            else:
                break
        if coincidencias:
            compatibles.append((coincidencias, ruta))
    if compatibles:
        mejor = max(x[0] for x in compatibles)
        mejores = [r for n, r in compatibles if n == mejor]
        prefijos = {"|".join(SEGMENTOS_RUTA[r][:mejor]) for r in mejores}
        if len(prefijos) == 1:
            pref = next(iter(prefijos))
            return pref, niveles_desde_ruta(pref), "Parcial", f"Prefijo homologado; original: {raw}"

    return "", ["", "", "", ""], "No homologada", f"Ruta no encontrada: {raw}"

# ============================================================
# 5. PARSEO ESPECÍFICO POR CANAL
# ============================================================
def bloques_oct8ne_whatsapp(valor):
    texto = limpiar_texto(valor)
    if not texto:
        return []
    if "||" in texto:
        return [limpiar_texto(x) for x in re.split(r"\s*\|\|\s*", texto) if limpiar_texto(x)]
    # Respaldo externo; '|' simple se conserva intacto.
    return [limpiar_texto(x) for x in re.split(r"\s*(?:,|;|\r?\n+)\s*", texto) if limpiar_texto(x)]


def bloque_bot(bloque):
    partes = [limpiar_texto(x) for x in limpiar_texto(bloque).split("|") if limpiar_texto(x)]
    if not partes:
        return False
    if es_bot(partes[0]):
        return True
    return clave_general(partes[0]) == clave_general("Bot") and len(partes) > 1 and es_bot(partes[1])


# Flujos automáticos derivados de una interacción.
# IMPORTANTE: se excluyen como ETIQUETAS, no como sesión completa.
# bot_calificacion incluye sus variantes de puntuación: bot_calificacion_1 ... _5.
CLAVES_TYC_EXCLUIDAS = {
    clave_general("bot_acepta_tyc"),
    clave_general("bot_no_acepta_tyc"),
}
PREFIJO_BOT_CALIFICACION = clave_general("bot_calificacion")

# BOT finales que SÍ son contactos y deben quedar clasificados como "bot".
# Se evalúan por el último bloque válido de la sesión.
BOTS_FINALES_CONTABLES = {
    clave_general("bot_menu_principal"),
    clave_general("bot_trf_agente"),
    clave_general("bot_agente_trf"),   # variante observada en Oct8ne
    clave_general("bot_sac"),
    clave_general("bot_estado_ped"),
    clave_general("bot_estado_pedido"),
}

# En WhatsApp este resultado pertenece al flujo de calificación/comentario
# y NO se toma como contacto independiente.
BOTS_WHATSAPP_NO_CONTABLES = {
    clave_general("bot_comentario_no"),
}


def es_flujo_automatico_excluido(bloque):
    """
    True si el bloque corresponde a un flujo derivado que NO debe contarse
    como contacto independiente: bot_acepta_tyc, bot_no_acepta_tyc o cualquier
    bot_calificacion / bot_calificacion_1 ... bot_calificacion_5.
    """
    partes = [limpiar_texto(x) for x in limpiar_texto(bloque).split("|") if limpiar_texto(x)]
    for parte in partes:
        k = clave_general(parte)
        if k in CLAVES_TYC_EXCLUIDAS or k.startswith(PREFIJO_BOT_CALIFICACION):
            return True
    return False


def seleccionar_oct8ne_whatsapp(valor):
    """
    SOLO OCT8NE/WHATSAPP.

    Reglas:
    1) '||' separa bloques externos; '|' separa la jerarquía interna.
    2) Primero se RETIRAN de la secuencia los bloques derivados:
       bot_calificacion*, bot_acepta_tyc y bot_no_acepta_tyc.
    3) La interacción NO se elimina si, después de retirarlos, queda cualquier
       otra etiqueta real o cualquier otro bot_* válido.
    4) Solo se excluye la interacción cuando los únicos bloques existentes eran
       precisamente los flujos derivados excluidos.
    5) Si queda una ruta real, se prioriza frente a los BOT. Si solo quedan otros
       bot_*, la sesión se conserva y se homologa como 'bot'.

    Ejemplo:
      bot_acepta_tyc||bot_menu_principal||bot_sac||bot_cambios_gtias||
      bot_agente_trf||INC_PROD|Q_Prod_vs_Foto|Material|Coleccion
    -> INC_PROD|Q_Prod_vs_Foto|Material|Coleccion

    Ejemplo solo BOT:
      bot_menu_principal||bot_acepta_tyc
    -> bot_menu_principal (la interacción se conserva como 'bot')
    """
    texto = limpiar_texto(valor)
    bloques_originales = bloques_oct8ne_whatsapp(texto)
    if not bloques_originales:
        return "", 0, False

    cantidad_bot = sum(1 for b in bloques_originales if bloque_bot(b))

    # La corrección clave: quitar SOLO el bloque derivado, no toda la sesión.
    bloques = [b for b in bloques_originales if not es_flujo_automatico_excluido(b)]

    # Si al retirar esos flujos no queda nada, entonces sí era una interacción
    # compuesta únicamente por eventos automáticos derivados.
    if not bloques:
        return "", cantidad_bot, True

    # Regla de negocio:
    # si la sesión TERMINA en uno de los BOT finales contables, ese BOT
    # representa el resultado de la interacción y debe conservarse como "bot".
    ultimo_bloque = bloques[-1]
    if clave_general(ultimo_bloque) in BOTS_FINALES_CONTABLES:
        return ultimo_bloque, cantidad_bot, False

    if "||" in texto:
        # Primera etiqueta real posterior a un flujo BOT.
        visto_bot = False
        for bloque in bloques:
            if bloque_bot(bloque):
                visto_bot = True
                continue
            if visto_bot:
                return bloque, cantidad_bot, False

        # Si hay etiquetas reales pero no quedaron posteriores al BOT, tomar la
        # última real disponible dentro de la misma interacción.
        reales = [b for b in bloques if not bloque_bot(b)]
        if reales:
            return reales[-1], cantidad_bot, False

        # Solo quedan otros BOT válidos: conservar UNA interacción como 'bot'.
        return bloques[-1], cantidad_bot, False

    # Sin '||': última etiqueta real; si solo quedan BOT válidos, conservar bot.
    reales = [b for b in bloques if not bloque_bot(b)]
    if reales:
        return reales[-1], cantidad_bot, False

    return bloques[-1], cantidad_bot, False


def resolver_etiqueta_con_dimensiones(etiqueta, fuente="GLOBAL"):
    etiqueta = limpiar_texto(etiqueta)
    k = clave_general(etiqueta)
    if k in TIENDAS:
        return {
            "Ruta_Homologada": "", "Niveles": ["", "", "", ""],
            "Tienda": TIENDAS[k], "Coleccion": "",
            "Estado": "Homologada", "Observacion": "Etiqueta identificada como Tienda"
        }
    if k in COLECCIONES:
        return {
            "Ruta_Homologada": "", "Niveles": ["", "", "", ""],
            "Tienda": "", "Coleccion": COLECCIONES[k],
            "Estado": "Homologada", "Observacion": "Etiqueta identificada como Colección"
        }
    ruta, niveles, estado, obs = resolver_ruta(etiqueta, fuente=fuente)
    return {
        "Ruta_Homologada": ruta, "Niveles": niveles,
        "Tienda": "", "Coleccion": "",
        "Estado": estado, "Observacion": obs
    }


def prioridad_resultado(res):
    n1 = clave_general(res["Niveles"][0])
    if n1 in {clave_general("INC_ENT"), clave_general("INC_PROD"), clave_general("INC_SERV"), clave_general("INC_RES")}:
        return 100
    if n1 in {clave_general("SI"), clave_general("AC")}:
        return 90
    if n1 == clave_general("COM_NEG"):
        return 80
    if res["Estado"] == "Homologada" and (res["Ruta_Homologada"] or res["Tienda"] or res["Coleccion"]):
        return 60
    if res["Estado"] == "Parcial":
        return 40
    return 0


def seleccionar_redes(labels):
    """
    REDES no interpreta '||'. El '|' simple es jerarquía.
    Si la celda trae varias etiquetas separadas por coma, se conserva UNA ruta
    primaria en Detalle_Casos y el resto se guarda en Etiquetas_Adicionales.
    """
    texto = limpiar_texto(labels)
    if not texto:
        return "", "", resolver_etiqueta_con_dimensiones("")
    if "||" in texto:
        return texto, "", {
            "Ruta_Homologada": "", "Niveles": ["", "", "", ""],
            "Tienda": "", "Coleccion": "", "Estado": "No homologada",
            "Observacion": "Formato inválido: Redes no usa ||"
        }
    candidatos = [limpiar_texto(x) for x in texto.split(",") if limpiar_texto(x)]
    if not candidatos:
        candidatos = [texto]
    evaluados = [(x, resolver_etiqueta_con_dimensiones(x, "REDES")) for x in candidatos]
    mejor_idx = max(range(len(evaluados)), key=lambda i: (prioridad_resultado(evaluados[i][1]), -i))
    primaria, res = evaluados[mejor_idx]
    adicionales = [x for i, (x, _) in enumerate(evaluados) if i != mejor_idx]
    return primaria, "; ".join(adicionales), res

# ============================================================
# 6. ESTRUCTURA DE SALIDA: UNA FILA POR REGISTRO
# ============================================================
DETALLE_COLUMNAS = [
    "Mes", "Fecha", "Canal", "Registro_ID", "ID_Caso", "ID_Referencia", "Asesor",
    "Etiqueta_Original", "Etiqueta_Seleccionada", "Etiquetas_Adicionales", "Cantidad_Bot",
    "Ruta_Homologada", "Nivel_1", "Nivel_2", "Nivel_3", "Nivel_4",
    "Tienda", "Coleccion", "Estado_Homologacion", "Observacion_Homologacion"
]


def crear_fila(fecha, canal, registro_id, id_caso, id_ref, asesor, etiqueta_original,
               etiqueta_seleccionada, adicionales, cantidad_bot, res):
    niveles = list(res.get("Niveles", ["", "", "", ""])) + [""] * 4
    return {
        "Mes": MES_TEXTO,
        "Fecha": fecha,
        "Canal": canal,
        "Registro_ID": limpiar_id(registro_id),
        "ID_Caso": limpiar_id(id_caso),
        "ID_Referencia": limpiar_id(id_ref),
        "Asesor": titulo_asesor(asesor),
        "Etiqueta_Original": limpiar_texto(etiqueta_original),
        "Etiqueta_Seleccionada": limpiar_texto(etiqueta_seleccionada),
        "Etiquetas_Adicionales": limpiar_texto(adicionales),
        "Cantidad_Bot": int(cantidad_bot or 0),
        "Ruta_Homologada": limpiar_texto(res.get("Ruta_Homologada")),
        "Nivel_1": limpiar_texto(niveles[0]),
        "Nivel_2": limpiar_texto(niveles[1]),
        "Nivel_3": limpiar_texto(niveles[2]),
        "Nivel_4": limpiar_texto(niveles[3]),
        "Tienda": limpiar_texto(res.get("Tienda")),
        "Coleccion": limpiar_texto(res.get("Coleccion")),
        "Estado_Homologacion": limpiar_texto(res.get("Estado")),
        "Observacion_Homologacion": limpiar_texto(res.get("Observacion")),
    }


CONTROL_COLUMNAS = [
    "Canal",
    "Filas_Fuente",
    "Filas_Mes",
    "Filas_Con_Etiqueta",
    "Interacciones_Excluidas_Solo_Flujo_Automatico",
    "Contactos_Validos",
    "Detalle_Casos",
    "Diferencia",
    "Homologadas",
    "Parciales",
    "No_Homologadas",
    "Sin_Etiqueta_Incluidas",
]

CONTROL = []


def mascara_mes(fechas):
    if not FILTRAR_POR_MES:
        return fechas.notna()
    return fechas.notna() & (fechas.dt.to_period("M") == PERIODO)


def registrar_control(canal, total_fuente, filas_mes, con_etiqueta, detalle,
                     flujos_automaticos_excluidos=0):
    estados = Counter(detalle["Estado_Homologacion"]) if not detalle.empty else Counter()
    contactos_validos = int(con_etiqueta) - int(flujos_automaticos_excluidos)
    CONTROL.append({
        "Canal": canal,
        "Filas_Fuente": int(total_fuente),
        "Filas_Mes": int(filas_mes),
        "Filas_Con_Etiqueta": int(con_etiqueta),
        "Interacciones_Excluidas_Solo_Flujo_Automatico": int(flujos_automaticos_excluidos),
        "Contactos_Validos": int(contactos_validos),
        "Detalle_Casos": int(len(detalle)),
        "Diferencia": int(len(detalle) - contactos_validos),
        "Homologadas": int(estados.get("Homologada", 0)),
        "Parciales": int(estados.get("Parcial", 0)),
        "No_Homologadas": int(estados.get("No homologada", 0)),
        "Sin_Etiqueta_Incluidas": int(estados.get("Sin etiqueta", 0)),
    })

# ============================================================
# 7. OCT8NE
# ============================================================
def procesar_oct8ne(df, fechas):
    c_id = buscar_columna(df, "Id")
    c_asesor = buscar_columna(df, "Agente")
    c_tags = buscar_columna(df, "Tags")
    mask = mascara_mes(fechas)
    filas = []
    con_etiqueta = 0
    flujos_automaticos_excluidos = 0
    filas_mes = int(mask.sum())
    for pos in df.index[mask]:
        raw = limpiar_texto(df.at[pos, c_tags])
        if not raw and not INCLUIR_SIN_ETIQUETA:
            continue
        if raw:
            con_etiqueta += 1
        seleccionada, cant_bot, excluir_auto = seleccionar_oct8ne_whatsapp(raw)
        if excluir_auto:
            flujos_automaticos_excluidos += 1
            continue
        res = resolver_etiqueta_con_dimensiones(seleccionada, "OCT8NE")
        reg = f"OCT8NE_{pos + 1:06d}"
        id_caso = limpiar_id(df.at[pos, c_id]) or reg
        filas.append(crear_fila(
            fechas.at[pos], "OCT8NE", reg, id_caso, "", df.at[pos, c_asesor],
            raw, seleccionada, "", cant_bot, res
        ))
    det = pd.DataFrame(filas, columns=DETALLE_COLUMNAS)
    registrar_control(
        "OCT8NE", len(df), filas_mes, con_etiqueta, det,
        flujos_automaticos_excluidos=flujos_automaticos_excluidos
    )
    return det

# ============================================================
# 8. WHATSAPP
# ============================================================
def procesar_whatsapp(df, fechas):
    c_id = buscar_columna(df, "SessionId")
    c_tags = buscar_columna(df, "SessionTags")
    c_last = buscar_columna(df, "LastAgentName", False)
    c_end = buscar_columna(df, "EndAgentName", False)
    c_first = buscar_columna(df, "FirstAgentName", False)
    mask = mascara_mes(fechas)
    filas = []
    con_etiqueta = 0
    flujos_automaticos_excluidos = 0
    filas_mes = int(mask.sum())
    for pos in df.index[mask]:
        raw = limpiar_texto(df.at[pos, c_tags])
        if not raw and not INCLUIR_SIN_ETIQUETA:
            continue
        if raw:
            con_etiqueta += 1
        asesor = ""
        for c in [c_last, c_end, c_first]:
            if c:
                asesor = limpiar_texto(df.at[pos, c])
                if asesor:
                    break
        seleccionada, cant_bot, excluir_auto = seleccionar_oct8ne_whatsapp(raw)
        if excluir_auto:
            flujos_automaticos_excluidos += 1
            continue

        # WhatsApp: bot_comentario_no es un evento derivado del flujo de
        # comentario/calificación y no cuenta como contacto independiente.
        # bot_sac y bot_estado_ped/bot_estado_pedido SÍ cuentan como "bot".
        if clave_general(seleccionada) in BOTS_WHATSAPP_NO_CONTABLES:
            flujos_automaticos_excluidos += 1
            continue

        res = resolver_etiqueta_con_dimensiones(seleccionada, "WHATSAPP")
        reg = f"WHATSAPP_{pos + 1:06d}"
        id_caso = limpiar_id(df.at[pos, c_id]) or reg
        filas.append(crear_fila(
            fechas.at[pos], "WHATSAPP", reg, id_caso, "", asesor,
            raw, seleccionada, "", cant_bot, res
        ))
    det = pd.DataFrame(filas, columns=DETALLE_COLUMNAS)
    registrar_control(
        "WHATSAPP", len(df), filas_mes, con_etiqueta, det,
        flujos_automaticos_excluidos=flujos_automaticos_excluidos
    )
    return det

# ============================================================
# 9. REDES
# ============================================================
def procesar_redes(df, fechas):
    c_id = buscar_columna(df, ["Post ID", "PostId"])
    c_asesor = buscar_columna(df, ["Team Member", "TeamMember"])
    c_labels = buscar_columna(df, ["Labels", "Etiquetas"])
    mask = mascara_mes(fechas)
    filas = []
    con_etiqueta = 0
    filas_mes = int(mask.sum())
    for pos in df.index[mask]:
        raw = limpiar_texto(df.at[pos, c_labels])
        if not raw and not INCLUIR_SIN_ETIQUETA:
            continue
        if raw:
            con_etiqueta += 1
        primaria, adicionales, res = seleccionar_redes(raw)
        reg = f"REDES_{pos + 1:06d}"
        id_caso = limpiar_id(df.at[pos, c_id]) or reg
        filas.append(crear_fila(
            fechas.at[pos], "REDES", reg, id_caso, "", df.at[pos, c_asesor],
            raw, primaria, adicionales, 0, res
        ))
    det = pd.DataFrame(filas, columns=DETALLE_COLUMNAS)
    registrar_control("REDES", len(df), filas_mes, con_etiqueta, det)
    return det

# ============================================================
# 10. LLAMADAS
# ============================================================
def procesar_llamadas(df, fechas):
    c_asesor = buscar_columna(df, "ASESOR")
    c_etiqueta = buscar_columna(df, "ETIQUETA 1")
    c_ref = buscar_columna(df, ["PEDIDO / CASO / TICKET", "PEDIDO CASO TICKET", "CASO", "TICKET"], False)
    c_tienda = buscar_columna(df, "TIENDA", False)
    c_col = buscar_columna(df, ["COLECCIÓN", "COLECCION"], False)
    mask = mascara_mes(fechas)
    filas = []
    con_etiqueta = 0
    filas_mes = int(mask.sum())
    for pos in df.index[mask]:
        raw = limpiar_texto(df.at[pos, c_etiqueta])
        if not raw and not INCLUIR_SIN_ETIQUETA:
            continue
        if raw:
            con_etiqueta += 1
        if "||" in raw:
            res = {
                "Ruta_Homologada": "", "Niveles": ["", "", "", ""],
                "Tienda": "", "Coleccion": "", "Estado": "No homologada",
                "Observacion": "Formato inválido: Llamadas no usa ||"
            }
        else:
            res = resolver_etiqueta_con_dimensiones(raw, "LLAMADAS")

        # Dimensiones del archivo de llamadas se añaden sin generar filas extra.
        tienda_raw = limpiar_texto(df.at[pos, c_tienda]) if c_tienda else ""
        col_raw = limpiar_texto(df.at[pos, c_col]) if c_col else ""
        if tienda_raw:
            kt = clave_general(tienda_raw.lstrip("|"))
            res["Tienda"] = TIENDAS.get(kt, tienda_raw.lstrip("|"))
            if kt not in TIENDAS:
                res["Observacion"] = (res["Observacion"] + " | " if res["Observacion"] else "") + "Tienda no encontrada en maestro"
        if col_raw:
            kc = clave_general(col_raw)
            res["Coleccion"] = COLECCIONES.get(kc, col_raw)
            if kc not in COLECCIONES:
                res["Observacion"] = (res["Observacion"] + " | " if res["Observacion"] else "") + "Colección no encontrada en maestro"

        reg = f"LLAMADA_{fechas.at[pos].strftime('%Y%m%d')}_{pos + 1:05d}"
        referencia = limpiar_id(df.at[pos, c_ref]) if c_ref else ""
        # ID_Caso es único por registro de llamada. La referencia/ticket se conserva aparte.
        filas.append(crear_fila(
            fechas.at[pos], "LLAMADAS", reg, reg, referencia, df.at[pos, c_asesor],
            raw, raw, "", 0, res
        ))
    det = pd.DataFrame(filas, columns=DETALLE_COLUMNAS)
    registrar_control("LLAMADAS", len(df), filas_mes, con_etiqueta, det)
    return det

# ============================================================
# 11. ZENDESK - USA NIVEL 1..4 DEL EXPORT ACTUAL
# ============================================================
def resolver_zendesk(n1_raw, n2_raw, n3_raw, n4_raw):
    n1, n2, n3, n4 = map(limpiar_texto, [n1_raw, n2_raw, n3_raw, n4_raw])
    k1, k2, k3, k4 = map(clave_general, [n1, n2, n3, n4])

    # Categorías de una sola ruta/raíz.
    directos_n1 = {
        clave_general("PROMOCIONALES"): "Promocionales",
        clave_general("NOTIFICACIONES"): "Notificaciones",
        clave_general("SPAM"): "Spam",
        clave_general("REASIGNACIONES SIN STOCK"): "Reasignación de sin stock",
        clave_general("SIN STOCK"): "Sin_stock",
        clave_general("RESARCIMIENTO"): "Resarcimientos",
        clave_general("CAMBIOS"): "SI|Cambio_Producto",
    }
    if k1 in directos_n1:
        ruta = directos_n1[k1]
        return {
            "Ruta_Homologada": ruta, "Niveles": niveles_desde_ruta(ruta),
            "Tienda": "", "Coleccion": "", "Estado": "Homologada",
            "Observacion": "Zendesk: regla de Nivel 1"
        }

    # Derecho de petición no existe en la taxonomía oficial actual.
    if k1 == clave_general("DERECHO DE PETICION"):
        return {
            "Ruta_Homologada": "", "Niveles": ["", "", "", ""],
            "Tienda": "", "Coleccion": "", "Estado": "No homologada",
            "Observacion": "DERECHO DE PETICION no existe en 01_Taxonomia"
        }

    root = ALIAS_ZENDESK_HUMANO.get(k1, ALIAS_SEGMENTO.get(k1, n1))

    # Asesoría en compra
    if root == "AC":
        sub = ALIAS_ZENDESK_HUMANO.get(k2, ALIAS_SEGMENTO.get(k2, n2))
        ruta = f"AC|{sub}" if sub else "AC"
        return _resultado_desde_prefijo(ruta, "Zendesk AC")

    # Solicitud de información
    if root == "SI":
        sub = ALIAS_ZENDESK_HUMANO.get(k2, ALIAS_SEGMENTO.get(k2, n2))
        if not sub:
            return _resultado_desde_prefijo("SI", "Zendesk SI sin Nivel 2")
        partes = ["SI", sub]
        if sub == "Taller" and n3:
            partes.append(ALIAS_ZENDESK_HUMANO.get(k3, ALIAS_SEGMENTO.get(k3, n3)))
        elif sub == "Retracto" and n3:
            partes.append(ALIAS_ZENDESK_HUMANO.get(k3, ALIAS_SEGMENTO.get(k3, n3)))
        elif sub == "DEV_Producto" and n3:
            partes.append(ALIAS_ZENDESK_HUMANO.get(k3, ALIAS_SEGMENTO.get(k3, n3)))
        elif sub == "CANC" and n3:
            partes.append(ALIAS_ZENDESK_HUMANO.get(k3, ALIAS_SEGMENTO.get(k3, n3)))
        ruta = "|".join([x for x in partes if x])
        return _resultado_desde_prefijo(ruta, "Zendesk SI")

    # Inconformidad Entrega
    if root == "INC_ENT":
        # entrega incompleta se considera Error de despacho / Incompleto.
        if k2 == clave_general("entrega incompleta"):
            ruta = "INC_ENT|Q_Err_Despacho|Incompleto"
            if n3:
                # N3 suele ser nombre de tienda.
                return _resultado_desde_prefijo(ruta + "|Tienda", "Zendesk entrega incompleta", tienda=n3)
            return _resultado_desde_prefijo(ruta, "Zendesk entrega incompleta")

        sub = ALIAS_ZENDESK_HUMANO.get(k2, ALIAS_SEGMENTO.get(k2, n2))
        if sub == "Q_Demora_Ent":
            if "servientrega" in quitar_acentos(n3).casefold():
                return _resultado_desde_prefijo("INC_ENT|Q_Demora_Ent_Servientrega", "Zendesk demora Servientrega")
            if "zubale" in quitar_acentos(n3).casefold():
                return _resultado_desde_prefijo("INC_ENT|Q_Demora_Ent_Zubale", "Zendesk demora Zubale")
            if clave_general(n3) in {clave_general("USA"), clave_general("Venezuela")}:
                pais = "USA" if clave_general(n3) == clave_general("USA") else "Venezuela "
                return _resultado_desde_prefijo(f"INC_ENT|Q_Demora_Ent|{pais}|Tienda", "Zendesk demora por país", tienda=n4)
            return _resultado_desde_prefijo("INC_ENT|Q_Demora_Ent", "Zendesk demora parcial")

        if sub == "Q_Err_Despacho":
            detalle = ALIAS_ZENDESK_HUMANO.get(k3, ALIAS_SEGMENTO.get(k3, n3))
            if detalle:
                ruta = f"INC_ENT|Q_Err_Despacho|{detalle}"
                # En el maestro, Color/Referencia/Talla/Incompleto/Otro_cliente usan Tienda.
                if detalle in {"Color", "Referencia", "Talla", "Incompleto", "Otro_cliente"}:
                    return _resultado_desde_prefijo(ruta + "|Tienda", "Zendesk error despacho", tienda=n4)
                return _resultado_desde_prefijo(ruta, "Zendesk error despacho")
            return _resultado_desde_prefijo("INC_ENT|Q_Err_Despacho", "Zendesk error despacho parcial")

        if k2 == clave_general("Novedad transportadora"):
            if k3 == clave_general("Entrega No identificada"):
                return _resultado_desde_prefijo("INC_ENT|Q_Ent_No_Ident", "Zendesk novedad transportadora")
            return _resultado_desde_prefijo("INC_ENT", "Zendesk novedad no incluida en taxonomía")

        return _resultado_desde_prefijo("INC_ENT", "Zendesk entrega parcial")

    # Inconformidad Servicio
    if root == "INC_SERV":
        sub = ALIAS_ZENDESK_HUMANO.get(k2, ALIAS_SEGMENTO.get(k2, n2))
        if sub == "Q_Servicio_Tienda":
            return _resultado_desde_prefijo("INC_SERV|Q_Servicio_Tienda|Tienda", "Zendesk servicio tienda", tienda=n3)
        if sub == "Q_Servicio_Taller":
            return _resultado_desde_prefijo("INC_SERV|Q_Servicio_Taller", "Zendesk servicio taller")
        if sub == "Q_Servicio_SAC":
            return _resultado_desde_prefijo("INC_SERV|Q_Servicio_SAC", "Zendesk servicio SAC parcial")
        return _resultado_desde_prefijo("INC_SERV", "Zendesk servicio parcial")

    # Inconformidad Producto
    if root == "INC_PROD":
        sub = ALIAS_ZENDESK_HUMANO.get(k2, ALIAS_SEGMENTO.get(k2, n2))
        if sub == "Q_Calidad_Prod":
            return _resultado_desde_prefijo("INC_PROD|Q_Calidad_Prod|Coleccion", "Zendesk calidad producto", coleccion=n3)
        if sub == "Q_Prod_Mal_Estado":
            return _resultado_desde_prefijo("INC_PROD|Q_Prod_Mal_Estado|Tienda", "Zendesk estado producto", tienda=n3)
        return _resultado_desde_prefijo("INC_PROD", "Zendesk producto parcial")

    # Inconformidad Resolución
    if root == "INC_RES":
        if clave_general(n2) == clave_general("solucion novedad") and clave_general(n3) == clave_general("DEMORA BONO"):
            return _resultado_desde_prefijo("INC_RES|Q_Demora_Bono", "Zendesk resolución demora bono parcial")
        return _resultado_desde_prefijo("INC_RES", "Zendesk resolución parcial")

    # Último intento genérico.
    ruta_raw = "|".join([x for x in [n1, n2, n3, n4] if x])
    ruta, niveles, estado, obs = resolver_ruta(ruta_raw, "ZENDESK")
    return {
        "Ruta_Homologada": ruta, "Niveles": niveles,
        "Tienda": "", "Coleccion": "", "Estado": estado,
        "Observacion": obs or "Zendesk genérico"
    }


def _resultado_desde_prefijo(prefijo, obs, tienda="", coleccion=""):
    k = clave_general(prefijo)
    if k in RUTA_POR_CLAVE:
        ruta = RUTA_POR_CLAVE[k]
        estado = "Homologada"
    else:
        ruta = prefijo
        estado = "Parcial"
    return {
        "Ruta_Homologada": ruta,
        "Niveles": niveles_desde_ruta(ruta),
        "Tienda": limpiar_texto(tienda),
        "Coleccion": limpiar_texto(coleccion),
        "Estado": estado,
        "Observacion": obs,
    }


def procesar_zendesk(df, fechas):
    c_id = buscar_columna(df, "ID del ticket")
    c_asesor = buscar_columna(df, "Nombre del agente asignado")
    c_n1 = buscar_columna(df, ["NIVEL 1", "Nivel 1"])
    c_n2 = buscar_columna(df, ["NIVEL 2", "Nivel 2"], False)
    c_n3 = buscar_columna(df, ["NIVEL 3", "Nivel 3"], False)
    c_n4 = buscar_columna(df, ["NIVEL 4", "Nivel 4"], False)
    mask = mascara_mes(fechas)
    filas = []
    con_etiqueta = 0
    filas_mes = int(mask.sum())
    for pos in df.index[mask]:
        n1 = limpiar_texto(df.at[pos, c_n1])
        if not n1 and not INCLUIR_SIN_ETIQUETA:
            continue
        if n1:
            con_etiqueta += 1
        n2 = limpiar_texto(df.at[pos, c_n2]) if c_n2 else ""
        n3 = limpiar_texto(df.at[pos, c_n3]) if c_n3 else ""
        n4 = limpiar_texto(df.at[pos, c_n4]) if c_n4 else ""
        raw = "|".join([x for x in [n1, n2, n3, n4] if x])
        res = resolver_zendesk(n1, n2, n3, n4)
        reg = f"ZENDESK_{pos + 1:06d}"
        id_caso = limpiar_id(df.at[pos, c_id]) or reg
        filas.append(crear_fila(
            fechas.at[pos], "ZENDESK", reg, id_caso, "", df.at[pos, c_asesor],
            raw, raw, "", 0, res
        ))
    det = pd.DataFrame(filas, columns=DETALLE_COLUMNAS)
    registrar_control("ZENDESK", len(df), filas_mes, con_etiqueta, det)
    return det

# ============================================================
# 12. PROCESAR Y UNIR
# ============================================================
print("\nProcesando fuentes...")
det_oct = procesar_oct8ne(oct8ne, fecha_o)
print("OCT8NE   ", len(det_oct))
det_wa = procesar_whatsapp(whatsapp, fecha_w)
print("WHATSAPP ", len(det_wa))
det_red = procesar_redes(redes, fecha_r)
print("REDES    ", len(det_red))
det_ll = procesar_llamadas(llamadas, fecha_l)
print("LLAMADAS ", len(det_ll))
det_z = procesar_zendesk(zendesk, fecha_z)
print("ZENDESK  ", len(det_z))

detalle = pd.concat([det_z, det_oct, det_wa, det_red, det_ll], ignore_index=True, sort=False)
detalle = detalle[DETALLE_COLUMNAS].copy()
detalle["Fecha"] = pd.to_datetime(detalle["Fecha"], errors="coerce")
detalle = detalle.sort_values(["Fecha", "Canal", "Registro_ID"], kind="stable").reset_index(drop=True)

# Validación estructural: Registro_ID debe ser único.
if detalle["Registro_ID"].duplicated().any():
    repetidos = detalle.loc[detalle["Registro_ID"].duplicated(False), "Registro_ID"].head(10).tolist()
    raise ValueError(f"Registro_ID duplicado. Ejemplos: {repetidos}")

# ============================================================
# 13. DETALLE LARGO (COMPATIBILIDAD) Y RESUMEN
# ============================================================
filas_largo = []
for row in detalle.itertuples(index=False):
    categorias = [
        ("Nivel 1", row.Nivel_1),
        ("Nivel 2", row.Nivel_2),
        ("Nivel 3", row.Nivel_3),
        ("Nivel 4", row.Nivel_4),
        ("Tienda", row.Tienda),
        ("Colección", row.Coleccion),
    ]
    vistos = set()
    for categoria, nombre in categorias:
        nombre = limpiar_texto(nombre)
        if not nombre:
            continue
        firma = (categoria, nombre)
        if firma in vistos:
            continue
        vistos.add(firma)
        filas_largo.append({
            "Mes": row.Mes,
            "Fecha": row.Fecha,
            "Canal": row.Canal,
            "Registro_ID": row.Registro_ID,
            "ID_Caso": row.ID_Caso,
            "Asesor": row.Asesor,
            "Categoria_Etiqueta": categoria,
            "Nombre_Etiqueta": nombre,
        })

detalle_largo = pd.DataFrame(filas_largo)

if detalle_largo.empty:
    resumen = pd.DataFrame(columns=[
        "Mes", "Canal", "Asesor", "Categoria_Etiqueta", "Nombre_Etiqueta", "Total_Casos", "Lista_IDs_Casos"
    ])
else:
    def unir_ids(serie):
        ids = []
        vistos = set()
        for x in serie:
            x = limpiar_id(x)
            if x and x not in vistos:
                vistos.add(x)
                ids.append(x)
        texto = ", ".join(ids)
        return texto[:32700]

    resumen = (
        detalle_largo.groupby(
            ["Mes", "Canal", "Asesor", "Categoria_Etiqueta", "Nombre_Etiqueta"],
            dropna=False, sort=False
        )
        .agg(
            Total_Casos=("Registro_ID", "nunique"),
            Lista_IDs_Casos=("ID_Caso", unir_ids),
        )
        .reset_index()
    )

# Crear la tabla de control con esquema fijo.
# Así la columna "Diferencia" existe incluso si CONTROL está temporalmente vacío.
control = pd.DataFrame(CONTROL, columns=CONTROL_COLUMNAS)

# ============================================================
# 14. VALIDACIONES DE CONTEO
# ============================================================
print("\nCONTROL DE CONTEOS")

if control.empty:
    raise RuntimeError(
        "No se generó la tabla de control. En Google Colab reinicia la sesión "
        "y ejecuta el script completo de principio a fin (Runtime > Restart session > Run all)."
    )

print(control.to_string(index=False))

# Validación defensiva del esquema.
columnas_faltantes_control = [
    c for c in CONTROL_COLUMNAS if c not in control.columns
]
if columnas_faltantes_control:
    raise RuntimeError(
        "Faltan columnas en Control_Conteos: "
        + ", ".join(columnas_faltantes_control)
    )

if not control["Diferencia"].eq(0).all():
    malos = control.loc[
        control["Diferencia"].ne(0),
        ["Canal", "Diferencia"]
    ].to_dict("records")
    raise AssertionError(
        f"Detalle_Casos no coincide con Contactos_Validos: {malos}"
    )

# Las pruebas internas se retiraron de la versión de producción para evitar
# problemas de sangría al copiar/pegar el script en Google Colab.

# ============================================================
# 15. EXPORTAR
# ============================================================
print(f"\nExportando: {SALIDA}")
try:
    import xlsxwriter  # noqa
    engine = "xlsxwriter"
except Exception:
    engine = "openpyxl"

with pd.ExcelWriter(
    SALIDA,
    engine=engine,
    datetime_format="dd/mm/yyyy hh:mm:ss",
    date_format="dd/mm/yyyy",
) as writer:
    detalle.to_excel(writer, sheet_name="Detalle_Casos", index=False)
    resumen.to_excel(writer, sheet_name="Consolidado_Resumen", index=False)
    control.to_excel(writer, sheet_name="Control_Conteos", index=False)
    detalle_largo.to_excel(writer, sheet_name="Detalle_Etiquetas_Largo", index=False)

    if engine == "xlsxwriter":
        wb = writer.book
        header = wb.add_format({
            "bold": True, "font_color": "white", "bg_color": "#3D405B",
            "align": "center", "valign": "vcenter", "border": 1
        })
        fmt_fecha = wb.add_format({"num_format": "dd/mm/yyyy hh:mm:ss"})
        fmt_wrap = wb.add_format({"text_wrap": True, "valign": "top"})
        for nombre, df_out in [
            ("Detalle_Casos", detalle),
            ("Consolidado_Resumen", resumen),
            ("Control_Conteos", control),
            ("Detalle_Etiquetas_Largo", detalle_largo),
        ]:
            ws = writer.sheets[nombre]
            for c, val in enumerate(df_out.columns):
                ws.write(0, c, val, header)
            ws.freeze_panes(1, 0)
            if len(df_out.columns):
                ws.autofilter(0, 0, len(df_out), len(df_out.columns) - 1)
            ws.set_row(0, 25)
        ws = writer.sheets["Detalle_Casos"]
        ws.set_column("A:A", 16)
        ws.set_column("B:B", 20, fmt_fecha)
        ws.set_column("C:C", 13)
        ws.set_column("D:F", 25)
        ws.set_column("G:G", 24)
        ws.set_column("H:J", 48, fmt_wrap)
        ws.set_column("K:K", 12)
        ws.set_column("L:P", 32, fmt_wrap)
        ws.set_column("Q:R", 28, fmt_wrap)
        ws.set_column("S:S", 20)
        ws.set_column("T:T", 55, fmt_wrap)

print("\nPROCESO FINALIZADO")
print(f"Detalle_Casos: {len(detalle):,} filas")
print(f"Detalle_Etiquetas_Largo: {len(detalle_largo):,} filas (puede ser mayor; es intencional)")
print(f"Consolidado_Resumen: {len(resumen):,} filas")
print("\nEstados de homologación:")
print(detalle.groupby(["Canal", "Estado_Homologacion"]).size().to_string())

# ============================================================
# VALIDACIÓN BOT FINAL
# ============================================================
if not detalle.empty:
    print("\nValidación de BOT finales conservados:")
    for _canal in ["WHATSAPP", "OCT8NE"]:
        _d = detalle[detalle["Canal"].eq(_canal)]
        _sel = _d["Etiqueta_Seleccionada"].astype(str).map(clave_general)
        print(f"\n{_canal}")
        for _bot in [
            "bot_menu_principal", "bot_trf_agente", "bot_agente_trf",
            "bot_sac", "bot_estado_ped", "bot_estado_pedido"
        ]:
            _n = int((_sel == clave_general(_bot)).sum())
            if _n:
                print(f"  {_bot:22s}: {_n:,}")

files.download(SALIDA)
