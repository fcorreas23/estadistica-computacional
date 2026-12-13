from pathlib import Path
import pandas as pd

from config import CARPETA_DATOS_CRUDOS, DATASET, VARIABLE_OBJETIVO, DICCIONARIO_VARIABLES



def buscar_dataset(archivo=None):
    if archivo is None:
        archivo = DATASET
    archivo = Path(archivo)
    if not archivo.is_absolute():
        archivo = CARPETA_DATOS_CRUDOS / archivo
    if not archivo.is_file():
        raise FileNotFoundError(f"No se encontró el archivo: {archivo}")
    return archivo

def cargar_dataset(path = None):
    path = buscar_dataset(path) if path is not None else DATASET
    return pd.read_csv(path, encoding='utf-8', low_memory=False)

def resumen_dataset(df):
    return pd.Series({
        "Observaciones": df.shape[0],
        "Variables": df.shape[1],
        "Periodo de muestreo": f"{df['Date'].min()} - {df['Date'].max()}" if 'Date' in df.columns else "Desconocido",
        "Ubicaciones únicas": df['Location'].nunique() if 'Location' in df.columns else "Desconocido",
        "Celdas con valores faltantes": f"{df.isnull().sum().sum():,}".replace(",", "."),
        "Variables con al menos un nulo": int(df.isna().any().sum()),
        "Filas duplicadas": int(df.duplicated().sum()),
    }, name="Resumen del dataset")

def valores_nulos_por_columna(df):
    resumen = df.isnull().sum().to_frame(name="nulos")
    resumen["porcentaje"] = (resumen["nulos"] / len(df) * 100).round(2)
    resumen["tipo"] = df.dtypes
    return resumen.sort_values("nulos", ascending=False)

def clasificar_variables(df, diccionario=DICCIONARIO_VARIABLES, objectivo=VARIABLE_OBJETIVO):
    filas = []
    for col in df.columns:
        desc, unidad, tipo, grupo = diccionario[col] if col in diccionario else ("Sin descripción", "-", "Sin clasificación", "-")
        if col == objectivo:
            rol = "Respuesta"
        elif grupo == "Identificación":
            rol = "Identificador / contexto"
        else:
            rol = "Explicativa"
        filas.append({
            "Variable": col,
            "Descripción": desc,
            "Unidad": unidad,
            "Tipo pandas": str(df[col].dtype),
            "Tipo estadístico": tipo,
            "Grupo temático": grupo,
            "Rol": rol,
            "Porcentaje de valores faltantes": f"{df[col].isnull().mean() * 100:.2f}%",
            "Porcentaje de valores únicos": f"{df[col].nunique() / df.shape[0] * 100:.2f}%"
        })

    return pd.DataFrame(filas)

