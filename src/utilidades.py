from pathlib import Path
import pandas as pd

# Ruta raíz del proyecto
PROJECT_ROOT = Path(__file__).resolve().parent.parent



# Función para cargar archivos CSV de manera segura
def cargar_csv(ruta, **opciones):
    ruta = Path(ruta)

    if not ruta.is_absolute():
        ruta = PROJECT_ROOT / ruta

    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró el archivo: {ruta}")

    try:
        df = pd.read_csv(ruta, encoding='utf-8', **opciones)
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"El archivo CSV está vacío: {ruta.name}") from error
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"Error al parsear el archivo CSV: {ruta.name}") from error

    return df