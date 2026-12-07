from pathlib import Path



# Project directory structure
RAIZ = Path(__file__).parent.parent
CARPETA_DATOS_CRUDOS = RAIZ / "data" / "raw"
CARPETA_DATOS_PROCESADOS = RAIZ / "data" / "processed"
CARPETA_RESULTADOS = RAIZ / "results"
CARPETA_FIGURAS = RAIZ / "figures"
CARPETA_TABLAS = RAIZ / "tables"

# Random seed for reproducibility
SEMILLA = 42

#Dataset
DATASET = CARPETA_DATOS_CRUDOS / "weatherAUS.csv"

# Objetive
VARIABLE_OBJETIVO = "RainTomorrow"

# variable: (descripción, unidad, tipo estadístico, grupo temático)
DICCIONARIO_VARIABLES = {
    "Date":          ("Fecha de la observación", "AAAA-MM-DD", "Temporal", "Identificación"),
    "Location":      ("Estación meteorológica", "-", "Cualitativa nominal", "Identificación"),
    "MinTemp":       ("Temperatura mínima del día", "°C", "Cuantitativa continua", "Temperatura"),
    "MaxTemp":       ("Temperatura máxima del día", "°C", "Cuantitativa continua", "Temperatura"),
    "Rainfall":      ("Lluvia registrada en el día", "mm", "Cuantitativa continua", "Precipitación"),
    "Evaporation":   ("Evaporación (tanque clase A) en 24 h", "mm", "Cuantitativa continua", "Precipitación"),
    "Sunshine":      ("Horas de sol brillante", "horas", "Cuantitativa continua", "Radiación/nubosidad"),
    "WindGustDir":   ("Dirección de la ráfaga más fuerte", "16 puntos cardinales", "Cualitativa nominal", "Viento"),
    "WindGustSpeed": ("Velocidad de la ráfaga más fuerte", "km/h", "Cuantitativa continua", "Viento"),
    "WindDir9am":    ("Dirección del viento a las 9 am", "16 puntos cardinales", "Cualitativa nominal", "Viento"),
    "WindDir3pm":    ("Dirección del viento a las 3 pm", "16 puntos cardinales", "Cualitativa nominal", "Viento"),
    "WindSpeed9am":  ("Velocidad del viento a las 9 am", "km/h", "Cuantitativa continua", "Viento"),
    "WindSpeed3pm":  ("Velocidad del viento a las 3 pm", "km/h", "Cuantitativa continua", "Viento"),
    "Humidity9am":   ("Humedad relativa a las 9 am", "%", "Cuantitativa continua", "Humedad"),
    "Humidity3pm":   ("Humedad relativa a las 3 pm", "%", "Cuantitativa continua", "Humedad"),
    "Pressure9am":   ("Presión atmosférica a nivel del mar, 9 am", "hPa", "Cuantitativa continua", "Presión"),
    "Pressure3pm":   ("Presión atmosférica a nivel del mar, 3 pm", "hPa", "Cuantitativa continua", "Presión"),
    "Cloud9am":      ("Fracción de cielo cubierto, 9 am", "octas (0 = despejado … 8 = cubierto)", "Cualitativa ordinal", "Radiación/nubosidad"),
    "Cloud3pm":      ("Fracción de cielo cubierto, 3 pm", "octas (0 = despejado … 8 = cubierto)", "Cualitativa ordinal", "Radiación/nubosidad"),
    "Temp9am":       ("Temperatura a las 9 am", "°C", "Cuantitativa continua", "Temperatura"),
    "Temp3pm":       ("Temperatura a las 3 pm", "°C", "Cuantitativa continua", "Temperatura"),
    "RainToday":     ("Llovió hoy (Rainfall > 1 mm)", "Yes/No", "Cualitativa nominal dicotómica", "Precipitación"),
    "RainTomorrow":  ("Lloverá mañana (Rainfall > 1 mm al día siguiente)", "Yes/No", "Cualitativa nominal dicotómica", "Objetivo"),
}