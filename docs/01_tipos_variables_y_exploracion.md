# Estadística computacional para ciencia de datos

## Módulo 1 — Tipos de variables y exploración de datos con Pandas

**Nivel:** introductorio universitario / magíster  
**Dataset:** [Rain in Australia — Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)  
**Archivo:** `weatherAUS.csv`

> Objetivo: comprender la naturaleza estadística de las variables, inspeccionar la estructura y calidad de un dataset real e interpretar los primeros resultados exploratorios. Los resultados numéricos se obtendrán ejecutando el código sobre tu copia del CSV; esta guía no presupone que el archivo haya sido ejecutado o verificado localmente.

## Índice

1. [Fundamentos estadísticos](#1-fundamentos-estadísticos)
2. [Tipos de variables](#2-tipos-de-variables)
3. [Escalas de medición](#3-escalas-de-medición)
4. [Preparación del proyecto](#4-preparación-del-proyecto)
5. [Diccionario de datos](#5-diccionario-de-datos)
6. [Exploración inicial con Pandas](#6-exploración-inicial-con-pandas)
7. [Calidad de los datos](#7-calidad-de-los-datos)
8. [Estadística descriptiva inicial](#8-estadística-descriptiva-inicial)
9. [Análisis bivariado](#9-análisis-bivariado)
10. [Ejercicios](#10-ejercicios)
11. [Soluciones](#11-soluciones)
12. [Referencias](#12-referencias)

## 1. Fundamentos estadísticos

La estadística estudia cómo recolectar, organizar, analizar e interpretar datos bajo incertidumbre. La estadística computacional utiliza algoritmos y recursos computacionales para desarrollar estos procedimientos.

| Concepto | Definición | Aplicación meteorológica |
|---|---|---|
| Población | Conjunto de unidades sobre las que queremos obtener conclusiones | Todos los registros diarios de las localidades y período de interés |
| Muestra | Subconjunto observado de esa población | Registros disponibles en el CSV |
| Unidad de observación | Entidad para la que se registran valores | Una localidad en una fecha determinada |
| Variable | Característica observada | Temperatura máxima |
| Dato | Valor particular de una variable | 25,4 °C |
| Parámetro | Característica numérica de la población | Media poblacional de temperatura, $\mu$ |
| Estadístico | Cantidad calculada a partir de la muestra | Media muestral, $\bar{x}$ |

Una fila no representa una localidad completa, sino un registro diario asociado a ella. Los registros consecutivos pueden estar relacionados entre sí; no asumiremos independencia sin evaluarla.

## 2. Tipos de variables

```mermaid
flowchart TD
    A[Variables estadísticas] --> B[Cualitativas]
    A --> C[Cuantitativas]
    B --> D[Nominales]
    B --> E[Ordinales]
    C --> F[Discretas]
    C --> G[Continuas]
```

### 2.1 Cualitativas nominales

Representan categorías sin un orden lineal natural. Ejemplos: `Location`, `RainToday` y `RainTomorrow`. Las dos últimas son binarias, pues tienen dos categorías válidas: Yes y No.

Si codificamos No = 0 y Yes = 1, la variable sigue siendo nominal. Sin embargo, la media de ese indicador binario es interpretable como la proporción de días con lluvia entre los valores conocidos.

### 2.2 Cualitativas ordinales

Sus categorías tienen orden, pero no necesariamente distancias equivalentes. Ejemplo hipotético: riesgo meteorológico bajo, medio y alto. No es legítimo asumir que un riesgo alto es tres veces uno bajo solo porque se codifica como 3 y 1.

### 2.3 Cuantitativas discretas

Toman valores de un conjunto contable. Ejemplos: número de días lluviosos durante un mes, número de estaciones meteorológicas. La cobertura nubosa en octas (`Cloud9am`) puede tratarse como una medida discreta de cobertura o como una escala ordinal, según el análisis.

### 2.4 Cuantitativas continuas

Representan magnitudes que pueden tomar valores dentro de un intervalo. Ejemplos: temperatura, humedad, presión y velocidad del viento. Que una medición se registre como entero no implica que la magnitud física sea discreta.

### 2.5 Variables temporales y circulares

`Date` es temporal. Permite estudiar tendencias, estacionalidad y diferencias entre períodos.

`WindDir9am` y las demás direcciones del viento son categóricas circulares. Si representamos direcciones mediante ángulos, 350° y 10° tienen promedio aritmético de 180°, pero su dirección media circular es 0°. El análisis debe respetar esta geometría.

## 3. Escalas de medición

| Escala | Orden | Diferencias comparables | Cero absoluto | Ejemplo |
|---|---|---|---|---|
| Nominal | No | No | No | Localidad |
| Ordinal | Sí | No necesariamente | No | Riesgo bajo, medio, alto |
| Intervalo | Sí | Sí | No | Temperatura en Celsius |
| Razón | Sí | Sí | Sí | Precipitación en mm |

20 °C no representa el doble de temperatura de 10 °C. En cambio, 20 mm de precipitación representan el doble de 10 mm.

**Tipo estadístico y tipo computacional no son equivalentes.** Un entero puede ser un identificador nominal, una cantidad discreta o una medición continua redondeada.

## 4. Preparación del proyecto

Descarga el CSV desde Kaggle y guárdalo en `data/raw/`. Desde Ubuntu:

```bash
mkdir -p estadistica-computacional/{data/raw,data/processed,notebooks,docs,results/figures,src}
cd estadistica-computacional
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy matplotlib seaborn jupyterlab scipy
python -m pip freeze > requirements.txt
jupyter lab
```

Estructura sugerida:

```text
estadistica-computacional/
├── data/
│   ├── raw/weatherAUS.csv
│   └── processed/
├── docs/01_tipos_variables_y_exploracion.md
├── notebooks/01_exploracion.ipynb
├── results/figures/
├── src/
├── requirements.txt
└── README.md
```

Ejecuta los bloques Python en un notebook ubicado en `notebooks/`, en el orden de esta guía. Conserva intacto el archivo original. Registra las versiones de bibliotecas y las decisiones de limpieza.

## 5. Diccionario de datos

| Variable | Significado | Unidad | Tipo estadístico |
|---|---|---|---|
| Date | Fecha | Fecha | Temporal |
| Location | Localidad | — | Nominal |
| MinTemp | Temperatura mínima | °C | Continua |
| MaxTemp | Temperatura máxima | °C | Continua |
| Rainfall | Precipitación registrada | mm | Continua |
| Evaporation | Evaporación | mm | Continua |
| Sunshine | Duración de insolación | h | Continua |
| WindGustDir | Dirección de ráfaga máxima | Cardinal | Circular |
| WindGustSpeed | Velocidad de ráfaga máxima | km/h | Continua |
| WindDir9am | Dirección del viento a las 9 h | Cardinal | Circular |
| WindDir3pm | Dirección del viento a las 15 h | Cardinal | Circular |
| WindSpeed9am | Velocidad del viento a las 9 h | km/h | Continua |
| WindSpeed3pm | Velocidad del viento a las 15 h | km/h | Continua |
| Humidity9am | Humedad relativa a las 9 h | % | Continua |
| Humidity3pm | Humedad relativa a las 15 h | % | Continua |
| Pressure9am | Presión atmosférica a las 9 h | hPa | Continua |
| Pressure3pm | Presión atmosférica a las 15 h | hPa | Continua |
| Cloud9am | Cobertura nubosa a las 9 h | Octas | Discreta / ordinal |
| Cloud3pm | Cobertura nubosa a las 15 h | Octas | Discreta / ordinal |
| Temp9am | Temperatura a las 9 h | °C | Continua |
| Temp3pm | Temperatura a las 15 h | °C | Continua |
| RainToday | Indicador de lluvia | Yes/No | Nominal binaria |
| RainTomorrow | Indicador de lluvia al día siguiente | Yes/No | Nominal binaria |

La pregunta que orientará el curso será: **¿qué variables meteorológicas se asocian con la probabilidad de lluvia al día siguiente?** `RainTomorrow` será la variable respuesta y las otras mediciones serán potenciales variables explicativas. Una asociación no demuestra causalidad.

## 6. Exploración inicial con Pandas

### 6.1 Carga e inspección

```python
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)
DATA_PATH = Path('../data/raw/weatherAUS.csv')
df_raw = pd.read_csv(DATA_PATH)
df = df_raw.copy()
```

```python
df.head()                   # Primeras cinco filas
df.tail()                   # Últimas cinco filas
df.sample(5, random_state=42) # Muestra reproducible
df.shape                    # (filas, columnas)
df.columns.tolist()         # Nombres de variables
df.dtypes                    # Tipos computacionales
df.info()                    # Tipos, valores válidos y memoria
```

En Jupyter, ejecuta las expresiones por separado o utiliza `display()` para visualizar varias salidas en una misma celda. La versión habitual del archivo tiene 145.460 filas y 23 columnas; confirma tus dimensiones con `shape`.

### 6.2 Selección de columnas y conversión

```python
numericas = df.select_dtypes(include='number')
print(numericas.columns.tolist())

# Revisar categorías antes de convertir
categoricas = ['Location', 'WindGustDir', 'WindDir9am', 'WindDir3pm',
               'RainToday', 'RainTomorrow']
for col in categoricas:
    print(col, df[col].unique())

df['Date'] = pd.to_datetime(df['Date'], format='%Y-%m-%d', errors='coerce')
df[categoricas] = df[categoricas].astype('category')
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
print(df['Date'].min(), df['Date'].max())
```

`errors='coerce'` convierte fechas inválidas en `NaT`. Compara el número de faltantes antes y después de convertir para detectar errores nuevos.

```python
df['RainTomorrow_binary'] = (
    df['RainTomorrow'].map({'No': 0, 'Yes': 1}).astype('Int64')
)
```

`Int64` admite valores faltantes, a diferencia del entero NumPy `int64` convencional.

## 7. Calidad de los datos

### 7.1 Valores faltantes

La proporción de faltantes de una variable es $m/n$, donde $m$ es el número de valores ausentes y $n$ el total de filas.

```python
faltantes = pd.DataFrame({
    'cantidad': df.isna().sum(),
    'porcentaje': df.isna().mean() * 100
}).sort_values('porcentaje', ascending=False)
display(faltantes)

faltantes.query('cantidad > 0')['porcentaje'].sort_values().plot.barh()
plt.xlabel('Valores faltantes (%)')
plt.tight_layout()
plt.show()
```

¿Los faltantes se concentran en determinadas estaciones?

```python
df.groupby('Location', observed=True)['Sunshine'].apply(
    lambda s: s.isna().mean() * 100
).sort_values(ascending=False)
```

No confundas ausencia de medición con cero precipitación. No elimines ni imputes automáticamente: podrías sesgar la muestra. Más adelante estudiaremos MCAR, MAR y MNAR.

### 7.2 Duplicados

```python
print(df_raw.duplicated().sum())
print(df.duplicated(subset=['Date', 'Location']).sum())
display(df[df.duplicated(subset=['Date', 'Location'], keep=False)])
```

Una clave repetida requiere investigación antes de eliminar registros.

### 7.3 Coherencia física

```python
reglas = {
    'temperatura_min_mayor_max': df['MinTemp'] > df['MaxTemp'],
    'precipitacion_negativa': df['Rainfall'] < 0,
    'humedad_fuera_rango': df['Humidity3pm'].notna() & ~df['Humidity3pm'].between(0, 100),
    'nubosidad_fuera_rango': df['Cloud9am'].notna() & ~df['Cloud9am'].between(0, 8)
}
for nombre, mascara in reglas.items():
    print(nombre, mascara.sum())
```

La última regla señala posibles códigos especiales o inconsistencias, no necesariamente errores. Consulta la documentación antes de corregirlos.

## 8. Estadística descriptiva inicial

### 8.1 Variables cualitativas: frecuencias

La frecuencia absoluta $n_j$ cuenta los registros de una categoría. La frecuencia relativa es $f_j=n_j/N$, con $N$ igual al número de registros válidos.

Ejemplo manual: para cinco observaciones `[Yes, No, No, Yes, No]`, Yes tiene frecuencia absoluta 2 y relativa 2/5 = 0,4 (40%).

```python
s = df['RainTomorrow']
frecuencias = pd.DataFrame({
    'absoluta': s.value_counts(),
    'relativa': s.value_counts(normalize=True),
    'porcentaje': s.value_counts(normalize=True) * 100
})
display(frecuencias)
print('Faltantes:', s.isna().sum())

sns.countplot(data=df, x='RainTomorrow', order=['No', 'Yes'])
plt.ylabel('Frecuencia absoluta')
plt.show()
```

Las frecuencias relativas excluyen faltantes por defecto. Si una clase es mucho más frecuente que otra, hablamos de desbalance de clases.

### 8.2 Variables cuantitativas

La media muestral es:

$$\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i$$

Para temperaturas 20, 22 y 27 °C, la media es 23 °C y la mediana es 22 °C.

```python
x = df['MaxTemp'].dropna()
media_manual = sum(x) / len(x)
print(media_manual, x.mean())
display(df[['MinTemp', 'MaxTemp', 'Rainfall']].describe())
```

| Resultado de describe() | Significado |
|---|---|
| count | Número de observaciones válidas |
| mean | Media |
| std | Desviación estándar muestral |
| min / max | Extremos observados |
| 25% / 50% / 75% | Primer cuartil, mediana y tercer cuartil |

### 8.3 Visualización univariada

```python
for variable in ['MaxTemp', 'Rainfall', 'Humidity3pm', 'Pressure3pm']:
    plt.figure(figsize=(8, 4))
    sns.histplot(data=df, x=variable, bins=40)
    plt.title(f'Distribución de {variable}')
    plt.tight_layout()
    plt.show()
```

Compara simetría, concentración, dispersión y valores extremos. Una distribución simétrica no necesariamente es normal. Para precipitación conviene distinguir días sin lluvia de la distribución de precipitaciones positivas.

```python
sns.histplot(data=df.loc[df['Rainfall'] > 0], x='Rainfall', bins=40)
plt.title('Precipitaciones positivas')
plt.show()
```

## 9. Análisis bivariado

### 9.1 Categórica frente a categórica

```python
display(pd.crosstab(df['RainToday'], df['RainTomorrow']))
display(pd.crosstab(df['RainToday'], df['RainTomorrow'], normalize='index') * 100)
```

La segunda tabla estima probabilidades condicionales entre registros con ambas variables conocidas:

$$P(A\mid B)=\frac{P(A\cap B)}{P(B)}$$

Compara la frecuencia de lluvia mañana entre días con y sin lluvia hoy.

### 9.2 Numérica frente a categórica

```python
display(df.groupby('RainTomorrow', observed=True)['Humidity3pm'].agg(
    ['count', 'mean', 'median', 'std']
))
sns.boxplot(data=df, x='RainTomorrow', y='Humidity3pm', order=['No', 'Yes'])
plt.ylabel('Humedad relativa (%)')
plt.show()
```

¿Difieren las medianas y la dispersión? Una diferencia descriptiva no demuestra significancia estadística.

### 9.3 Numérica frente a numérica

```python
muestra = df.sample(n=min(3000, len(df)), random_state=42)
sns.scatterplot(data=muestra, x='MaxTemp', y='Humidity3pm',
                hue='RainTomorrow', alpha=0.3)
plt.show()
```

Observa la dirección y forma de la asociación. La muestra es para visualización; no garantiza independencia ni representatividad para inferencia.

## 10. Ejercicios

Intenta resolverlos antes de consultar las soluciones.

1. ¿Cuántas localidades distintas existen? ¿Cuál tiene más registros?
2. Clasifica `MaxTemp`, `RainTomorrow`, `Cloud9am` y `WindDir9am` estadísticamente y justifica cada respuesta.
3. Identifica la mayor temperatura máxima y su localidad y fecha.
4. Calcula la proporción de registros válidos con precipitación superior a 50 mm.
5. Identifica las cinco localidades con mayor precipitación diaria promedio. Incluye el número de mediciones válidas.
6. Calcula el porcentaje de días con precipitación igual a cero entre los registros válidos.
7. Compara la humedad promedio entre días que preceden a días lluviosos y no lluviosos.
8. Identifica el mes con mayor precipitación diaria promedio. ¿Qué limitaciones tiene agrupar todos los años y localidades?
9. Identifica las tres variables originales con mayor porcentaje de datos faltantes.
10. Construye un histograma de temperatura máxima y redacta una interpretación de cinco líneas.
11. Calcula la probabilidad empírica de lluvia mañana condicionada a que llueva hoy.
12. Explica por qué un modelo futuro no debería dividir aleatoriamente los registros sin considerar su estructura temporal y espacial.

## 11. Soluciones

<details>
<summary>Mostrar soluciones de los ejercicios</summary>

```python
# 1
print(df['Location'].nunique())
print(df['Location'].value_counts().head(1))

# 3 (muestra todos los empates)
print(df.loc[df['MaxTemp'].eq(df['MaxTemp'].max()),
             ['Date', 'Location', 'MaxTemp']])

# 4
print(df['Rainfall'].dropna().gt(50).mean() * 100)

# 5
print(df.groupby('Location', observed=True)['Rainfall']
      .agg(['count', 'mean']).nlargest(5, 'mean'))

# 6
print(df['Rainfall'].dropna().eq(0).mean() * 100)

# 7
print(df.groupby('RainTomorrow', observed=True)['Humidity3pm'].mean())

# 8
print(df.groupby('Month')['Rainfall'].mean().sort_values(ascending=False))

# 9
print(df_raw.isna().mean().mul(100).nlargest(3))

# 10
sns.histplot(data=df, x='MaxTemp', bins=40)
plt.show()

# 11
pares = df[['RainToday', 'RainTomorrow']].dropna()
condicion = pares.loc[pares['RainToday'] == 'Yes', 'RainTomorrow']
print(condicion.eq('Yes').mean())
```

**2.** MaxTemp es continua; RainTomorrow es nominal binaria; Cloud9am es discreta u ordinal según el tratamiento; WindDir9am es circular.

**8.** La composición de localidades y años, los faltantes y las diferencias climáticas regionales pueden influir en el promedio agregado.

**10.** Describe los resultados efectivamente observados: centro, forma, dispersión, extremos y limitaciones. No afirmes normalidad solo por la apariencia del histograma.

**12.** Los días consecutivos y las localidades cercanas pueden presentar dependencia. Para predecir días futuros, conviene evaluar particiones temporales; para generalizar a nuevas localidades, particiones por grupos espaciales. El preprocesamiento debe ajustarse exclusivamente con datos de entrenamiento.

</details>

## 12. Referencias

- [Dataset Rain in Australia — Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)
- [Pandas: documentación oficial](https://pandas.pydata.org/docs/user_guide/index.html)
- [Python for Data Analysis — Wes McKinney](https://wesmckinney.com/book/)
- [OpenIntro Statistics](https://www.openintro.org/book/os/)
- [Khan Academy: Estadística y probabilidad en español](https://es.khanacademy.org/math/statistics-probability)
- [Seaborn: tutorial](https://seaborn.pydata.org/tutorial.html)

---

## Próximo módulo

**Estadística descriptiva:** media, mediana, moda, medias ponderadas, varianza, desviación estándar, cuartiles y medidas robustas. Estudiaremos las fórmulas, su implementación manual en Python y su comparación con NumPy y Pandas sobre el mismo dataset.
