# Estadística computacional para ciencia de datos

## Módulo 2 — Estadística descriptiva y medidas de tendencia central

**Nivel:** universitario / magíster  
**Dataset:** [Rain in Australia — Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package) (`weatherAUS.csv`)  
**Requisito:** módulo 1, tipos de variables y exploración de datos.

> Objetivo: comprender qué representa cada medida de tendencia central, derivar su cálculo, implementarla desde cero en Python y seleccionar la medida adecuada según la naturaleza y distribución de los datos.

## 1. Fundamentos de estadística descriptiva

La estadística descriptiva resume los datos observados mediante tablas, gráficos y medidas numéricas. No demuestra causalidad ni permite generalizar automáticamente a una población no observada.

Una distribución empírica describe cómo se reparten los valores de una variable. Las medidas de tendencia central resumen su localización, mientras que las medidas de dispersión describen su variabilidad. Dos conjuntos pueden tener la misma media y comportamientos muy diferentes.

### 1.1. Notación matemática

| Símbolo | Significado |
|---|---|
| $N$ | Número de elementos de la población |
| $n$ | Número de observaciones válidas de la muestra |
| $x_i$ | Valor de la observación $i$ |
| $\mu$ | Media poblacional |
| $\bar{x}$ | Media muestral |
| $x_{(i)}$ | Observación en posición $i$ después de ordenar |
| $w_i$ | Peso asignado a la observación $i$ |
| $\sum$ | Operador de sumatoria |

Por ejemplo, si $x=(18,20,22,24,26)$:

$$\sum_{i=1}^{5}x_i=18+20+22+24+26=110.$$

### 1.2. Parámetro y estadístico

Un parámetro describe una población definida; un estadístico se calcula sobre una muestra. La media de las temperaturas de todas las estaciones y fechas de una población definida es un parámetro. La media de los registros disponibles en el CSV es un estadístico si estos representan una población más amplia. Si el objetivo se limita exactamente al CSV, es simplemente la media de ese conjunto finito.

Los registros meteorológicos pueden estar correlacionados en el tiempo y el espacio. Tener muchas filas no garantiza representatividad ni independencia.

## 2. Media aritmética

### 2.1. Definición y fórmula

La media distribuye el total de una magnitud de manera uniforme entre las observaciones.

Media poblacional:

$$\mu=\frac{1}{N}\sum_{i=1}^{N}x_i.$$

Media muestral:

$$\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i.$$

### 2.2. Ejemplo manual

Para temperaturas máximas de 18, 20, 22, 24 y 26 °C:

$$\bar{x}=\frac{18+20+22+24+26}{5}=22\ ^\circ\mathrm{C}.$$

### 2.3. Propiedades matemáticas

Si $y_i=a+bx_i$, entonces $\bar{y}=a+b\bar{x}$. Por ejemplo, al convertir Celsius a Fahrenheit, $\bar{F}=32+1.8\bar{C}$.

La suma de las desviaciones respecto de la media es cero:

$$\sum_{i=1}^{n}(x_i-\bar{x})=\sum_{i=1}^{n}x_i-n\bar{x}=0.$$

La media minimiza la suma de errores cuadrados respecto de una constante $c$:

$$S(c)=\sum_{i=1}^{n}(x_i-c)^2.$$

Derivando:

$$S'(c)=-2\sum_{i=1}^{n}(x_i-c)=2nc-2\sum_{i=1}^{n}x_i.$$

Al igualar a cero, $c=\bar{x}$. Como $S''(c)=2n>0$, se trata de un mínimo. Esta propiedad conecta la estadística descriptiva con optimización y regresión por mínimos cuadrados.

### 2.4. Implementación

```python
import numpy as np
import pandas as pd

x = [18, 20, 22, 24, 26]

def mean(values):
    if len(values) == 0:
        raise ValueError('No hay observaciones válidas')
    return sum(values) / len(values)

print(mean(x))           # 22.0
print(np.mean(x))        # 22.0
print(pd.Series(x).mean())  # 22.0
```

## 3. Mediana

La mediana divide los datos ordenados en dos mitades, en el sentido de que al menos la mitad de las observaciones queda a cada lado (incluyendo empates).

Para $n$ impar:

$$\tilde{x}=x_{((n+1)/2)}.$$

Para $n$ par:

$$\tilde{x}=\frac{x_{(n/2)}+x_{(n/2+1)}}{2}.$$

Ejemplo impar: `[18, 20, 22, 24, 26]` → 22.

Ejemplo par: `[18, 20, 22, 24]` → $(20+22)/2=21$.

```python
def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        raise ValueError('No hay observaciones válidas')
    middle = n // 2
    if n % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2

print(median(x))
print(np.median(x))
print(pd.Series(x).median())
```

La mediana minimiza la suma de desviaciones absolutas $\sum_i |x_i-c|$. Si hay un número par de datos, cualquier valor entre los dos centrales minimiza esa suma; la convención usual escoge su punto medio. Para datos ordinales, podemos identificar categorías centrales mediante el orden, pero no promediar etiquetas arbitrarias.

## 4. Moda

La moda es el valor o categoría con mayor frecuencia absoluta. Puede existir más de una moda. Si todos los valores aparecen una vez, ninguno destaca como valor modal, aunque algunas bibliotecas devuelven todos los valores empatados.

```python
from collections import Counter

def modes(values):
    counts = Counter(values)
    if not counts:
        return []
    maximum = max(counts.values())
    return [value for value, count in counts.items() if count == maximum]

wind = ['N', 'SW', 'N', 'E', 'SW', 'N']
print(modes(wind))  # ['N']
print(pd.Series(wind).mode().tolist())
```

Para variables continuas medidas con alta precisión, la moda de valores exactos puede ser poco informativa. Un histograma permite identificar intervalos de alta frecuencia, pero su resultado depende del ancho de los intervalos.

## 5. Media frente a mediana: robustez

| Datos de precipitación (mm) | Media | Mediana |
|---|---:|---:|
| 0, 0, 2, 4, 9 | 3 | 2 |
| 0, 0, 2, 4, 94 | 20 | 2 |

El cambio de un solo valor modifica la media en 17 mm y deja la mediana intacta. Esto no significa que los valores extremos sean errores; las precipitaciones intensas pueden ser información meteorológica importante.

```python
import matplotlib.pyplot as plt

for values in ([0, 0, 2, 4, 9], [0, 0, 2, 4, 94]):
    fig, ax = plt.subplots()
    ax.scatter(values, [0] * len(values), alpha=0.7)
    ax.axvline(mean(values), label='Media')
    ax.axvline(median(values), linestyle='--', label='Mediana')
    ax.set_xlabel('Precipitación (mm)')
    ax.set_yticks([])
    ax.set_xlim(-5, 100)
    ax.legend()
    plt.show()
```

## 6. Media ponderada

Cuando cada valor tiene un peso diferente:

$$\bar{x}_w=\frac{\sum_{i=1}^{n}w_ix_i}{\sum_{i=1}^{n}w_i},\qquad w_i\geq 0,\quad \sum_i w_i>0.$$

Supongamos dos localidades: A tiene 100 registros con media 20 °C y B tiene 300 registros con media 28 °C.

- Media de las localidades con igual peso: $(20+28)/2=24$ °C.
- Media de todos los registros: $(100\cdot20+300\cdot28)/400=26$ °C.

Son respuestas correctas a preguntas distintas: ¿cuál es la temperatura media de las localidades? y ¿cuál es la temperatura media de los registros disponibles?

```python
def weighted_mean(values, weights):
    if len(values) != len(weights) or len(values) == 0:
        raise ValueError('Valores y pesos incompatibles')
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError('Pesos inválidos')
    return sum(x * w for x, w in zip(values, weights)) / sum(weights)

print(weighted_mean([20, 28], [100, 300]))  # 26.0
print(np.average([20, 28], weights=[100, 300]))
```

## 7. Medias geométrica y armónica

### 7.1. Media geométrica

Adecuada para factores multiplicativos positivos, por ejemplo tasas de crecimiento sucesivas.

$$G=\left(\prod_{i=1}^{n}x_i\right)^{1/n}=\exp\left(\frac{1}{n}\sum_{i=1}^{n}\ln x_i\right).$$

Si una cantidad aumenta 20 % y luego disminuye 20 %, los factores son 1.2 y 0.8. El factor medio es $\sqrt{0.96}\approx0.9798$, equivalente a una tasa media de −2.02 % por período, no 0 %.

```python
from math import exp, log
from scipy.stats import gmean, hmean

def geometric_mean(values):
    if len(values) == 0 or any(v <= 0 for v in values):
        raise ValueError('Se requieren valores positivos')
    return exp(sum(log(v) for v in values) / len(values))

print(geometric_mean([1.2, 0.8]))
print(gmean([1.2, 0.8]))
```

La versión logarítmica exige valores estrictamente positivos. No se recomienda aplicar esta medida directamente a temperaturas Celsius ni a precipitaciones con ceros para resumir su total o promedio diario.

### 7.2. Media armónica

Adecuada para promediar ciertas tasas cuando el numerador de cada tasa permanece constante.

$$H=\frac{n}{\sum_{i=1}^{n}1/x_i}.$$

Si un vehículo recorre dos distancias iguales a 30 y 60 km/h, su velocidad promedio es $2/(1/30+1/60)=40$ km/h, no 45 km/h.

```python
def harmonic_mean(values):
    if len(values) == 0 or any(v <= 0 for v in values):
        raise ValueError('Se requieren valores positivos')
    return len(values) / sum(1 / v for v in values)

print(harmonic_mean([30, 60]))
print(hmean([30, 60]))
```

Para valores positivos se cumple $H\leq G\leq\bar{x}$, con igualdad cuando todos los valores son iguales. La media armónica no es automáticamente apropiada para promediar velocidades de viento tomadas durante intervalos iguales: en ese contexto suele corresponder la aritmética.

## 8. Elegir la medida apropiada

| Variable o situación | Medida recomendada | Motivo |
|---|---|---|
| Location, WindDir3pm | Moda | Categorías nominales |
| RainTomorrow | Moda o proporción de Yes | Categoría binaria |
| Cloud3pm | Mediana o moda; media si se interpreta en octas | Escala ordenada/discreta |
| MaxTemp | Media y mediana | Temperatura en escala de intervalo |
| Rainfall | Media, mediana y proporción de ceros | Posible asimetría y muchos ceros |
| Factores de crecimiento positivos | Geométrica | Cambios multiplicativos |
| Tasas con numerador constante | Armónica | Promedio de razones |
| Grupos con distintos tamaños | Ponderada según objetivo | Diferente representación |

Para dirección del viento, la moda es sencilla; calcular una dirección media requiere estadística circular, no media aritmética de grados.

## 9. Aplicación a weatherAUS.csv

Ejecutar desde `notebooks/02_estadistica_descriptiva.ipynb`. Si se ejecuta desde otra carpeta, ajustar la ruta. Las cifras reales se obtienen del CSV local, que no está adjunto a esta guía.

```python
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent

df = pd.read_csv(ROOT / 'data/raw/weatherAUS.csv', parse_dates=['Date'])
print(df.shape)
```

### 9.1. Resumen descriptivo

```python
columns = ['MinTemp', 'MaxTemp', 'Rainfall', 'Humidity3pm', 'Pressure3pm']
summary = df[columns].agg(['count', 'mean', 'median', 'min', 'max']).T
summary['missing'] = df[columns].isna().sum()
summary['mean_minus_median'] = summary['mean'] - summary['median']
summary.round(3)
```

`count` cuenta valores válidos, por lo que cada columna puede tener un denominador diferente. La diferencia media-mediana aporta pistas, pero no es una prueba formal de asimetría.

### 9.2. Tratamiento de ausencias

```python
x = df['MaxTemp'].dropna().tolist()
print(mean(x), df['MaxTemp'].mean())
print(median(x), df['MaxTemp'].median())
assert np.isclose(mean(x), df['MaxTemp'].mean())
assert np.isclose(median(x), df['MaxTemp'].median())
```

No reemplazar los faltantes por cero: una temperatura o precipitación faltante no equivale a una medición de cero. Las funciones propias reciben exclusivamente datos válidos y finitos.

### 9.3. Precipitación: separar frecuencia e intensidad

```python
rain = df['Rainfall'].dropna()
positive = rain[rain > 0]

print('Media diaria:', rain.mean())
print('Mediana diaria:', rain.median())
print('Proporción de ceros:', rain.eq(0).mean())
print('Media en días con precipitación positiva:', positive.mean())
print('Mediana positiva:', positive.median())
```

Comprobar primero que no haya precipitaciones negativas. Si todos los registros son no negativos y existe al menos una precipitación positiva, se cumple:

$$\bar{x}=\hat{P}(X>0)\cdot\overline{x\mid x>0}.$$

```python
assert rain.ge(0).all() and len(positive) > 0
assert np.isclose(rain.mean(), rain.gt(0).mean() * positive.mean())
```

No confundir precipitación positiva con `RainToday`: el indicador utiliza una definición de lluvia que debe verificarse en el diccionario del dataset.

### 9.4. Visualización de tendencia central

```python
for column in ['MaxTemp', 'Rainfall', 'Humidity3pm']:
    values = df[column].dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(values, bins=40, ax=ax)
    ax.axvline(values.mean(), label='Media')
    ax.axvline(values.median(), linestyle='--', label='Mediana')
    ax.set_title(f'Distribución de {column}')
    ax.legend()
    plt.tight_layout()
    plt.show()
```

Para visualizar mejor las precipitaciones positivas, puede usarse `np.log1p(positive)` como transformación exploratoria. No es equivalente a calcular la media original.

### 9.5. Comparación por localidad y mes

```python
by_location = df.groupby('Location')['MaxTemp'].agg(['count', 'mean', 'median'])
by_location.sort_values('mean', ascending=False).head(10)

print('Media de registros:', df['MaxTemp'].mean())
print('Media de localidades:', by_location['mean'].mean())
valid = by_location.dropna(subset=['mean'])
print('Media ponderada:', np.average(valid['mean'], weights=valid['count']))

monthly = (df.assign(Month=df['Date'].dt.month)
           .groupby('Month')['MaxTemp'].agg(['count', 'mean', 'median']))
monthly[['mean', 'median']].plot(marker='o', ylabel='Temperatura (°C)')
plt.show()
```

Las diferencias mensuales pueden reflejar estacionalidad, pero también cambios de cobertura de estaciones y años. Australia se encuentra mayormente en el hemisferio sur; no generalizar patrones locales sin analizar cada región.

### 9.6. Media de una variable binaria

```python
y = df['RainTomorrow'].map({'No': 0, 'Yes': 1})
print('Proporción empírica de lluvia mañana:', y.mean())
print(df['RainTomorrow'].value_counts(normalize=True))
```

Para variables binarias 0/1, la media es la proporción de unos entre observaciones válidas. Esto no significa que la categoría se transforme en una magnitud continua.

## 10. Modularidad: trasladar el código a src/

La estructura evoluciona así:

```text
estadistica-computacional/
├── docs/02_estadistica_descriptiva.md
├── notebooks/02_estadistica_descriptiva.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   └── descriptive.py
└── tests/test_descriptive.py
```

Una vez comprendidas las funciones de las secciones 2 a 7, trasladarlas (junto con los imports de `Counter`, `exp` y `log`) a `src/descriptive.py`. No incluir llamadas `print()` ni código exploratorio en ese módulo. Las funciones son didácticas y su contrato exige valores válidos, finitos, sin ausencias.

En el notebook, antes de importar las funciones:

```python
import sys
sys.path.insert(0, str(ROOT))
from src.descriptive import mean, median, modes, weighted_mean
```

### 10.1. Pruebas unitarias

Instalar `pytest` y actualizar `requirements.txt`.

```bash
pip install pytest
pip freeze > requirements.txt
```

En `tests/test_descriptive.py`:

```python
import pytest
from src.descriptive import mean, median, modes, weighted_mean, geometric_mean, harmonic_mean

def test_mean():
    assert mean([1, 2, 3]) == 2
    with pytest.raises(ValueError):
        mean([])

def test_median():
    assert median([9, 1, 3]) == 3
    assert median([4, 1, 3, 2]) == 2.5

def test_modes():
    assert set(modes(['a', 'b', 'a', 'b'])) == {'a', 'b'}

def test_weighted_mean():
    assert weighted_mean([20, 28], [100, 300]) == 26
    with pytest.raises(ValueError):
        weighted_mean([1, 2], [0, 0])

def test_other_means():
    assert geometric_mean([1, 4]) == pytest.approx(2)
    assert harmonic_mean([30, 60]) == pytest.approx(40)
```

Desde la raíz del repositorio: `python -m pytest -q`.

## 11. Ejercicios propuestos

Resolver primero sin consultar las soluciones.

1. Calcular manualmente media y mediana de `[12, 15, 18, 20, 35]`.
2. Cambiar 35 por 135. Explicar el efecto sobre las medidas.
3. Demostrar la propiedad de suma de desviaciones nula con los datos del ejercicio 1.
4. Calcular media y mediana de `MinTemp` por localidad e identificar la mayor diferencia absoluta.
5. Encontrar las modas de `WindGustDir` y explicar por qué no corresponde usar la media aritmética.
6. Comparar la media de `Rainfall` incluyendo ceros y excluyéndolos. Explicar qué pregunta responde cada una.
7. Calcular la media de `Humidity3pm` para cada categoría de `RainTomorrow` e informar el número de datos válidos.
8. Comparar media global, media de medias por localidad y media ponderada para `MaxTemp`.
9. Calcular media y mediana de `MaxTemp` por localidad y mes; visualizar una localidad.
10. Calcular la media geométrica de los factores `[1.1, 0.9, 1.2]` y expresar la tasa equivalente.
11. Usar las funciones propias para comprobar los resultados de Pandas y SciPy.
12. Redactar una conclusión de 150–200 palabras sobre tendencia central, ausencias, asimetría y limitaciones del dataset.

## 12. Soluciones orientativas

**1–3.** Media $=100/5=20$; mediana $=18$. Con el valor 135, media $=200/5=40$, mediana $=18$. Desviaciones originales: −8, −5, −2, 0, 15; su suma es cero.

**4.**

```python
s = df.groupby('Location')['MinTemp'].agg(['mean', 'median'])
s['difference'] = (s['mean'] - s['median']).abs()
s.nlargest(1, 'difference')
```

**5.** `df['WindGustDir'].mode()`; las direcciones son categorías circulares, no cantidades lineales.

**6.** Usar sección 9.3. La media diaria incluye días secos; la media condicional caracteriza la intensidad cuando se registra precipitación positiva.

**7.**

```python
df.groupby('RainTomorrow')['Humidity3pm'].agg(['count', 'mean', 'median'])
```

**8.** Usar sección 9.5. La media global debe coincidir con la ponderada por registros válidos, salvo redondeo. La media no ponderada puede diferir.

**9.**

```python
groups = (df.assign(Month=df['Date'].dt.month)
          .groupby(['Location', 'Month'])['MaxTemp']
          .agg(['count', 'mean', 'median']))
groups.loc['Sydney'][['mean', 'median']].plot(marker='o')
plt.show()
```

**10.** `geometric_mean([1.1, 0.9, 1.2]) - 1` (aproximadamente 5.91 % por período).

**11.** Usar `np.isclose` o `pytest.approx` y aplicar la misma política de exclusión de faltantes antes de comparar.

**12.** Indicar la medida seleccionada, los resultados reales, su unidad, el denominador y al menos una limitación. No inventar cifras ni interpretar una diferencia descriptiva como evidencia causal o significativa.

## 13. Lista de verificación

- [ ] Distingo parámetro de estadístico y comprendo la sumatoria.
- [ ] Puedo calcular manualmente media, mediana y moda.
- [ ] Comprendo el criterio de mínimos cuadrados y desviaciones absolutas.
- [ ] Identifico cuándo usar ponderación, media geométrica o armónica.
- [ ] Distingo un cero de un valor faltante.
- [ ] Comparo las implementaciones propias con bibliotecas especializadas.
- [ ] Puedo interpretar los resultados meteorológicos sin asumir independencia.
- [ ] Incorporé funciones reutilizables a `src/` y pruebas a `tests/`.

## 14. Referencias y lecturas

- [OpenIntro Statistics](https://www.openintro.org/book/os/)
- [Khan Academy: estadística y probabilidad](https://es.khanacademy.org/math/statistics-probability)
- [Pandas: estadísticas descriptivas](https://pandas.pydata.org/docs/user_guide/basics.html#descriptive-statistics)
- [NumPy: funciones estadísticas](https://numpy.org/doc/stable/reference/routines.statistics.html)
- [SciPy: funciones estadísticas](https://docs.scipy.org/doc/scipy/reference/stats.html)

## Próximo módulo

Medidas de dispersión y posición: rango, varianza poblacional y muestral, corrección de Bessel, desviación estándar, error estándar, coeficiente de variación, cuartiles, percentiles, rango intercuartílico y medidas robustas. Se trabajará la derivación matemática y la implementación desde cero. El coeficiente de variación requiere una escala de razón y no se interpretará directamente sobre temperaturas Celsius.
