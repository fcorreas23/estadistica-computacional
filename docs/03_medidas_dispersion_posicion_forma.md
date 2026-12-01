# Estadística computacional para ciencia de datos

## Módulo 3 — Medidas de dispersión, posición y forma

**Nivel:** universitario / magíster  
**Dataset:** [Rain in Australia — Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), `weatherAUS.csv`  
**Requisitos:** módulos 1 y 2, Python, Pandas y NumPy.

> Objetivo: comprender y derivar las medidas de variabilidad, implementar sus fórmulas desde cero, verificar los resultados y elegir medidas apropiadas para datos meteorológicos.

## 1. ¿Por qué medir la dispersión?

La tendencia central resume dónde se sitúan los datos, pero no indica cuánto varían. Consideremos dos estaciones con cinco temperaturas máximas diarias (ejemplo simulado):

| Día | Estación A (°C) | Estación B (°C) |
|---|---:|---:|
| 1 | 18 | 10 |
| 2 | 20 | 16 |
| 3 | 22 | 22 |
| 4 | 24 | 28 |
| 5 | 26 | 34 |
| Media | 22 | 22 |

Aunque ambas medias son iguales, la segunda estación presenta mayor variabilidad. La dispersión no es necesariamente un error: puede reflejar cambios meteorológicos reales.

| Medida | Qué describe | Unidad |
|---|---|---|
| Rango | Distancia entre extremos | Original |
| Varianza | Promedio ajustado o no de desviaciones cuadráticas | Original al cuadrado |
| Desviación estándar | Raíz de la varianza | Original |
| Coeficiente de variación | Dispersión relativa a la media | Adimensional, usualmente % |
| Rango intercuartílico (IQR) | Amplitud del 50 % central | Original |
| MAD | Mediana de desviaciones absolutas respecto de la mediana | Original |
| Error estándar | Incertidumbre de un estimador | Unidad del estimador |

## 2. Rango

$$R=x_{\max}-x_{\min}.$$

Para A: $26-18=8$ °C. Para B: $34-10=24$ °C.

```python
import numpy as np
import pandas as pd

A = np.array([18, 20, 22, 24, 26])
B = np.array([10, 16, 22, 28, 34])
print(np.ptp(A), np.ptp(B))  # 8, 24
```

El rango es sencillo, pero depende únicamente de dos valores. Un extremo puede cambiarlo considerablemente y su valor suele crecer con el tamaño muestral.

## 3. Varianza poblacional y muestral

### 3.1. Desviaciones respecto de la media

Recordemos que $\sum_i(x_i-\bar{x})=0$. Por ello, promediar directamente las desviaciones con signo no mide la dispersión. Una alternativa es elevarlas al cuadrado.

### 3.2. Varianza poblacional

Para una población finita de $N$ elementos:

$$\sigma^2=\frac{1}{N}\sum_{i=1}^N(x_i-\mu)^2.$$

Para una variable aleatoria con segundo momento finito, $\sigma^2=E[(X-\mu)^2]$.

### 3.3. Varianza muestral corregida

$$s^2=\frac{1}{n-1}\sum_{i=1}^n(x_i-\bar{x})^2,\qquad n\ge 2.$$

La media poblacional $\mu$ generalmente es desconocida y se reemplaza por la media muestral. La corrección del denominador compensa el sesgo bajo ciertos supuestos, explicados en la sección 4.

### 3.4. Ejemplo manual

Para A, $\bar{x}=22$:

| $x_i$ | $x_i-\bar{x}$ | $(x_i-\bar{x})^2$ |
|---:|---:|---:|
| 18 | -4 | 16 |
| 20 | -2 | 4 |
| 22 | 0 | 0 |
| 24 | 2 | 4 |
| 26 | 4 | 16 |
| Suma | 0 | 40 |

Si consideramos estos cinco valores como toda la población de interés, la varianza es $40/5=8$ °C². Si los tratamos como una muestra y usamos la corrección, $s^2=40/4=10$ °C².

Para B, las desviaciones son tres veces las de A: la suma cuadrática es 360 y la varianza corregida es 90 °C².

```python
print(np.var(A, ddof=0))  # 8.0
print(np.var(A, ddof=1))  # 10.0
print(pd.Series(A).var())  # 10.0
```

`ddof` significa *delta degrees of freedom*: el divisor es `n - ddof`. NumPy usa 0 por defecto; Pandas usa 1. Especificarlo explícitamente evita confusiones.

## 4. Corrección de Bessel: ¿por qué n-1?

### 4.1. Intuición y grados de libertad

Si conocemos la media y cuatro desviaciones de cinco observaciones, la quinta desviación está determinada por la condición de suma cero. Hay cuatro desviaciones que pueden variar libremente.

Sin embargo, esta intuición no basta para demostrar que dividir por $n-1$ elimina el sesgo.

### 4.2. Demostración matemática

Supongamos $X_1,\ldots,X_n$ independientes e idénticamente distribuidas (i.i.d.), con media $\mu$ y varianza finita $\sigma^2$. Escribimos:

$$X_i-\mu=(X_i-\bar X)+(\bar X-\mu).$$

Elevando al cuadrado y sumando, el término cruzado desaparece porque $\sum_i(X_i-\bar X)=0$:

$$\sum_{i=1}^n(X_i-\mu)^2=\sum_{i=1}^n(X_i-\bar X)^2+n(\bar X-\mu)^2.$$

Tomamos esperanza matemática (promedio teórico sobre muestras repetidas):

$$n\sigma^2=E\left[\sum_{i=1}^n(X_i-\bar X)^2\right]+nE[(\bar X-\mu)^2].$$

Como $E[\bar X]=\mu$ y, bajo independencia, $\operatorname{Var}(\bar X)=\sigma^2/n$:

$$E\left[\sum_{i=1}^n(X_i-\bar X)^2\right]=(n-1)\sigma^2.$$

Por tanto:

$$E[s^2]=E\left[\frac{\sum_i(X_i-\bar X)^2}{n-1}\right]=\sigma^2.$$

En cambio, si dividimos por $n$:

$$E\left[\frac{\sum_i(X_i-\bar X)^2}{n}\right]=\frac{n-1}{n}\sigma^2.$$

El estimador sin corrección subestima la varianza **en esperanza**, no necesariamente en cada muestra. No se requiere normalidad para esta demostración. La raíz cuadrada de la varianza corregida no es, en general, un estimador insesgado de la desviación estándar.

### 4.3. Simulación computacional

Simularemos 50 000 muestras independientes de tamaño 5 de una población normal con media 22 y varianza 16. La normalidad es una elección didáctica, no una condición de Bessel.

```python
rng = np.random.default_rng(42)
samples = rng.normal(loc=22, scale=4, size=(50_000, 5))
v0 = samples.var(axis=1, ddof=0)
v1 = samples.var(axis=1, ddof=1)
print(v0.mean(), v1.mean())
# Valores esperados teóricos: 12.8 y 16.0 (simulación aproximada)
```

```python
import matplotlib.pyplot as plt

plt.hist(v0, bins=60, alpha=.5, label='ddof=0')
plt.hist(v1, bins=60, alpha=.5, label='ddof=1')
plt.axvline(16, color='black', linestyle='--', label='Varianza real')
plt.xlabel('Varianza estimada')
plt.ylabel('Frecuencia')
plt.legend()
plt.show()
```

Repite para tamaños 10, 30 y 100. ¿Qué ocurre con el sesgo relativo $1/n$? ¿Qué ocurre con la dispersión de las estimaciones?

## 5. Desviación estándar

$$\sigma=\sqrt{\sigma^2},\qquad s=\sqrt{s^2}.$$

Para A, $s=\sqrt{10}\approx3.16$ °C; para B, $s=\sqrt{90}\approx9.49$ °C. Esta medida recupera las unidades originales. No es la distancia absoluta promedio, sino la raíz de una medida cuadrática.

```python
print(np.std(A, ddof=1), np.std(B, ddof=1))
```

Si $Y=a+bX$, entonces $\operatorname{Var}(Y)=b^2\operatorname{Var}(X)$ y $s_Y=|b|s_X$. Convertir Celsius a Fahrenheit multiplica la desviación estándar por 1.8, sin que la constante 32 afecte la dispersión.

### 5.1. Regla empírica y desigualdad de Chebyshev

En una distribución normal, aproximadamente 68.3 %, 95.4 % y 99.7 % de la probabilidad se encuentra dentro de 1, 2 y 3 desviaciones estándar de la media. No aplicar automáticamente esta regla a precipitaciones u otras distribuciones asimétricas.

Para cualquier distribución con varianza finita, Chebyshev garantiza $P(|X-\mu|\ge k\sigma)\le 1/k^2$ para $k>0$ y $\sigma>0$. Así, al menos 75 % de la probabilidad está a menos de dos desviaciones estándar de la media. Es una cota teórica, no una prueba de normalidad.

## 6. Desviación estándar versus error estándar

La desviación estándar describe variabilidad entre observaciones. El error estándar de la media describe variabilidad entre medias de muestras repetidas.

Bajo independencia y varianza común:

$$SE(\bar X)=\frac{\sigma}{\sqrt n},\qquad \widehat{SE}(\bar X)=\frac{s}{\sqrt n}.$$

Para A, $\widehat{SE}=\sqrt{10}/\sqrt5\approx1.414$ °C, suponiendo observaciones independientes.

```python
print(pd.Series(A).sem())
```

**Advertencia meteorológica:** los días sucesivos pueden estar autocorrelacionados. En general, $\operatorname{Var}(\bar X)=n^{-2}\sum_i\sum_j\operatorname{Cov}(X_i,X_j)$. Ignorar las covarianzas puede subestimar la incertidumbre. No usaremos el error estándar ingenuo para afirmar precisión inferencial sobre todo el CSV.

## 7. Coeficiente de variación (CV)

$$CV=100\frac{s}{\bar{x}}.$$

Se utiliza para comparar dispersión relativa en variables de escala de razón, con media positiva y suficientemente alejada de cero. Por ejemplo, velocidades del viento o precipitaciones positivas. En precipitación diaria, los ceros genuinos pueden incluirse si el objetivo es la variabilidad de todos los días.

Ejemplo simulado: dos grupos de velocidades medias 10 y 20 km/h, ambos con desviación estándar 5 km/h, tienen CV de 50 % y 25 %, respectivamente.

**No comparar temperaturas Celsius mediante CV:** el origen de esa escala es arbitrario. La transformación a Kelvin modifica el cociente sin modificar la dispersión absoluta. Tampoco interpretar el CV con medias cercanas a cero.

## 8. Medidas de posición: cuantiles, cuartiles y percentiles

Un cuantil de orden $p$ delimita una fracción de la distribución. En una muestra finita pueden existir empates y diferentes convenciones de interpolación, por lo que la fracción exacta debajo del cuantil no siempre es $p$.

| Medida | Orden | Interpretación aproximada |
|---|---:|---|
| Primer cuartil $Q_1$ | 0.25 | 25 % inferior |
| Mediana $Q_2$ | 0.50 | 50 % inferior |
| Tercer cuartil $Q_3$ | 0.75 | 75 % inferior |
| Percentil 95 | 0.95 | Umbral de valores altos |

### 8.1. Cálculo manual: interpolación lineal

Usaremos la convención por defecto de Pandas y NumPy (`linear`). Ordena $x_{(1)},\ldots,x_{(n)}$ y calcula la posición con índice desde cero $h=(n-1)p$. Sea $j=\lfloor h\rfloor$ y $g=h-j$.

$$Q(p)=(1-g)x_{(j+1)}+g x_{(j+2)}$$

Si $j=n-1$, se devuelve el último valor sin interpolar.

Para $x=[2,4,6,8,10,12]$ y $p=0.25$: $h=1.25$, $j=1$, $g=0.25$. Por tanto $Q_1=4+0.25(6-4)=4.5$. De igual manera, $Q_2=7$ y $Q_3=9.5$.

```python
x = pd.Series([2, 4, 6, 8, 10, 12])
print(x.quantile([.25, .5, .75, .95], interpolation='linear'))
```

Distintos libros o programas pueden dar cuartiles diferentes para muestras pequeñas; indica la convención utilizada.

## 9. Medidas robustas: IQR y MAD

### 9.1. Rango intercuartílico

$$IQR=Q_3-Q_1.$$

En el ejemplo anterior, $IQR=9.5-4.5=5$. Es menos sensible a extremos que el rango total.

### 9.2. Desviación absoluta mediana (MAD)

$$MAD=\operatorname{mediana}(|x_i-\operatorname{mediana}(x)|).$$

Para A, la mediana es 22 y las desviaciones absolutas son 4, 2, 0, 2, 4. Su mediana es 2 °C. Bajo normalidad, $1.4826\,MAD$ es un estimador consistente de la desviación estándar poblacional. El factor no es universal para otras distribuciones.

```python
from scipy.stats import median_abs_deviation
print(median_abs_deviation(A))  # 2.0
print(median_abs_deviation(A, scale='normal'))  # aprox. 2.965
```

MAD puede valer cero si muchos registros son idénticos (por ejemplo, precipitaciones con abundantes ceros). Eso no implica que todas las observaciones sean iguales.

### 9.3. Experimento con un extremo

```python
for values in [A, [18, 20, 22, 24, 100]]:
    s = pd.Series(values)
    print({'rango': s.max()-s.min(), 'std': s.std(),
           'IQR': s.quantile(.75)-s.quantile(.25),
           'MAD': median_abs_deviation(s)})
```

Predice qué medidas cambiarán antes de ejecutar. La desviación estándar y el rango aumentan; IQR y MAD permanecen iguales en este ejemplo particular.

## 10. Boxplot y posibles valores atípicos

Las cercas de Tukey son:

$$L=Q_1-1.5\,IQR,\qquad U=Q_3+1.5\,IQR.$$

Los puntos fuera de las cercas se señalan como potencialmente atípicos. Los bigotes de un boxplot convencional llegan a las observaciones más extremas dentro de las cercas, no necesariamente a las cercas mismas.

Un día con precipitación extrema puede ser real y científicamente relevante. No eliminarlo solo por ser atípico. Revisar unidades, contexto, estación y calidad del registro.

```python
import seaborn as sns
sns.boxplot(x=[18, 20, 22, 24, 100])
plt.show()
```

## 11. Medidas de forma: asimetría y curtosis

Definimos los momentos centrales empíricos $m_k=n^{-1}\sum_i(x_i-\bar x)^k$.

### 11.1. Asimetría

$$g_1=\frac{m_3}{m_2^{3/2}}.$$

Asimetría positiva indica predominio de desviaciones cúbicas positivas (habitualmente cola derecha larga); negativa, lo contrario. Una asimetría cercana a cero no garantiza normalidad ni simetría exacta.

### 11.2. Curtosis

$$g_2=\frac{m_4}{m_2^2}-3.$$

Esta es la curtosis en exceso (Fisher); en la población normal vale cero. La curtosis de Pearson no resta 3. La curtosis está relacionada con el peso de valores extremos estandarizados, no únicamente con la altura del pico.

```python
from scipy.stats import skew, kurtosis

v = np.array([1, 2, 3, 4, 20])
print(skew(v, bias=True))  # g1
print(kurtosis(v, fisher=True, bias=True))  # g2
print(pd.Series(v).skew())  # corrección muestral
print(pd.Series(v).kurt())  # exceso, corrección muestral
```

Las funciones de Pandas aplican correcciones de sesgo distintas de los momentos empíricos directos. `skew(v, bias=False)` y `kurtosis(v, fisher=True, bias=False)` permiten compararlas para muestras no constantes de tamaño suficiente. La asimetría y curtosis basadas en momentos no se definen cuando $m_2=0$.

## 12. Implementación reutilizable en Python

Agregar las siguientes funciones al archivo `src/descriptive.py` del módulo 2 (no reemplazar las funciones previas). Política de estas funciones: rechazar entradas vacías, no finitas; se esperan secuencias unidimensionales. El usuario debe tratar los faltantes explícitamente antes de llamar.

```python
import math
from statistics import median as _median


def _valid_values(values):
    x = [float(v) for v in values]
    if not x or not all(math.isfinite(v) for v in x):
        raise ValueError('Se requieren valores finitos no vacíos')
    return x


def data_range(values):
    x = _valid_values(values)
    return max(x) - min(x)


def variance(values, ddof=1):
    x = _valid_values(values)
    n = len(x)
    if ddof not in (0, 1) or n <= ddof:
        raise ValueError('ddof debe ser 0 o 1 y menor que n')
    mean_x = math.fsum(x) / n
    return math.fsum((v - mean_x)**2 for v in x) / (n - ddof)


def standard_deviation(values, ddof=1):
    return math.sqrt(variance(values, ddof))


def standard_error(values):
    # Fórmula convencional bajo independencia y varianza común.
    x = _valid_values(values)
    return standard_deviation(x) / math.sqrt(len(x))


def coefficient_of_variation(values, *, min_mean=0.0):
    # Usar únicamente cuando la escala de razón sea apropiada.
    x = _valid_values(values)
    mean_x = math.fsum(x) / len(x)
    if not math.isfinite(min_mean) or min_mean < 0 or mean_x <= min_mean:
        raise ValueError('Media positiva superior al umbral requerido')
    return 100 * standard_deviation(x) / mean_x


def quantile_linear(values, p):
    x = sorted(_valid_values(values))
    if not 0 <= p <= 1:
        raise ValueError('p debe estar entre 0 y 1')
    h = (len(x) - 1) * p
    j = math.floor(h)
    if j == len(x) - 1:
        return x[j]
    g = h - j
    return x[j] + g * (x[j+1] - x[j])


def iqr(values):
    x = _valid_values(values)
    return quantile_linear(x, .75) - quantile_linear(x, .25)


def mad(values):
    x = _valid_values(values)
    center = _median(x)
    return _median([abs(v-center) for v in x])


def moment_shape(values):
    x = _valid_values(values)
    center = math.fsum(x) / len(x)
    d = [v-center for v in x]
    m2 = math.fsum(v**2 for v in d) / len(x)
    if m2 == 0:
        raise ValueError('Forma indefinida para datos constantes')
    m3 = math.fsum(v**3 for v in d) / len(x)
    m4 = math.fsum(v**4 for v in d) / len(x)
    return m3 / m2**1.5, m4 / m2**2 - 3
```

La implementación de varianza usa dos pasadas (media y desviaciones), evitando la cancelación numérica de la fórmula $\overline{x^2}-\bar{x}^2$ cuando los valores son grandes pero muy próximos. Para producción con grandes datasets, preferir las bibliotecas optimizadas; estas funciones son didácticas.

## 13. Pruebas unitarias

Agregar estas pruebas a `tests/test_descriptive.py` sin eliminar las del módulo 2.

```python
import numpy as np
import pytest
from scipy.stats import median_abs_deviation, skew, kurtosis
from src.descriptive import (
    data_range, variance, standard_deviation, standard_error,
    coefficient_of_variation, quantile_linear, iqr, mad, moment_shape,
)


def test_dispersion_known_values():
    x = [18, 20, 22, 24, 26]
    assert data_range(x) == 8
    assert variance(x, ddof=0) == 8
    assert variance(x) == 10
    assert standard_deviation(x) == pytest.approx(np.sqrt(10))
    assert standard_error(x) == pytest.approx(np.sqrt(2))
    assert mad(x) == 2


@pytest.mark.parametrize('p', [0, .25, .5, .75, .95, 1])
def test_quantiles(p):
    x = [2, 4, 6, 8, 10, 12]
    assert quantile_linear(x, p) == pytest.approx(np.quantile(x, p))


def test_compare_libraries():
    x = [1, 2, 3, 4, 20]
    assert variance(x) == pytest.approx(np.var(x, ddof=1))
    assert iqr(x) == pytest.approx(np.quantile(x,.75)-np.quantile(x,.25))
    assert mad(x) == pytest.approx(median_abs_deviation(x))
    assert moment_shape(x) == pytest.approx((skew(x), kurtosis(x)))
    assert coefficient_of_variation(x) == pytest.approx(100*np.std(x,ddof=1)/np.mean(x))


@pytest.mark.parametrize('x', [[], [1], [1, float('nan')]])
def test_invalid_variance(x):
    with pytest.raises(ValueError):
        variance(x)


def test_constant_data():
    assert variance([3, 3, 3]) == 0
    assert iqr([3, 3, 3]) == 0
    with pytest.raises(ValueError):
        moment_shape([3, 3, 3])
```

Desde la raíz del repositorio:

```bash
pip install pytest
python -m pytest -q
```

## 14. Laboratorio con weatherAUS.csv

Crear `notebooks/03_medidas_dispersion.ipynb`. Las cifras reales se obtienen al ejecutar el notebook; no se han supuesto resultados del CSV.

### 14.1. Carga y preparación

```python
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.descriptive import variance, standard_deviation, iqr, mad

df = pd.read_csv(ROOT / 'data/raw/weatherAUS.csv', parse_dates=['Date'])
print(df.shape)
print(df[['Date','Location']].duplicated().sum())
```

### 14.2. Tabla descriptiva de dispersión

```python
columns = ['MinTemp', 'MaxTemp', 'Rainfall', 'Humidity3pm',
           'Pressure3pm', 'WindSpeed3pm']
num = df[columns]
summary = pd.DataFrame({
    'n_valid': num.count(),
    'missing': num.isna().sum(),
    'mean': num.mean(),
    'median': num.median(),
    'range': num.max() - num.min(),
    'variance': num.var(ddof=1),
    'std': num.std(ddof=1),
    'Q1': num.quantile(.25),
    'Q3': num.quantile(.75),
    'IQR': num.quantile(.75)-num.quantile(.25),
    'MAD': (num-num.median()).abs().median(),
    'skewness': num.skew(),
    'excess_kurtosis': num.kurt(),
})
print(summary.round(3))
```

No comparar directamente las varianzas de magnitudes con unidades diferentes. Una varianza mayor de presión no significa necesariamente mayor variabilidad física que una varianza de temperatura.

### 14.3. Comparar funciones propias y bibliotecas

```python
x = df['MaxTemp'].dropna().tolist()
assert np.isclose(variance(x), np.var(x, ddof=1))
assert np.isclose(standard_deviation(x), np.std(x, ddof=1))
assert np.isclose(iqr(x), np.quantile(x,.75)-np.quantile(x,.25))
assert np.isclose(mad(x), (pd.Series(x)-pd.Series(x).median()).abs().median())
```

### 14.4. Comparar estaciones meteorológicas

```python
stations = df.groupby('Location')['MaxTemp'].agg(
    n='count', mean='mean', std='std', median='median',
    IQR=lambda x: x.quantile(.75)-x.quantile(.25)
)
print(stations.query('n >= 100').sort_values('std', ascending=False).head(10))
```

El umbral de 100 es una decisión didáctica, no garantía de independencia o comparabilidad. Las diferencias pueden depender de estacionalidad, años disponibles y cobertura de cada estación.

```python
selected = ['Sydney', 'Melbourne', 'Perth', 'Darwin']
subset = df[df['Location'].isin(selected)]
sns.boxplot(data=subset, x='Location', y='MaxTemp', order=selected)
plt.ylabel('Temperatura máxima (°C)')
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()
```

### 14.5. Dispersión estacional

```python
sydney = df.loc[df['Location'].eq('Sydney')].copy()
sydney['Month'] = sydney['Date'].dt.month
monthly = sydney.groupby('Month')['MaxTemp'].agg(['count','mean','std','median'])
print(monthly)
monthly['std'].plot(marker='o', xticks=range(1,13))
plt.ylabel('Desviación estándar (°C)')
plt.xlabel('Mes')
plt.show()
```

Comparar la variabilidad mensual con la anual permite explorar el efecto de mezclar estaciones del año. La varianza total combina variación dentro y entre grupos: $\operatorname{Var}(X)=E[\operatorname{Var}(X\mid G)]+\operatorname{Var}(E[X\mid G])$. Esta identidad se aplica con ponderaciones y varianzas poblacionales coherentes para una distribución empírica.

### 14.6. Precipitación: ceros y cola derecha

```python
rain = df['Rainfall'].dropna()
print('Fracción de ceros:', rain.eq(0).mean())
positive = rain[rain > 0]
for label, s in [('Todos los días válidos', rain), ('Días con precipitación positiva', positive)]:
    print(label, s.describe(), 'IQR:', s.quantile(.75)-s.quantile(.25))
    print('Asimetría:', s.skew(), 'Curtosis:', s.kurt())
```

Los dos grupos responden preguntas diferentes. No confundir precipitación positiva con la definición exacta de `RainToday` del dataset. Revisar posibles valores negativos antes de interpretar.

```python
sns.histplot(positive, bins=50)
plt.xlabel('Precipitación positiva (mm)')
plt.show()
```

### 14.7. Detección de posibles valores atípicos

```python
s = df['Rainfall']
q1, q3 = s.quantile([.25,.75])
spread = q3-q1
lower, upper = q1-1.5*spread, q3+1.5*spread
flag = (s < lower) | (s > upper)
print(df.loc[flag, ['Date','Location','Rainfall']].sort_values('Rainfall', ascending=False).head(10))
print('Fracción marcada entre valores válidos:', flag[s.notna()].mean())
```

En una distribución con muchos ceros y una cola derecha larga, el método puede marcar muchos registros válidos. No es una regla automática de limpieza. Repetir por localidad y mes permite una evaluación contextual.

### 14.8. CV de velocidad del viento

```python
wind = df.groupby('Location')['WindSpeed3pm'].agg(['count','mean','std'])
wind['CV_pct'] = 100 * wind['std'] / wind['mean'].where(wind['mean'] > 0)
print(wind.query('count >= 100').sort_values('CV_pct', ascending=False).head())
```

Inspeccionar medias pequeñas antes de interpretar. El CV no es una medida robusta ni una prueba de diferencias significativas.

### 14.9. Guardar resultados

```python
output = ROOT / 'results/tables'
output.mkdir(parents=True, exist_ok=True)
summary.to_csv(output / '03_dispersion_summary.csv')
stations.to_csv(output / '03_dispersion_by_location.csv')
```

## 15. Ejercicios prácticos (resolver antes de mirar las soluciones)

1. Calcula manualmente rango, media, varianza con divisor n y n-1, y desviación estándar corregida de [4, 6, 8, 10, 12].
2. Explica por qué la suma de desviaciones no sirve como medida de dispersión.
3. Demuestra que la varianza no cambia al sumar una constante a todos los valores.
4. Simula muestras de tamaño 10 y 100 con varianza verdadera 25 y compara ambos estimadores de varianza.
5. Calcula Q1, Q2, Q3 e IQR de [2, 4, 6, 8, 10, 12] por interpolación lineal.
6. Compara desviación estándar, IQR y MAD antes y después de reemplazar 26 por 100 en A.
7. Identifica la localidad con mayor desviación estándar de `MaxTemp` entre las que tienen al menos 100 registros válidos.
8. Compara IQR de `Humidity3pm` según `RainTomorrow`. Incluye el tamaño válido de cada grupo.
9. Calcula el percentil 95 de precipitación positiva por localidad. ¿Por qué no equivale a un período de retorno de eventos extremos?
10. Compara la asimetría de `Rainfall` con y sin ceros. Explica el cambio sin asumir normalidad.
11. Explica por qué no debemos utilizar el CV para comparar temperaturas en Celsius.
12. Calcula la desviación estándar de temperaturas de Sydney por mes y discute por qué el error estándar convencional puede ser engañoso.

## 16. Soluciones y orientaciones

1. Rango 8, media 8, suma cuadrática 40, varianzas 8 y 10, desviación estándar corregida $\sqrt{10}$.
2. Las desviaciones positivas y negativas se cancelan exactamente por definición de la media.
3. Si $y_i=x_i+a$, entonces $\bar y=\bar x+a$ y $y_i-\bar y=x_i-\bar x$. La suma cuadrática y el divisor no cambian.
4. Usar sección 4.3 con `scale=5` y `size=(50_000,n)`. Los valores esperados para `ddof=0` son 22.5 y 24.75; para `ddof=1`, 25 en ambos casos.
5. Q1=4.5, Q2=7, Q3=9.5, IQR=5.
6. La desviación estándar pasa de 3.1623 a aproximadamente 35.40056 (verifica el cálculo con Python); IQR=4 y MAD=2 en ambos casos.
7. `stations.query('n >= 100')['std'].idxmax()`.
8. `df.groupby('RainTomorrow')['Humidity3pm'].agg(n='count', IQR=lambda s: s.quantile(.75)-s.quantile(.25))`.
9. `df.loc[df['Rainfall'] > 0].groupby('Location')['Rainfall'].quantile(.95)`. Un período de retorno requiere un modelo de extremos, escala temporal y supuestos de dependencia; aquí solo estimamos un cuantil condicional.
10. `rain.skew()` frente a `positive.skew()`. Reportar ambos resultados reales; la inclusión de ceros modifica la distribución y sus momentos.
11. Celsius tiene un cero arbitrario; el cociente cambia al cambiar el origen sin cambiar la dispersión física.
12. Usar sección 14.5. La autocorrelación, la estacionalidad y los registros faltantes afectan la precisión; no asumir días independientes.

## 17. Lista de verificación

- [ ] Distingo varianza poblacional y muestral y sé usar `ddof`.
- [ ] Comprendo la demostración de Bessel y sus supuestos.
- [ ] Distingo desviación estándar y error estándar.
- [ ] Sé cuándo usar CV, IQR y MAD.
- [ ] Calculo cuantiles y conozco la convención de interpolación.
- [ ] Interpreto asimetría y curtosis sin confundirlas con pruebas de normalidad.
- [ ] Identifico extremos sin eliminarlos automáticamente.
- [ ] Incorporé las funciones a `src/` y ejecuté las pruebas.
- [ ] Generé e interpreté las tablas del dataset real.

## 18. Referencias

- [OpenIntro Statistics](https://www.openintro.org/book/os/)
- [NIST — Engineering Statistics Handbook](https://www.itl.nist.gov/div898/handbook/)
- [NumPy — funciones estadísticas](https://numpy.org/doc/stable/reference/routines.statistics.html)
- [Pandas — documentación](https://pandas.pydata.org/docs/)
- [SciPy — funciones estadísticas](https://docs.scipy.org/doc/scipy/reference/stats.html)

## Próximo módulo

Análisis exploratorio de datos (EDA): análisis univariado, bivariado y multivariado, selección de gráficos, distribuciones empíricas, estacionalidad, datos faltantes, relaciones entre variables y construcción de un informe reproducible.
