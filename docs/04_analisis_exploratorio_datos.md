# Estadística computacional para ciencia de datos

## Módulo 4 — Análisis exploratorio de datos (EDA)

**Nivel:** universitario / magíster  
**Dataset:** [Rain in Australia — Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), `weatherAUS.csv`  
**Requisitos:** módulos 1–3, Python, Pandas, NumPy, Matplotlib, Seaborn.

> Objetivo: integrar la estadística descriptiva con la visualización, evaluar la calidad y estructura temporal de los datos, descubrir asociaciones y generar un informe reproducible. No confundir exploración con confirmación de hipótesis.

## 1. ¿Qué es el EDA?

El análisis exploratorio de datos (Exploratory Data Analysis) es un proceso iterativo para comprender un conjunto de datos antes de ajustar modelos o realizar inferencia. Popularizado por John Tukey, combina resúmenes numéricos, visualizaciones y conocimiento del fenómeno estudiado.

No es una colección de gráficos sin propósito: cada análisis debe responder una pregunta. El EDA permite descubrir errores, heterogeneidad, asociaciones, valores extremos, estructuras temporales y nuevas hipótesis.

| Etapa | Pregunta | Resultado |
|---|---|---|
| Comprensión | ¿Qué representa una fila? | Unidad de análisis y diccionario |
| Auditoría | ¿Qué datos son válidos? | Informe de calidad |
| Univariado | ¿Cómo se distribuye cada variable? | Frecuencias, cuantiles y gráficos |
| Bivariado | ¿Cómo se relacionan dos variables? | Asociaciones y comparaciones |
| Multivariado | ¿Cambian las asociaciones según otros factores? | Patrones por subgrupos |
| Temporal | ¿Existen tendencias y estacionalidad? | Series y autocorrelación |
| Comunicación | ¿Qué podemos concluir y qué no? | Informe reproducible |

El proceso no es lineal: una anomalía puede obligarnos a regresar al diccionario de datos o a revisar cómo se recogieron las mediciones.

### 1.1. Pregunta central

¿Qué características meteorológicas observadas hasta hoy están asociadas con la ocurrencia de lluvia mañana (`RainTomorrow`)?

Preguntas secundarias:

- ¿Cómo varían las precipitaciones entre localidades y estaciones del año?
- ¿Qué variables presentan valores faltantes sistemáticos?
- ¿Es diferente la humedad entre días previos a lluvia y días previos sin lluvia?
- ¿Qué relaciones pueden estar condicionadas por la localidad o la estación del año?

La unidad de observación es una localidad en una fecha. Las filas no necesariamente son independientes: días próximos pueden compartir condiciones meteorológicas y estaciones cercanas pueden experimentar el mismo fenómeno.

## 2. Preparación reproducible

Desde la raíz del proyecto, con el entorno virtual activado:

```bash
pip install pandas numpy matplotlib seaborn scipy jupyterlab pytest
pip freeze > requirements.txt
mkdir -p notebooks src tests results/figures results/tables
jupyter lab
```

Crear `notebooks/04_analisis_exploratorio.ipynb`. En su primera celda:

```python
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd().resolve()
if not (ROOT / 'data/raw/weatherAUS.csv').exists():
    ROOT = ROOT.parent
DATA = ROOT / 'data/raw/weatherAUS.csv'
if not DATA.is_file():
    raise FileNotFoundError(f'No se encontró {DATA}')
sys.path.insert(0, str(ROOT))
FIG = ROOT / 'results/figures'
TAB = ROOT / 'results/tables'
for folder in (FIG, TAB):
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style='whitegrid')
pd.set_option('display.max_columns', None)
raw = pd.read_csv(DATA)
df = raw.copy()
print(df.shape)
df.head()
```

El CSV no se incluye con este módulo. Los resultados reales se obtienen al ejecutar el notebook. Los ejemplos manuales de la guía son simulados.

## 3. Auditoría de calidad

### 3.1. Fechas, categorías y cobertura

```python
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
print(df['Date'].min(), df['Date'].max())
print('Fechas inválidas:', df['Date'].isna().sum())
print('Localidades:', df['Location'].nunique())
print(df['RainTomorrow'].value_counts(dropna=False))
print('Duplicados completos:', df.duplicated().sum())
print('Claves repetidas:', df.duplicated(['Location', 'Date']).sum())
```

No eliminar duplicados automáticamente: si dos registros comparten fecha y localidad, revisar si son idénticos o contradictorios. Para análisis temporal, resolver primero esas claves.

### 3.2. Datos faltantes

Para una variable $X_j$ con $N$ filas:

$$r_j=\frac{1}{N}\sum_{i=1}^{N} I(x_{ij}\text{ faltante}).$$

El porcentaje es $100r_j$. El denominador incluye todas las filas, no solo las válidas.

```python
missing = pd.DataFrame({'n_missing': df.isna().sum(),
                        'pct_missing': df.isna().mean()*100})
missing = missing.sort_values('pct_missing', ascending=False)
missing.to_csv(TAB / '04_missing.csv')
ax = missing['pct_missing'].sort_values().plot.barh(figsize=(8, 7))
ax.set(xlabel='Valores faltantes (%)', ylabel='Variable')
ax.figure.tight_layout()
ax.figure.savefig(FIG / '04_missing.png', dpi=160)
plt.show()
```

El porcentaje global puede ocultar estaciones sin instrumentos específicos:

```python
cols = ['Sunshine', 'Evaporation', 'Cloud9am', 'Humidity3pm']
by_location = df.groupby('Location')[cols].agg(lambda s: s.isna().mean()*100)
plt.figure(figsize=(8, 12))
sns.heatmap(by_location, cmap='viridis', vmin=0, vmax=100,
            cbar_kws={'label': '% faltantes'})
plt.tight_layout()
plt.show()
```

MCAR: ausencia independiente de datos observados y no observados; MAR: ausencia explicable condicionalmente por variables observadas; MNAR: persiste dependencia con valores no observados. Un gráfico puede sugerir patrones, pero no identificar por sí solo el mecanismo de ausencia.

### 3.3. Reglas de consistencia

```python
flags = pd.DataFrame(index=df.index)
flags['temp_order'] = df['MinTemp'] > df['MaxTemp']
flags['negative_rain'] = df['Rainfall'] < 0
for c in ['Humidity9am', 'Humidity3pm']:
    flags[c] = df[c].notna() & ~df[c].between(0, 100)
for c in ['Cloud9am', 'Cloud3pm']:
    flags[c] = df[c].notna() & ~df[c].between(0, 8)
print(flags.sum())
df.loc[flags.any(axis=1)].to_csv(TAB / '04_review_flags.csv', index=False)
```

Las octas fuera de 0–8 podrían representar códigos especiales; consultar el significado antes de convertirlos en faltantes. Una bandera no equivale a una decisión de eliminación. Los valores físicamente posibles pero extremos merecen revisión contextual.

## 4. Análisis univariado

### 4.1. Frecuencias categóricas

```python
counts = df['RainTomorrow'].value_counts(dropna=False)
print(counts)
print(df['RainTomorrow'].value_counts(normalize=True)*100)
sns.countplot(data=df, x='RainTomorrow', order=['No', 'Yes'])
plt.ylabel('Registros válidos')
plt.show()
```

Una frecuencia relativa debe indicar el denominador. Si existen faltantes, la proporción entre etiquetas conocidas difiere de la proporción respecto a todas las filas. Un desbalance de clases no justifica eliminar observaciones ni usar exactitud como única métrica de un modelo.

### 4.2. Histograma: frecuencia y densidad

Para intervalos $B_j$ de anchura $h_j$ y frecuencia $n_j$, la altura de densidad es:

$$d_j=\frac{n_j}{nh_j},\qquad \sum_j d_jh_j=1.$$

Ejemplo manual: valores [10, 12, 13, 18, 21, 23], intervalos [10,15), [15,20), [20,25]. Frecuencias 3, 1, 2; proporciones 0.5, 1/6, 1/3; densidades 0.1, 1/30, 1/15. El área de las barras, no su altura aislada, representa probabilidad relativa.

```python
x = np.array([10, 12, 13, 18, 21, 23])
counts, edges = np.histogram(x, bins=[10, 15, 20, 25])
density = counts / (len(x)*np.diff(edges))
assert np.isclose(np.sum(density*np.diff(edges)), 1)
print(counts, density)
```

En datos reales, comparar distintas resoluciones:

```python
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, bins in zip(axes, [10, 30, 80]):
    sns.histplot(data=df, x='MaxTemp', bins=bins, stat='density', ax=ax)
    ax.set_title(f'{bins} intervalos')
fig.tight_layout()
plt.show()
```

Regla de Freedman–Diaconis: $h=2IQR\,n^{-1/3}$. Es una heurística para equilibrar resolución y ruido, no una solución universal (si IQR=0, usar otra regla).

```python
plt.hist(df['MaxTemp'].dropna(), bins='fd', density=True)
plt.xlabel('Temperatura máxima (°C)')
plt.ylabel('Densidad')
plt.show()
```

### 4.3. Distribución empírica acumulada (ECDF)

$$\widehat F_n(t)=\frac{1}{n}\sum_{i=1}^n I(x_i\leq t).$$

Para [10, 12, 12, 20], $\widehat F_n(12)=3/4$. La ECDF no requiere elegir intervalos ni asumir una distribución teórica.

```python
x = df['MaxTemp'].dropna()
print('Proporción de registros con máxima <= 25 °C:', x.le(25).mean())
sns.ecdfplot(data=df, x='MaxTemp')
plt.ylabel('Proporción acumulada')
plt.show()
```

Una ECDF que crece más a la derecha indica valores generalmente mayores; si se cruzan curvas, no hay orden uniforme en todos los cuantiles.

### 4.4. Densidad por kernel (KDE)

$$\widehat f_h(x)=\frac{1}{nh}\sum_{i=1}^n K\left(\frac{x-x_i}{h}\right).$$

$K$ es el núcleo (por ejemplo gaussiano); $h$ es el ancho de banda. Un ancho pequeño genera curvas irregulares; uno grande suaviza y puede ocultar modos.

```python
sample = df['MaxTemp'].dropna().sample(n=min(5000, df['MaxTemp'].count()), random_state=42)
for bw in [.5, 1, 2]:
    sns.kdeplot(x=sample, bw_adjust=bw, label=f'bw_adjust={bw}')
plt.legend()
plt.show()
```

KDE no es ideal para una variable con masa en cero o categorías discretas. Puede asignar densidad fuera de límites físicos. No interpretar una curva suavizada como evidencia de normalidad.

### 4.5. Precipitación: separar ocurrencia e intensidad

La lluvia tiene un límite inferior de cero y puede presentar muchos registros exactamente iguales a cero. Conviene separar la ocurrencia de lluvia positiva y su intensidad condicional.

$$E[R]=P(R>0)E[R\mid R>0]$$

para $R\geq0$ y esperanza finita. Por ejemplo, [0, 0, 2, 6] tiene media 2; probabilidad empírica positiva 0.5 e intensidad media 4.

```python
rain = df['Rainfall'].dropna()
rain = rain[rain >= 0]
positive = rain[rain > 0]
print('Proporción positiva:', rain.gt(0).mean())
print('Media total:', rain.mean())
print('Media positiva:', positive.mean())
print('Mediana positiva:', positive.median())
sns.histplot(x=positive, bins=40, log_scale=True)
plt.xlabel('Precipitación positiva (mm, escala logarítmica)')
plt.show()
```

Una escala logarítmica modifica la representación de los intervalos. No aplicar log a cero sin definir y justificar una transformación. `RainToday` usa el umbral definido por la fuente, que no es necesariamente `Rainfall > 0`.

## 5. Análisis bivariado

### 5.1. Elegir el método según las variables

| Variables | Visualización | Resumen |
|---|---|---|
| Categórica × categórica | Barras apiladas, heatmap | Tabla de contingencia, proporciones condicionales |
| Numérica × categórica | Boxplot, violín, ECDF | Media, mediana, IQR por grupo |
| Numérica × numérica | Dispersión, hexbin | Covarianza, correlación |
| Temporal × numérica | Serie de tiempo | Agregados, tendencias y autocorrelación |

### 5.2. Dos categóricas: tablas de contingencia

Ejemplo simulado:

| RainToday | Mañana No | Mañana Yes | Total |
|---|---:|---:|---:|
| No | 72 | 8 | 80 |
| Yes | 8 | 12 | 20 |
| Total | 80 | 20 | 100 |

$P(Y=1\mid X=0)=8/80=0.10$ y $P(Y=1\mid X=1)=12/20=0.60$. La diferencia descriptiva de riesgos es 0.50 (50 puntos porcentuales). La razón de riesgos es 6. Esto no demuestra causalidad.

```python
pair = df[['RainToday', 'RainTomorrow']].dropna()
pair = pair[pair['RainToday'].isin(['No','Yes']) & pair['RainTomorrow'].isin(['No','Yes'])]
tab = pd.crosstab(pair['RainToday'], pair['RainTomorrow']).reindex(index=['No','Yes'], columns=['No','Yes'], fill_value=0)
probs = tab.div(tab.sum(axis=1).replace(0, np.nan), axis=0)
print(tab)
print(probs)
sns.heatmap(probs, annot=True, fmt='.1%', vmin=0, vmax=1, cmap='Blues')
plt.show()
```

La normalización por filas estima la distribución de mañana condicionada por hoy. Normalizar por columnas responde una pregunta diferente.

### 5.3. Numérica × categórica

```python
from scipy.stats import median_abs_deviation
summary = df.groupby('RainTomorrow')['Humidity3pm'].agg(
    n='count', mean='mean', median='median', std='std',
    q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75),
    mad=lambda x: median_abs_deviation(x, nan_policy='omit'))
summary['iqr'] = summary['q3'] - summary['q1']
print(summary)
summary.to_csv(TAB / '04_humidity_by_rain.csv')
sns.boxplot(data=df, x='RainTomorrow', y='Humidity3pm', order=['No','Yes'])
plt.show()
```

Un boxplot muestra mediana, cuartiles y bigotes hasta los valores observados dentro de las cercas de Tukey. Los puntos exteriores no son necesariamente errores. Un gráfico de violín añade una densidad estimada; con humedad, usar `cut=0` para limitar la extensión gráfica:

```python
sns.violinplot(data=df, x='RainTomorrow', y='Humidity3pm', order=['No','Yes'], cut=0)
plt.show()
sns.ecdfplot(data=df, x='Humidity3pm', hue='RainTomorrow')
plt.show()
```

Reportar tamaño válido, diferencia de medianas y superposición. La significancia estadística y el tamaño del efecto requieren análisis adicionales.

### 5.4. Numérica × numérica: dispersión y correlación

La covarianza muestral:

$$s_{xy}=\frac{1}{n-1}\sum_i(x_i-\bar x)(y_i-\bar y).$$

La correlación de Pearson:

$$r=\frac{s_{xy}}{s_xs_y}.$$

Mide asociación lineal, oscila entre -1 y 1 y no está definida cuando una variable es constante. Spearman aplica Pearson a los rangos (promediando empates) y mide asociación monotónica.

Ejemplo: $x=[1,2,3]$, $y=[2,4,6]$. Las medias son 2 y 4; covarianza 2, desviaciones estándar 1 y 2; $r=1$.

```python
pair = df[['MaxTemp','Humidity3pm']].dropna()
print('n pares:', len(pair))
print(pair.corr(method='pearson'))
print(pair.corr(method='spearman'))
plot = pair.sample(min(len(pair), 3000), random_state=42)
sns.scatterplot(data=plot, x='MaxTemp', y='Humidity3pm', alpha=.3)
plt.show()
plt.hexbin(pair['MaxTemp'], pair['Humidity3pm'], gridsize=40, mincnt=1, bins='log')
plt.colorbar(label='Conteo (escala logarítmica)')
plt.xlabel('MaxTemp (°C)')
plt.ylabel('Humidity3pm (%)')
plt.show()
```

El hexbin usa todos los pares y agrega puntos en celdas hexagonales, evitando saturación visual. El muestreo del scatter es solo para visualizar; no sustituye los datos completos para calcular asociaciones.

## 6. Análisis multivariado

### 6.1. Matriz de correlación y tamaños de muestra

```python
num = df.select_dtypes(include='number')
corr = num.corr(method='pearson', min_periods=30)
valid = num.notna().astype('int64')
n_pairs = valid.T @ valid
mask = np.triu(np.ones(corr.shape, dtype=bool), k=1)
plt.figure(figsize=(12, 10))
sns.heatmap(corr, mask=mask, cmap='coolwarm', center=0, vmin=-1, vmax=1,
            annot=True, fmt='.2f', annot_kws={'size': 8})
plt.tight_layout()
plt.show()
corr.to_csv(TAB / '04_correlation.csv')
n_pairs.to_csv(TAB / '04_correlation_n.csv')
```

Cada correlación se calcula con pares completos, que pueden ser diferentes. La matriz resultante incluso puede no ser semidefinida positiva. Correlaciones altas entre `MaxTemp` y `Temp3pm` podrían anticipar redundancia; no constituyen por sí solas una evaluación de multicolinealidad. Esto se desarrollará en el módulo 10.

### 6.2. Facetas: controlar visualmente una tercera variable

```python
locations = df['Location'].value_counts().head(4).index
subset = df[df['Location'].isin(locations)].dropna(subset=['MaxTemp','Humidity3pm','RainTomorrow'])
plot = subset.sample(min(len(subset), 5000), random_state=42)
sns.relplot(data=plot, x='MaxTemp', y='Humidity3pm', hue='RainTomorrow',
            col='Location', col_wrap=2, alpha=.35, height=3.3)
plt.show()
```

Mantener escalas comparables. Las cuatro localidades se eligen por cobertura de registros, no porque representen a toda Australia.

### 6.3. Paradoja de Simpson

Ejemplo simulado de probabilidad de lluvia mañana según humedad alta/baja:

| Localidad | Humedad alta: lluvia / total | Humedad baja: lluvia / total |
|---|---:|---:|
| Seca | 18/90 = 20% | 1/10 = 10% |
| Húmeda | 9/10 = 90% | 72/90 = 80% |
| Total | 27/100 = 27% | 73/100 = 73% |

La humedad alta se asocia positivamente con lluvia dentro de cada localidad, pero la relación agregada se invierte por la composición de los grupos.

```python
work = df.dropna(subset=['Humidity3pm','RainTomorrow','Location']).copy()
work = work[work['RainTomorrow'].isin(['No','Yes'])]
work['high_humidity'] = work['Humidity3pm'].ge(70)
work['rain_next'] = work['RainTomorrow'].eq('Yes').astype(int)
print(work.groupby('high_humidity')['rain_next'].agg(['size','mean']))
print(work.groupby(['Location','high_humidity'])['rain_next'].agg(['size','mean']))
```

El umbral 70% es didáctico, no un umbral óptimo ni una recomendación meteorológica. No presupongas que existe una inversión real: compruébalo. La estratificación ayuda a detectar confusión, pero no elimina todos los sesgos.

## 7. Estructura temporal y estacionalidad

### 7.1. Estaciones del hemisferio sur

Verano: diciembre–febrero; otoño: marzo–mayo; invierno: junio–agosto; primavera: septiembre–noviembre. Son estaciones meteorológicas convencionales, no necesariamente regímenes climáticos equivalentes en todas las localidades australianas.

```python
df['Month'] = df['Date'].dt.month
season_map = {12:'Verano',1:'Verano',2:'Verano',3:'Otoño',4:'Otoño',5:'Otoño',
              6:'Invierno',7:'Invierno',8:'Invierno',9:'Primavera',10:'Primavera',11:'Primavera'}
df['Season'] = pd.Categorical(df['Month'].map(season_map),
                             categories=['Verano','Otoño','Invierno','Primavera'], ordered=True)
monthly = df.groupby('Month')['MaxTemp'].agg(n='count', mean='mean', median='median')
print(monthly)
monthly['mean'].plot(marker='o', xticks=range(1,13), ylabel='Máxima media (°C)')
plt.show()
```

El promedio global pondera implícitamente las localidades con más registros. Si la pregunta exige ponderación igual por estación, calcular primero los promedios localidad-mes y luego promediarlos; reportar cobertura.

### 7.2. Serie diaria y media móvil

```python
station = df.loc[df['Location'].eq('Sydney') & df['Date'].notna()].sort_values('Date')
if station['Date'].duplicated().any():
    raise ValueError('Resolver fechas duplicadas antes de continuar')
s = station.set_index('Date')['MaxTemp'].asfreq('D')
rolling = s.rolling('30D', min_periods=20).mean()
ax = s.plot(alpha=.25, figsize=(12,4), label='Diaria')
rolling.plot(ax=ax, label='Media móvil 30 días')
ax.legend()
ax.set_ylabel('Temperatura (°C)')
plt.show()
```

Una media móvil suaviza fluctuaciones; no garantiza una tendencia climática de largo plazo. Usar ventanas retrospectivas, no centradas, si la variable se utilizará en una predicción futura.

### 7.3. Autocorrelación

La autocorrelación de rezago $k$ evalúa asociación entre valores separados por $k$ períodos. Aquí calculamos Pearson entre pares diarios válidos $X_t$ y $X_{t-k}$.

```python
lags = range(1, 31)
acf = pd.Series({k:s.autocorr(lag=k) for k in lags})
acf.plot.bar(figsize=(10,4))
plt.ylabel('Correlación por rezago')
plt.xlabel('Rezago (días)')
plt.show()
```

`asfreq('D')` conserva los días ausentes como NaN; eliminar antes los faltantes comprimiría el calendario y convertiría el rezago en número de registros, no de días. La estacionalidad y tendencias pueden producir autocorrelación aparente. No interpretar barras como pruebas de significancia.

## 8. Extremos y gráficos diagnósticos

### 8.1. Cercas de Tukey por localidad

$$L=Q_1-1.5IQR,\qquad U=Q_3+1.5IQR.$$

```python
g = df.groupby('Location')['MaxTemp']
q1 = g.transform('quantile', q=.25)
q3 = g.transform('quantile', q=.75)
iqr = q3-q1
flag = (df['MaxTemp'] < q1-1.5*iqr) | (df['MaxTemp'] > q3+1.5*iqr)
print(df.loc[flag, ['Date','Location','MaxTemp']].head(20))
```

El clima puede variar por estación del año; incluso los límites por localidad pueden ser insuficientes. No eliminar olas de calor reales. Si IQR=0 o el grupo es pequeño, la regla puede ser poco informativa. En precipitación con muchos ceros puede señalar muchos eventos ordinarios.

### 8.2. Gráfico Q–Q normal

Compara cuantiles observados con cuantiles de una normal teórica. Si los puntos se alinean aproximadamente, la normal puede ser una descripción razonable; curvatura indica diferencias de forma, especialmente en colas.

```python
from scipy import stats
x = df.loc[df['Location'].eq('Sydney'), 'MaxTemp'].dropna()
fig, ax = plt.subplots(figsize=(5,5))
stats.probplot(x, dist='norm', plot=ax)
plt.show()
```

No es necesario que todas las variables sean normales. En regresión clásica, ciertos supuestos se refieren a errores condicionales, no a cada predictor. No transformar variables solo para hacer que una figura parezca normal.

## 9. Riesgos metodológicos antes de modelar

- Fuga de información: cualquier predictor debe estar disponible al momento real de emitir el pronóstico. `RainTomorrow` nunca es predictor del mismo día.
- Si se pronostica a las 9 am, no usar mediciones de las 15 h ni máximas diarias todavía desconocidas. Consultar las ventanas temporales exactas de `Rainfall` y `RainToday`.
- División temporal: entrenar con fechas anteriores y evaluar con fechas posteriores. Si interesa generalizar a estaciones nuevas, reservar localidades completas adicionalmente.
- Imputación, escalado y selección de variables deben ajustarse solo con el conjunto de entrenamiento.
- Explorar muchas asociaciones aumenta la posibilidad de hallazgos casuales. Reservar datos para confirmación; no afirmar causalidad ni significancia a partir de gráficos.
- Los promedios por fila no estiman automáticamente el clima de toda Australia. La cobertura espacial y temporal es desigual.

## 10. Código reutilizable: `src/eda.py`

Crear el archivo siguiente. Las funciones no modifican los DataFrames originales y explicitan denominadores y pares válidos.

```python
import numpy as np
import pandas as pd


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({'n_missing': df.isna().sum(),
                         'pct_missing': df.isna().mean()*100}).sort_values(
                             'pct_missing', ascending=False)


def empirical_cdf(values):
    """Devuelve valores únicos y proporción acumulada, excluyendo NaN."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Se requieren valores finitos no vacíos')
    unique, counts = np.unique(x, return_counts=True)
    return unique, counts.cumsum()/len(x)


def conditional_table(df, row, col):
    """Conteos y probabilidades por fila, usando pares completos."""
    pair = df[[row, col]].dropna()
    counts = pd.crosstab(pair[row], pair[col])
    probs = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
    return counts, probs


def correlation_with_counts(df, method='pearson', min_periods=3):
    num = df.select_dtypes(include='number')
    num = num.replace([np.inf, -np.inf], np.nan)
    valid = num.notna().astype('int64')
    return num.corr(method=method, min_periods=min_periods), valid.T @ valid


def tukey_flags(values, factor=1.5):
    """Marca extremos; mantiene NaN como no evaluado (pd.NA)."""
    if factor < 0:
        raise ValueError('factor debe ser no negativo')
    x = pd.Series(values, dtype=float)
    q1, q3 = x.quantile([.25, .75])
    iqr = q3-q1
    flags = ((x < q1-factor*iqr) | (x > q3+factor*iqr)).astype('boolean')
    return flags.mask(x.isna())
```

Uso en el notebook:

```python
from src.eda import (missing_summary, empirical_cdf, conditional_table,
                     correlation_with_counts, tukey_flags)
print(missing_summary(df).head())
x, f = empirical_cdf(df['MaxTemp'].to_numpy())
plt.step(x, f, where='post')
plt.show()
counts, probs = conditional_table(df, 'RainToday', 'RainTomorrow')
corr, n_pairs = correlation_with_counts(raw)
```

## 11. Pruebas unitarias: `tests/test_eda.py`

```python
import numpy as np
import pandas as pd
import pytest
from src.eda import (missing_summary, empirical_cdf, conditional_table,
                     correlation_with_counts, tukey_flags)


def test_missing():
    r = missing_summary(pd.DataFrame({'a':[1,None], 'b':[1,2]}))
    assert r.loc['a','pct_missing'] == 50
    assert r.loc['b','n_missing'] == 0


def test_ecdf_ties():
    x, f = empirical_cdf([10,12,12,20,np.nan])
    np.testing.assert_array_equal(x, [10,12,20])
    np.testing.assert_allclose(f, [.25,.75,1])


def test_ecdf_empty():
    with pytest.raises(ValueError):
        empirical_cdf([np.nan])


def test_conditional():
    d = pd.DataFrame({'x':['A','A','B','B'], 'y':['Y','N','Y',None]})
    counts, probs = conditional_table(d,'x','y')
    assert counts.to_numpy().sum() == 3
    assert probs.loc['A','Y'] == .5
    assert probs.loc['B','Y'] == 1


def test_corr_counts():
    d = pd.DataFrame({'a':[1,2,3,None], 'b':[2,4,6,8]})
    r,n = correlation_with_counts(d)
    assert n.loc['a','b'] == 3
    assert n.loc['b','b'] == 4
    assert np.isclose(r.loc['a','b'], 1)


def test_tukey():
    flags = tukey_flags([1,2,3,4,100,np.nan])
    assert bool(flags.iloc[4])
    assert not bool(flags.iloc[0])
    assert pd.isna(flags.iloc[5])
```

Desde la raíz:

```bash
python -m pytest tests/test_eda.py -q
```

## 12. Informe reproducible

Un informe EDA debe contener fuente, unidad de observación, período, número de registros, criterios de inclusión, auditoría, principales gráficos, interpretación y limitaciones. No basta adjuntar figuras.

```python
import hashlib
import platform
import json
from importlib.metadata import version
metadata = {
    'source': str(DATA.relative_to(ROOT)),
    'sha256': hashlib.sha256(DATA.read_bytes()).hexdigest(),
    'rows': len(raw), 'columns': len(raw.columns),
    'python': platform.python_version(),
    'packages': {p:version(p) for p in ['pandas','numpy','matplotlib','seaborn','scipy']},
    'seed': 42,
}
(TAB / '04_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
```

Para guardar cualquier figura, usar `fig.savefig(...)` antes de `plt.show()`. No sobrescribir el CSV original. Registrar decisiones de limpieza y mantener código y documentación bajo Git.

### Plantilla de interpretación

**Pregunta:** ¿cómo cambia la humedad a las 15 h según la lluvia al día siguiente?  
**Método:** comparar medianas, IQR, ECDF y tamaños válidos por grupo.  
**Resultado:** completar con los valores calculados y adjuntar figura.  
**Interpretación:** describir dirección, magnitud y superposición, sin concluir causalidad.  
**Limitaciones:** faltantes, dependencia temporal, diferencias entre localidades y disponibilidad temporal de los predictores.  
**Siguiente paso:** evaluar la asociación dentro de localidades y estaciones del año, reservando datos para confirmación.

## 13. Ejercicios prácticos

1. Calcula manualmente la ECDF de [0,0,2,4,10] en 0, 3 y 10.
2. Construye un histograma de densidad de esos datos con intervalos [0,5) y [5,10]. Verifica el área.
3. Identifica las cinco variables con mayor porcentaje de valores faltantes y las localidades con peor cobertura de `Sunshine`.
4. Compara la distribución de `Rainfall` completa y positiva mediante ECDF; explica el salto en cero.
5. Calcula $P(\text{RainTomorrow=Yes}\mid\text{RainToday=Yes})$ y la probabilidad condicionada por No; informa denominadores.
6. Compara mediana e IQR de `Humidity3pm` por clase de `RainTomorrow` y localidad.
7. Calcula Pearson y Spearman entre `MaxTemp` y `Humidity3pm`; explica por qué pueden diferir.
8. Encuentra los cinco pares de variables con mayor correlación absoluta, sin repetir pares ni incluir diagonal; reporta n.
9. Compara temperaturas máximas mensuales de Sydney y Darwin en un gráfico.
10. Calcula autocorrelación de rezagos 1 y 7 días para Sydney; explica por qué no es evidencia de causalidad.
11. Identifica extremos de `MaxTemp` por localidad y estación del año; revisa cinco registros sin eliminarlos.
12. Redacta un informe de una página con tres hallazgos respaldados por cifras y dos limitaciones metodológicas.

## 14. Soluciones y orientaciones

### 1–2. ECDF y densidad

$F(0)=2/5=0.4$, $F(3)=3/5=0.6$, $F(10)=1$. Conteos 4 y 1, densidades 0.16 y 0.04; área $5(0.16+0.04)=1$.

### 3–5. Faltantes, lluvia y probabilidad condicional

```python
print(missing_summary(df).head(5))
print(df.groupby('Location')['Sunshine'].agg(lambda s:s.isna().mean()).nlargest(5))
for label, vals in [('Toda',rain),('Positiva',positive)]:
    sns.ecdfplot(x=vals, label=label)
plt.legend()
plt.show()
counts, probs = conditional_table(df, 'RainToday','RainTomorrow')
print(counts.sum(axis=1))
print(probs['Yes'])
```

El salto en cero equivale a la proporción sin precipitación entre los registros válidos no negativos. La ECDF positiva tiene otro denominador.

### 6–8. Comparación por grupos y correlaciones

```python
print(df.groupby(['Location','RainTomorrow'])['Humidity3pm'].agg(
    n='count', median='median', iqr=lambda x:x.quantile(.75)-x.quantile(.25)))
for method in ['pearson','spearman']:
    print(df[['MaxTemp','Humidity3pm']].corr(method=method))
r,n = correlation_with_counts(raw, min_periods=30)
upper = r.where(np.triu(np.ones(r.shape,dtype=bool),k=1)).stack()
for (a,b), value in upper.abs().nlargest(5).items():
    print(a,b,r.loc[a,b],n.loc[a,b])
```

Spearman puede reflejar mejor una relación monotónica no lineal; Pearson es sensible a extremos. No interpretar automáticamente una diferencia entre ambos como evidencia de no linealidad.

### 9–11. Series y extremos

```python
m = df[df['Location'].isin(['Sydney','Darwin'])].groupby(['Month','Location'])['MaxTemp'].mean().unstack()
m.plot(marker='o', xticks=range(1,13))
plt.ylabel('Máxima media (°C)')
plt.show()
print(s.autocorr(1), s.autocorr(7))
g = df.groupby(['Location','Season'], observed=True)['MaxTemp']
q1 = g.transform('quantile', q=.25)
q3 = g.transform('quantile', q=.75)
flag = (g.transform('count') >= 30) & (q3 > q1) & ((df['MaxTemp'] < q1-1.5*(q3-q1)) | (df['MaxTemp'] > q3+1.5*(q3-q1)))
print(df.loc[flag,['Date','Location','Season','MaxTemp']].head())
```

La autocorrelación puede reflejar persistencia meteorológica o ciclos compartidos. Los límites por grupo son exploratorios; el mínimo 30 es un criterio didáctico, no universal.

### 12. Informe

Usar la plantilla de la sección 12. No inventar cifras ni concluir que las asociaciones son significativas. Distinguir resultados de hipótesis y documentar el denominador de cada estimación.

## 15. Lista de verificación

- [ ] Distingo EDA de inferencia confirmatoria.
- [ ] Verifiqué la estructura y la calidad de las observaciones.
- [ ] Comprendo histograma, densidad, KDE y ECDF.
- [ ] Sé elegir gráficos según los tipos de variables.
- [ ] Calculo e interpreto probabilidades condicionales descriptivas.
- [ ] Comparo Pearson y Spearman y reviso tamaños de muestra.
- [ ] Comprendo la paradoja de Simpson y la confusión.
- [ ] Analizo estacionalidad y autocorrelación sin comprimir el calendario.
- [ ] Reconozco riesgos de fuga de información.
- [ ] Ejecuté las pruebas y generé un informe reproducible.

## 16. Referencias

- [NIST — Exploratory Data Analysis](https://www.itl.nist.gov/div898/handbook/eda/eda.htm)
- [Python for Data Analysis](https://wesmckinney.com/book/)
- [Pandas — User Guide](https://pandas.pydata.org/docs/user_guide/index.html)
- [Seaborn — Tutorial](https://seaborn.pydata.org/tutorial.html)
- [OpenIntro Statistics](https://www.openintro.org/book/os/)

## Próximo módulo

Módulo 5 — Fundamentos de probabilidad: experimentos aleatorios, espacio muestral, eventos, axiomas, probabilidad condicional, independencia, probabilidad total y teorema de Bayes. Usaremos la ocurrencia de lluvia como ejemplo recurrente.
