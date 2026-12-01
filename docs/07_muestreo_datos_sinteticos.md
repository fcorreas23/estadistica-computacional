# Estadística computacional para ciencia de datos

## Módulo 7 — Muestreo y generación de datos sintéticos

**Nivel:** universitario / magíster.  
**Dataset:** [Rain in Australia — Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), `weatherAUS.csv`.  
**Requisitos:** módulos 1–6, NumPy, Pandas, SciPy, Matplotlib y pytest.

> Objetivo: comprender cómo el diseño de muestreo condiciona las conclusiones estadísticas, cuantificar la incertidumbre muestral y generar datos sintéticos reproducibles que preserven propiedades relevantes de los datos originales.

## 1. Población, muestra y estimando

La población objetivo es el conjunto sobre el cual deseamos concluir. El marco muestral es el conjunto accesible desde el cual seleccionamos unidades. Una muestra es un subconjunto (o una secuencia de extracciones con reemplazo) obtenido mediante un diseño. El estimando es la cantidad que queremos conocer; el estimador es la regla que usamos para calcularla y la estimación es su resultado numérico.

| Concepto | Ejemplo meteorológico |
|---|---|
| Población objetivo | Días de todas las estaciones de interés durante un período definido |
| Marco muestral | Registros disponibles de esas estaciones |
| Unidad de observación | Localidad y fecha |
| Estimando | Proporción de registros con lluvia mañana |
| Estimador | Proporción de Yes entre observaciones seleccionadas |
| Estimación | Por ejemplo, 0.23 en una muestra simulada |

El CSV no representa necesariamente todos los días ni todas las estaciones de Australia. Una media de sus filas pondera más a las localidades con mayor cantidad de registros. Una media de medias por localidad asigna igual peso a cada localidad. Ambos estimandos son válidos, pero responden preguntas diferentes.

Si tratamos el CSV completo como población finita de referencia, podemos conocer sus parámetros y evaluar experimentalmente nuestros estimadores. Esto no convierte al CSV en una población representativa de todo el clima australiano.

## 2. Representatividad, sesgo y precisión

Una muestra representativa reproduce las características relevantes para el objetivo del estudio. No basta con tener muchos registros: una muestra enorme de una sola estación puede ofrecer estimaciones precisas de esa estación, pero sesgadas para un objetivo nacional.

Para un estimador $\hat\theta$:

$$\operatorname{Bias}(\hat\theta)=E[\hat\theta]-\theta.$$

$$\operatorname{MSE}(\hat\theta)=E[(\hat\theta-\theta)^2]=\operatorname{Var}(\hat\theta)+\operatorname{Bias}(\hat\theta)^2.$$

La identidad se obtiene escribiendo $\hat\theta-\theta=(\hat\theta-E[\hat\theta])+(E[\hat\theta]-\theta)$, elevando al cuadrado y tomando esperanza. El término cruzado desaparece.

Ejemplo: si la proporción verdadera es 0.25, un estimador con esperanza 0.30 y varianza 0.001 tiene sesgo 0.05 y MSE = 0.0035. Incrementar n puede reducir la varianza sin eliminar ese sesgo.

Fuentes de sesgo: cobertura incompleta, selección por conveniencia, registros faltantes relacionados con el fenómeno, supervivencia y mediciones sistemáticamente incorrectas. El error de muestreo es la fluctuación aleatoria entre muestras; no es lo mismo que un sesgo sistemático.

## 3. Diseños de muestreo

| Diseño | Procedimiento | Ventaja | Riesgo |
|---|---|---|---|
| Aleatorio simple (MAS) | Seleccionar n unidades al azar | Inferencia sencilla | Grupos pequeños pueden quedar subrepresentados |
| Estratificado | Seleccionar unidades dentro de cada estrato | Garantiza cobertura y puede reducir varianza | Requiere ponderaciones si la asignación no es proporcional |
| Sistemático | Inicio aleatorio y selección cada k unidades | Fácil de implementar | Periodicidad alineada con k |
| Conglomerados | Seleccionar grupos completos al azar | Menor costo de recolección | Dependencia intragrupo |
| Multietápico | Seleccionar grupos y luego unidades dentro de ellos | Flexibilidad | Diseño y estimación más complejos |
| Conveniencia | Seleccionar unidades accesibles | Rapidez | Probabilidades de inclusión desconocidas |
| Cuotas | Completar cantidades por grupos sin selección aleatoria | Control de composición | Sesgo dentro de cada cuota |

En un diseño probabilístico cada unidad del marco tiene una probabilidad de inclusión conocida y positiva. En uno no probabilístico esto no está garantizado. La selección aleatoria no corrige defectos del marco muestral.

## 4. Muestreo aleatorio simple con y sin reemplazo

Con reemplazo una misma unidad puede aparecer varias veces. Sin reemplazo cada unidad seleccionada aparece como máximo una vez.

Para N unidades y n extracciones independientes uniformes con reemplazo, existen $N^n$ secuencias equiprobables. Sin reemplazo existen $\binom{N}{n}$ subconjuntos equiprobables si no importa el orden.

La probabilidad de inclusión de una unidad en un MAS sin reemplazo es $n/N$. Con reemplazo, la probabilidad de aparecer al menos una vez es $1-(1-1/N)^n$.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
x = np.array([10, 20, 30, 40, 50])
print(rng.choice(x, size=3, replace=False))
print(rng.choice(x, size=8, replace=True))
```

### 4.1. Esperanza y varianza de la media

Para variables independientes e idénticamente distribuidas, con media $\mu$ y varianza finita $\sigma^2$:

$$E[\bar X]=\mu,\qquad \operatorname{Var}(\bar X)=\frac{\sigma^2}{n}.$$

La demostración usa la linealidad de la esperanza y la suma de varianzas de variables independientes. El error estándar es $\sigma/\sqrt n$. Si duplicamos n, el error estándar se multiplica por $1/\sqrt 2$; para reducirlo a la mitad necesitamos cuadruplicar n.

### 4.2. Corrección por población finita

Definimos $S^2=\sum_{i=1}^N(x_i-\mu)^2/(N-1)$. En MAS sin reemplazo:

$$\operatorname{Var}(\bar X)=\left(1-\frac nN\right)\frac{S^2}{n}.$$

El factor $\sqrt{1-n/N}$ corrige el error estándar. Cuando n=N, la media se conoce exactamente y la varianza de muestreo es cero.

Ejemplo manual: población [10,20,30,40,50], N=5, media 30, $S^2=250$. Para n=2, varianza de la media = 75 y error estándar = 8.6603. Las diez muestras posibles permiten comprobarlo:

```python
from itertools import combinations
means = np.array([np.mean(s) for s in combinations(x, 2)])
print(means.mean(), means.var(ddof=0))  # 30, 75
```

Se usa ddof=0 para las diez medias porque enumeramos toda su distribución muestral.

## 5. Muestreo estratificado y ponderaciones

Dividimos el marco en H estratos mutuamente excluyentes y exhaustivos, por ejemplo localidades. Sean $N_h$ y $n_h$ sus tamaños poblacional y muestral, y $W_h=N_h/N$.

$$\hat\mu_{st}=\sum_{h=1}^H W_h\bar x_h.$$

Con MAS independiente sin reemplazo dentro de cada estrato:

$$\operatorname{Var}(\hat\mu_{st})=\sum_h W_h^2(1-n_h/N_h)S_h^2/n_h.$$

Asignación proporcional: $n_h\approx nN_h/N$. Asignación uniforme: tamaños similares para cada estrato. Asignación de Neyman con costos iguales: $n_h\propto N_h S_h$. Esta última concentra esfuerzo donde hay más unidades y más variabilidad; requiere información previa sobre $S_h$.

Ejemplo manual: una localidad tiene 900 registros y media 20; otra tiene 100 y media 30. Seleccionamos 50 de cada una. La media sin ponderar sería 25; si las medias muestrales coinciden con las poblacionales, la media por registro correcta es $0.9(20)+0.1(30)=21$. La media 25 sí es apropiada si el objetivo es dar igual peso a las localidades.

El peso de expansión de cada fila en el estrato es $N_h/n_h$. Con asignación desproporcionada, ignorarlo altera el estimando. Para estimar varianza dentro de un estrato no censado se requieren al menos dos observaciones.

## 6. Muestreo sistemático y por conglomerados

Si N=1000 y n=100, podemos elegir un inicio uniforme entre 0 y 9 y tomar cada décimo registro. El ejemplo supone N divisible por n. Si la tabla está ordenada por un ciclo de longitud diez, el diseño podría seleccionar siempre la misma fase.

```python
start = rng.integers(0, 10)
indices = np.arange(start, 1000, 10)
assert len(indices) == 100
```

En muestreo por conglomerados, seleccionamos estaciones completas o grupos de fechas. Las observaciones dentro de un conglomerado suelen estar correlacionadas. Bajo un modelo aproximado de conglomerados de igual tamaño m y correlación intraclase rho:

$$DEFF\approx 1+(m-1)\rho,\qquad n_{efectivo}\approx n/DEFF.$$

Con 20 grupos de 10 registros y rho=0.2, DEFF=2.8 y el tamaño efectivo aproximado es 71.4, no 200. Esta aproximación no es una fórmula universal para series temporales. En diseños con conglomerados desiguales hay que distinguir medias por conglomerado de medias por registro y emplear estimadores adecuados al diseño.

## 7. Distribuciones muestrales y simulación

Una distribución muestral describe cómo varía un estadístico al repetir el mismo diseño de selección. No es la distribución de las observaciones originales. El teorema central del límite del módulo 6 permite aproximar la distribución de la media bajo condiciones apropiadas; no elimina sesgos ni dependencia.

```python
import matplotlib.pyplot as plt
rng = np.random.default_rng(42)
pop = rng.exponential(scale=5, size=10000)
fig, ax = plt.subplots()
for n in [10, 30, 100]:
    means = np.array([rng.choice(pop, n, replace=True).mean()
                      for _ in range(3000)])
    print(n, means.mean(), means.std(ddof=1))
    ax.hist(means, bins=40, density=True, histtype="step", label=f"n={n}")
ax.axvline(pop.mean(), linestyle="--", label="Media del marco")
ax.set(xlabel="Media muestral", ylabel="Densidad")
ax.legend()
plt.show()
```

Compare la desviación observada de las medias con `pop.std(ddof=0)/np.sqrt(n)`. Se usa ddof=0 porque el vector pop es la población empírica de la que extraemos con reemplazo.

## 8. Tamaño de muestra y margen de error

Para estimar una media con margen de error absoluto e, bajo aproximación normal y muestreo independiente:

$$n_0=\left(\frac{z_{1-\alpha/2}\sigma}{e}\right)^2.$$

Para una proporción:

$$n_0=\frac{z_{1-\alpha/2}^2p(1-p)}{e^2}.$$

Si p es desconocida, 0.5 maximiza p(1-p). En una población finita con MAS sin reemplazo, para la fórmula convencional de proporciones:

$$n=\frac{Nn_0}{N+n_0-1}.$$

Redondeamos hacia arriba al final. Para 95%, p=0.5 y e=0.05 obtenemos aproximadamente 385 observaciones; con N=1000, 278. No confundir 5 puntos porcentuales con un error relativo del 5%. Estas fórmulas son aproximaciones de planificación, no garantías de cobertura; eventos raros, dependencia, no respuesta y diseños complejos requieren ajustes. Si esperamos respuesta del 80%, una meta de 385 respuestas exige contactar aproximadamente 482 unidades bajo un supuesto simple de tasa de respuesta.

```python
from scipy import stats
import math
z = stats.norm.ppf(.975)
n0 = z**2 * .5 * .5 / .05**2
print(math.ceil(n0), math.ceil(1000*n0/(1000+n0-1)))
```

## 9. Laboratorio: preparar el marco meteorológico

Ejecutar desde `notebooks/`, con el CSV original en `data/raw/`. No sobrescribir los datos originales.

```python
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

raw = pd.read_csv(Path('../data/raw/weatherAUS.csv'), parse_dates=['Date'])
assert not raw.duplicated(['Location', 'Date']).any(), 'Revisar claves repetidas'
frame = raw.dropna(subset=['Date', 'Location', 'MaxTemp', 'RainTomorrow']).copy()
frame = frame.loc[frame.RainTomorrow.isin(['Yes', 'No'])].copy()
frame['RainBinary'] = frame.RainTomorrow.eq('Yes').astype(int)
frame['Month'] = frame.Date.dt.month
print(len(raw), len(frame), frame.Location.nunique())
print(frame[['MaxTemp', 'RainBinary']].mean())
```

El marco está restringido a registros válidos de las variables analizadas. Las conclusiones se refieren a ese subconjunto; si los faltantes son informativos, puede existir sesgo de cobertura. La media de RainBinary estima la proporción de registros con lluvia mañana, no la probabilidad de lluvia en una localidad elegida uniformemente ni un pronóstico futuro calibrado.

### 9.1. MAS y conveniencia

```python
simple = frame.sample(n=1000, random_state=42)
location = frame.Location.value_counts().idxmax()
convenience = frame.loc[frame.Location.eq(location)].head(1000)
print(pd.DataFrame({'Marco': frame[['MaxTemp','RainBinary']].mean(),
                    'MAS': simple[['MaxTemp','RainBinary']].mean(),
                    'Conveniencia': convenience[['MaxTemp','RainBinary']].mean()}))
```

### 9.2. Estratificación por localidad

```python
sizes = frame.groupby('Location').size()
# Hasta 30 registros por localidad; estratos pequeños quedan censados.
parts = [g.sample(n=min(30,len(g)), random_state=42+i)
         for i, (_,g) in enumerate(frame.groupby('Location', sort=True))]
strat = pd.concat(parts)
counts = strat.groupby('Location').size()
strat = strat.assign(weight=strat.Location.map(sizes/counts).astype(float))
print(strat.MaxTemp.mean())
print(np.average(strat.MaxTemp, weights=strat.weight))
```

Compare la composición de localidades mediante `value_counts(normalize=True)`. La semilla cambia entre estratos para evitar reutilizar la misma secuencia pseudoaleatoria en todos ellos.

### 9.3. Comparar sesgo empírico y RMSE

```python
rng = np.random.default_rng(42)
values = frame.MaxTemp.to_numpy()
truth = values.mean()
rows = []
for n in [100, 500, 1000]:
    estimates = np.array([rng.choice(values,n,replace=False).mean()
                          for _ in range(1000)])
    rows.append({'n':n, 'bias':(estimates-truth).mean(),
                 'se':estimates.std(ddof=1),
                 'rmse':np.sqrt(np.mean((estimates-truth)**2)),
                 'se_theory':np.sqrt((1-n/len(values))*values.var(ddof=1)/n)})
print(pd.DataFrame(rows))
```

Estas repeticiones cuantifican la variabilidad inducida por el diseño sobre el marco fijo, no la incertidumbre de pronosticar días futuros.

### 9.4. Separación temporal

```python
cutoff = frame.Date.quantile(.8).normalize()
train = frame.loc[frame.Date < cutoff].copy()
# RainTomorrow usa información del día siguiente: excluir el día previo al corte.
train = train.loc[train.Date + pd.Timedelta(days=1) < cutoff]
test = frame.loc[frame.Date >= cutoff].copy()
print(train.Date.max(), test.Date.min())
```

No ajustar imputadores, distribuciones o escaladores con test. Para generalizar a estaciones nuevas, además puede requerirse separar localidades. El corte cronológico es un ejemplo; debe definirse según el horizonte de predicción. No confundir un split de evaluación con un diseño de encuesta.

## 10. Datos sintéticos: definición y objetivos

Son observaciones generadas mediante un mecanismo artificial, no mediciones nuevas del fenómeno. Sirven para probar algoritmos, estudiar escenarios, controlar una verdad conocida o evaluar sensibilidad. No reemplazan automáticamente datos reales, no aumentan el tamaño de muestra independiente para inferir sobre la población original y no garantizan anonimato.

| Método | Preserva potencialmente | Limitación |
|---|---|---|
| Muestreo de distribuciones paramétricas | Parámetros marginales | Puede perder relaciones |
| Normal multivariada | Media y covarianza | Soporte ilimitado y simetría |
| Modelo condicional | Dependencias especificadas | Depende de supuestos |
| Remuestreo de filas | Dependencia contemporánea empírica | Duplica observaciones y pierde secuencias |
| Remuestreo por bloques | Dependencia temporal local | Sensible a longitud del bloque |

El remuestreo se estudiará en profundidad en el módulo 11. Aquí generaremos modelos simples y examinaremos sus limitaciones.

## 11. Generar variables independientes y correlacionadas

```python
rng = np.random.default_rng(42)
independent = pd.DataFrame({'MaxTemp':rng.normal(24,5,5000),
                            'Humidity3pm':rng.normal(60,15,5000)})
print(independent.corr())
```

Aunque ambas distribuciones marginales sean razonables, la independencia impuesta puede ser incorrecta. Además una normal para humedad puede producir valores fuera de [0,100].

La matriz de covarianzas para dos variables es:

$$\Sigma=\begin{pmatrix}\sigma_x^2&\rho\sigma_x\sigma_y\\\rho\sigma_x\sigma_y&\sigma_y^2\end{pmatrix}.$$

Ejemplo: desviaciones 5 y 15, correlación -0.6, covarianza -45. Podemos construir $X=\mu_x+\sigma_xZ_1$ y $Y=\mu_y+\sigma_y(\rho Z_1+\sqrt{1-\rho^2}Z_2)$ con normales estándar independientes. Entonces Var(Y)=$\sigma_y^2$ y Cov(X,Y)=$\rho\sigma_x\sigma_y$.

```python
rho = -.6
z1,z2 = rng.normal(size=(2,5000))
x = 24+5*z1
y = 60+15*(rho*z1+np.sqrt(1-rho**2)*z2)
print(np.corrcoef(x,y))
```

Alternativa multivariada:

```python
cov = np.array([[25,-45],[-45,225]])
xy = rng.multivariate_normal([24,60],cov,size=5000,check_valid='raise')
print(np.cov(xy,rowvar=False))
```

Una matriz de covarianzas válida es simétrica y semidefinida positiva. La descomposición de Cholesky permite generar $X=\mu+LZ$ cuando es definida positiva y $LL^T=\Sigma$. Una matriz de correlaciones calculada con distintos pares de observaciones faltantes puede no ser semidefinida positiva; utilice casos completos o un método apropiado.

## 12. Generador meteorológico condicional

Construiremos un generador didáctico con temperatura mínima, amplitud térmica positiva, humedad acotada, precipitación mixta y lluvia mañana. Los parámetros son inventados para practicar, no estimaciones del clima australiano.

```python
import numpy as np
import pandas as pd
from scipy.special import expit

def synthetic_weather(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    tmin = rng.normal(12,4,n)
    amplitude = rng.gamma(4,2.5,n)
    tmax = tmin + amplitude
    humidity = 100*expit(.5-.08*(tmax-22)+rng.normal(0,.8,n))
    wet = rng.random(n) < expit(-1+.035*(humidity-50))
    rainfall = np.where(wet,rng.gamma(2,3,n),0.)
    p = expit(-1.5+.05*(humidity-50)+.07*rainfall)
    tomorrow = rng.random(n) < p
    return pd.DataFrame({'MinTemp':tmin,'MaxTemp':tmax,
                         'Humidity3pm':humidity,'Rainfall':rainfall,
                         'RainTomorrow':np.where(tomorrow,'Yes','No')})

synthetic = synthetic_weather()
print(synthetic.describe(include='all'))
```

La función logística $\operatorname{logit}^{-1}(z)=1/(1+e^{-z})$ transforma cualquier valor real en una probabilidad entre 0 y 1. El generador respeta MaxTemp >= MinTemp, humedad en [0,100] y precipitación no negativa. No simula localidades, estacionalidad, ráfagas ni continuidad temporal. La etiqueta RainTomorrow es una respuesta simulada por fila, no la lluvia observada en la fila siguiente. No se debe crear una columna RainToday a partir de otra fila de este generador como si fuera una serie real.

## 13. Ajuste a datos reales y validación sintética

Como modelo inicial, ajustaremos las distribuciones marginales a train. Para la humedad usaremos una distribución empírica y para Rainfall un modelo mixto con masa en cero y gamma positiva. Este modelo es un baseline independiente, deliberadamente incapaz de preservar relaciones. Compararlo con test permite detectar limitaciones.

```python
rng = np.random.default_rng(42)
cols = ['MaxTemp','Humidity3pm','Rainfall']
fit_data = train[cols].dropna()
fit_data = fit_data.loc[fit_data.Rainfall.ge(0) & fit_data.Humidity3pm.between(0,100)]
positive = fit_data.loc[fit_data.Rainfall.gt(0),'Rainfall']
p0 = fit_data.Rainfall.eq(0).mean()
mu,sigma = stats.norm.fit(fit_data.MaxTemp)
a,_,scale = stats.gamma.fit(positive,floc=0)
n = 5000
baseline = pd.DataFrame({'MaxTemp':rng.normal(mu,sigma,n),
                         'Humidity3pm':rng.choice(fit_data.Humidity3pm,n),
                         'Rainfall':np.where(rng.random(n)<p0,0,rng.gamma(a,scale,n))})
```

Si no hay valores positivos suficientes, o la varianza es cero, se debe revisar el ajuste antes de continuar. El modelo no impone límites físicos de temperatura ni representa dependencia temporal.

### 13.1. Comparación cuantitativa

```python
reference = test[cols].dropna()
for c in cols:
    real = reference[c].to_numpy()
    sim = baseline[c].to_numpy()
    print(c, {'real_mean':real.mean(), 'synthetic_mean':sim.mean(),
              'real_sd':real.std(ddof=1), 'synthetic_sd':sim.std(ddof=1),
              'wasserstein':stats.wasserstein_distance(real,sim),
              'ks_statistic':stats.ks_2samp(real,sim).statistic})
print(reference.corr())
print(baseline.corr())
print('Zero rainfall:', reference.Rainfall.eq(0).mean(),baseline.Rainfall.eq(0).mean())
```

La distancia Wasserstein de orden 1 mide el costo de transportar masa entre distribuciones unidimensionales y conserva las unidades de la variable. El estadístico KS es la máxima distancia vertical entre las ECDF. Utilizamos el estadístico como diagnóstico descriptivo, no su p-valor convencional, debido a empates, estimación previa de parámetros y dependencia temporal. La distancia entre matrices de correlación puede resumirse con la norma de Frobenius, pero también debemos inspeccionar asociaciones individuales y relaciones no lineales.

```python
for c in cols:
    fig,ax = plt.subplots()
    for name, data in [('Real',reference),('Sintético',baseline)]:
        v = np.sort(data[c].to_numpy())
        ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=name)
    ax.set(xlabel=c,ylabel='ECDF'); ax.legend(); plt.show()
```

La comparación train/test puede incorporar cambios estacionales o de distribución; una discrepancia no implica necesariamente que el generador sea la única causa. Evalúe restricciones físicas, proporciones, colas, correlaciones, subgrupos, autocorrelación y utilidad para el objetivo. No existe una sola métrica que garantice calidad sintética.

## 14. Código reutilizable: `src/sampling.py`

Guarde el siguiente bloque como un módulo Python. Las funciones usan generadores locales y validan parámetros. `stratified_sample` requiere estratos sin faltantes y una asignación explícita; conserva un peso de expansión por fila.


```python
import math
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit


def sample_size_proportion(error, confidence=.95, p=.5, population=None):
    if not (0 < error < 1 and 0 < confidence < 1 and 0 < p < 1):
        raise ValueError('Parámetros fuera de rango')
    z = stats.norm.ppf((1+confidence)/2)
    n0 = z*z*p*(1-p)/error**2
    if population is not None:
        if not isinstance(population, (int, np.integer)) or population < 1:
            raise ValueError('Población debe ser un entero positivo')
        n0 = population*n0/(population+n0-1)
    return math.ceil(n0)


def finite_population_se(s, n, N):
    if not (isinstance(n,(int,np.integer)) and isinstance(N,(int,np.integer))
            and 1 <= n <= N and np.isfinite(s) and s >= 0):
        raise ValueError('Parámetros inválidos')
    return float(s*np.sqrt((1-n/N)/n))


def stratified_sample(df, column, allocation, seed=42):
    if df.empty or df[column].isna().any() or 'sampling_weight' in df:
        raise ValueError('Marco vacío, estratos faltantes o columna reservada')
    rng = np.random.default_rng(seed)
    groups = df.groupby(column, observed=True, sort=True)
    if set(allocation) != set(groups.groups):
        raise ValueError('Asignación debe cubrir todos los estratos')
    parts = []
    for key,g in groups:
        n = allocation[key]
        if not isinstance(n,(int,np.integer)) or not 1 <= n <= len(g):
            raise ValueError('Tamaño de estrato inválido')
        sampled = g.iloc[rng.choice(len(g),n,replace=False)].copy()
        sampled['sampling_weight'] = len(g)/n
        parts.append(sampled)
    return pd.concat(parts)


def correlated_normal(n, mu, covariance, seed=42):
    mu = np.asarray(mu,dtype=float)
    cov = np.asarray(covariance,dtype=float)
    if not isinstance(n,(int,np.integer)) or n < 1 or mu.ndim != 1 or not len(mu):
        raise ValueError('Dimensiones inválidas')
    if cov.shape != (len(mu),len(mu)) or not np.isfinite(cov).all() or not np.isfinite(mu).all():
        raise ValueError('Parámetros inválidos')
    if not np.allclose(cov,cov.T) or np.linalg.eigvalsh(cov).min() < -1e-10:
        raise ValueError('Covarianza no válida')
    return np.random.default_rng(seed).multivariate_normal(mu,cov,size=n,check_valid='raise')


def synthetic_weather(n=5000, seed=42):
    if not isinstance(n,(int,np.integer)) or n < 1:
        raise ValueError('n debe ser entero positivo')
    rng = np.random.default_rng(seed)
    tmin = rng.normal(12,4,n)
    tmax = tmin+rng.gamma(4,2.5,n)
    humidity = 100*expit(.5-.08*(tmax-22)+rng.normal(0,.8,n))
    wet = rng.random(n)<expit(-1+.035*(humidity-50))
    rainfall = np.where(wet,rng.gamma(2,3,n),0.)
    p = expit(-1.5+.05*(humidity-50)+.07*rainfall)
    return pd.DataFrame({'MinTemp':tmin,'MaxTemp':tmax,
                         'Humidity3pm':humidity,'Rainfall':rainfall,
                         'RainTomorrow':np.where(rng.random(n)<p,'Yes','No')})
```

## 15. Pruebas unitarias: `tests/test_sampling.py`

Guarde el bloque siguiente, cambiando la importación a `from src.sampling import ...` como ya se muestra. Desde la raíz ejecute `python -m pytest tests/test_sampling.py -q`.

```bash
pip install pytest
python -m pytest tests/test_sampling.py -q
```

```python
import numpy as np
import pandas as pd
import pytest
from src.sampling import (sample_size_proportion, finite_population_se,
                      stratified_sample, correlated_normal, synthetic_weather)


def test_size():
    assert sample_size_proportion(.05)==385


def test_finite_size():
    assert sample_size_proportion(.05,population=1000)==278


def test_se():
    assert finite_population_se(np.sqrt(250),2,5)==pytest.approx(np.sqrt(75))


def test_census():
    assert finite_population_se(5,10,10)==0


def test_weights():
    df=pd.DataFrame({'g':['A']*9+['B'],'x':[20]*9+[30]})
    s=stratified_sample(df,'g',{'A':2,'B':1})
    assert s.sampling_weight.sum()==pytest.approx(10)
    assert np.average(s.x,weights=s.sampling_weight)==pytest.approx(21)


def test_allocation():
    with pytest.raises(ValueError):
        stratified_sample(pd.DataFrame({'g':['A','B']}),'g',{'A':1})


def test_covariance():
    x=correlated_normal(30000,[24,60],[[25,-45],[-45,225]])
    assert np.corrcoef(x,rowvar=False)[0,1]==pytest.approx(-.6,abs=.025)


def test_invalid_covariance():
    with pytest.raises(ValueError):
        correlated_normal(10,[0,0],[[1,2],[2,1]])


def test_constraints():
    d=synthetic_weather(1000)
    assert (d.MaxTemp>=d.MinTemp).all()
    assert d.Humidity3pm.between(0,100).all()
    assert d.Rainfall.ge(0).all()
    assert set(d.RainTomorrow)<= {'Yes','No'}


def test_reproducibility():
    pd.testing.assert_frame_equal(synthetic_weather(20,42),synthetic_weather(20,42))


def test_invalid_n():
    with pytest.raises(ValueError):
        synthetic_weather(0)


def test_invalid_error():
    with pytest.raises(ValueError):
        sample_size_proportion(0)
```

## 16. Ejercicios propuestos

1. Defina dos poblaciones objetivo distintas para weatherAUS y explique cómo cambiaría el estimando.
2. Calcule la probabilidad de inclusión para N=100 y n=10 con y sin reemplazo.
3. Enumere todas las muestras de tamaño 2 de [2,4,6,8] y calcule la media y varianza de sus medias.
4. Si el error estándar es 4 para n=25, ¿qué n se requiere para obtener 1 bajo independencia?
5. Dos estratos poseen 800 y 200 registros, con medias muestrales 15 y 25. Si se extraen 40 de cada uno, calcule la media ponderada y no ponderada.
6. Explique por qué seleccionar cada séptimo día puede sesgar un estudio de actividad humana semanal.
7. Determine el tamaño muestral para una proporción con 95% de confianza, p=0.22 y margen de 0.03.
8. Compare 500 muestras aleatorias de 200 registros con la media del marco meteorológico. Calcule sesgo y RMSE.
9. Genere 10.000 pares normales con desviaciones 3 y 10, y correlación -0.4. Compare covarianza teórica y empírica.
10. Modifique el generador meteorológico para elevar la precipitación positiva promedio sin modificar el mecanismo de ocurrencia de precipitación. Explique qué otra variable puede cambiar.
11. Compare la proporción de ceros y correlación MaxTemp-Humidity3pm en datos reales y sintéticos.
12. Explique por qué generar un millón de observaciones sintéticas ajustadas a 100 registros reales no equivale a obtener un millón de mediciones independientes.

## 17. Soluciones

**1.** Población A: todos los registros válidos del CSV; estimando: media por registro. Población B: localidades del CSV con igual peso; estimando: media de las medias por localidad. Para generalizar fuera del CSV hacen falta supuestos adicionales.

**2.** Sin reemplazo: 0.1. Con reemplazo: $1-.99^{10}\approx0.09562$.

**3.** Medias: 3,4,5,5,6,7. Media 5, varianza poblacional de medias 10/6 = 1.6667. También $S^2=20/3$ y $(1-2/4)S^2/2=5/3$.

**4.** Se debe multiplicar n por $(4/1)^2=16$. Resultado 400.

**5.** Media ponderada: 0.8(15)+0.2(25)=17. No ponderada: 20.

**6.** Un intervalo igual al período semanal puede capturar siempre el mismo día de la semana y omitir las demás fases. Un inicio aleatorio protege la insesgadez bajo el diseño correspondiente, pero no garantiza baja varianza en una muestra concreta.

**7.** `sample_size_proportion(.03,p=.22)` devuelve 733. La aproximación normal es una herramienta de planificación.

**8.** Código:

```python
rng=np.random.default_rng(7)
v=frame.MaxTemp.to_numpy()
est=np.array([rng.choice(v,200,replace=False).mean() for _ in range(500)])
print((est-v.mean()).mean(),np.sqrt(np.mean((est-v.mean())**2)))
```

El sesgo empírico no tiene por qué ser exactamente cero con solo 500 repeticiones.

**9.** Covarianza teórica = -0.4(3)(10)=-12.

```python
from src.sampling import correlated_normal
x=correlated_normal(10000,[0,0],[[9,-12],[-12,100]])
print(np.cov(x,rowvar=False))
```

**10.** Cambiar `rng.gamma(2,3,n)` por `rng.gamma(2,6,n)` duplica la esperanza condicional positiva de 6 a 12. La probabilidad de RainTomorrow también puede aumentar porque la precipitación participa en su predictor logístico.

**11.**

```python
for d in [reference,baseline]:
    print(d.Rainfall.eq(0).mean(),d[['MaxTemp','Humidity3pm']].corr().iloc[0,1])
```

El baseline independiente podría reproducir la masa en cero aproximadamente, pero no necesariamente la correlación real.

**12.** El generador hereda la incertidumbre, sesgos y supuestos de su ajuste. Aumentar la cantidad sintética reduce el ruido Monte Carlo condicional al generador, pero no incorpora nueva información observacional sobre los parámetros reales.

## 18. Proyecto y entrega

```text
estadistica-computacional/
├── docs/07_muestreo_datos_sinteticos.md
├── notebooks/07_muestreo_datos_sinteticos.ipynb
├── src/sampling.py
├── tests/test_sampling.py
├── data/raw/weatherAUS.csv
└── results/
    ├── figures/
    └── tables/
```

Entregue un Notebook con: descripción del marco y estimando, comparación de al menos tres diseños, simulación de error muestral, generador sintético, comparación de distribuciones y correlaciones, limitaciones y semillas. Guarde figuras y tablas en results. Registre versiones de bibliotecas y el corte temporal utilizado.

## 19. Bibliografía y siguiente módulo

- [OpenIntro Statistics](https://www.openintro.org/book/os/): muestreo e inferencia.
- Cochran, W. G. (1977). *Sampling Techniques*, 3.ª edición. Wiley.
- [NumPy — Random sampling](https://numpy.org/doc/stable/reference/random/index.html).
- [Pandas — DataFrame.sample](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.sample.html).
- [SciPy — Statistical functions](https://docs.scipy.org/doc/scipy/reference/stats.html).

En el módulo 8 estudiaremos estimadores, propiedades de estimación, intervalos de confianza para medias y proporciones, máxima verosimilitud y cobertura frecuentista. Los resultados del laboratorio meteorológico deben calcularse con el CSV original; los parámetros sintéticos se eligieron únicamente con fines didácticos.
