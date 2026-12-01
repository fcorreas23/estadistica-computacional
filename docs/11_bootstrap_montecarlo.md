# Módulo 11 — Bootstrap y simulación Monte Carlo

**Curso:** Estadística Computacional para Ciencia de Datos  
**Dataset:** [Weather in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), `weatherAUS.csv`  
**Prerrequisitos:** módulos 1–10, Python, NumPy, Pandas, SciPy, inferencia y pruebas de hipótesis.

## 1. Objetivos de aprendizaje

- Distinguir remuestreo, simulación y generación de datos sintéticos.
- Estimar sesgo, varianza y error estándar de un estimador sin derivar su distribución analítica.
- Construir intervalos bootstrap percentiles, básicos y BCa.
- Comprender Jackknife, permutaciones y sus supuestos.
- Integrar funciones por Monte Carlo y cuantificar el error numérico.
- Reconocer la dependencia temporal y aplicar bootstrap por bloques.
- Implementar funciones reutilizables y pruebas unitarias.

## 2. ¿Por qué utilizar métodos computacionales?

En el módulo 8 calculamos intervalos de confianza usando distribuciones teóricas. Pero no siempre conocemos la distribución muestral de un estadístico. Por ejemplo, la mediana de las precipitaciones positivas o la correlación entre humedad y temperatura pueden tener distribuciones muestrales difíciles de derivar.

Supongamos que tenemos una muestra $x=(x_1,\ldots,x_n)$ procedente de una distribución desconocida $F$. Queremos estimar un parámetro $\theta=T(F)$ mediante $\hat\theta=T(\hat F_n)$, donde $\hat F_n$ es la distribución empírica.

El problema consiste en estudiar cómo variaría $\hat\theta$ si repitiéramos el muestreo. Bootstrap aproxima ese proceso utilizando los datos disponibles como sustituto de la población. Monte Carlo, por su parte, usa números pseudoaleatorios para aproximar cantidades matemáticas o estudiar modelos especificados.

| Método | Qué se genera | Objetivo |
|---|---|---|
| Bootstrap no paramétrico | Muestras con reemplazo de los datos | Incertidumbre de un estimador |
| Bootstrap paramétrico | Muestras de un modelo ajustado | Incertidumbre bajo ese modelo |
| Jackknife | Muestras que omiten una unidad | Sesgo, influencia, error estándar |
| Permutación | Reordenamiento de etiquetas | Distribución bajo una hipótesis nula |
| Monte Carlo | Valores de una distribución conocida o simulada | Integración, probabilidades, evaluación de métodos |

**Importante:** ninguno de estos métodos crea evidencia empírica nueva. Aumentar las réplicas computacionales no aumenta el tamaño de la muestra original.

## 3. Preparar el entorno

Desde la raíz del proyecto:

```bash
source .venv/bin/activate
pip install numpy pandas scipy matplotlib seaborn pytest
pip freeze > requirements.txt
jupyter lab
```

En `notebooks/11_bootstrap_montecarlo.ipynb`:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

ROOT = Path.cwd()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
rng = np.random.default_rng(42)
```

Las secciones teóricas y simuladas se pueden ejecutar sin el CSV. Para el laboratorio, carga el archivo original en `data/raw/`.

## 4. Bootstrap no paramétrico

La distribución empírica asigna masa $1/n$ a cada observación (si hay valores repetidos, sus masas se suman):

$$\hat F_n(t)=\frac1n\sum_{i=1}^n I(x_i\le t).$$

Una réplica bootstrap $X^*=(X_1^*,\ldots,X_n^*)$ es una muestra de tamaño $n$ obtenida con reemplazo de $\hat F_n$. Para cada réplica calculamos $\hat\theta_b^*=T(X_b^*)$.

### 4.1 Ejemplo manual

Datos de temperatura: 18, 20, 22, 24, 26 °C. La media original es 22 °C.

| Réplica | Muestra con reemplazo | Media |
|---|---|---:|
| 1 | 18, 18, 20, 24, 26 | 21.2 |
| 2 | 22, 22, 24, 26, 26 | 24.0 |
| 3 | 18, 20, 20, 22, 24 | 20.8 |
| 4 | 18, 20, 22, 24, 26 | 22.0 |
| 5 | 20, 22, 22, 24, 24 | 22.4 |

Estas cinco réplicas ilustrativas no bastan para estimar cuantiles de forma estable. En la práctica utilizaremos miles.

¿Por qué con reemplazo? Sin reemplazo, una muestra de tamaño $n$ contiene exactamente los datos originales, por lo que la media sería idéntica en cada réplica.

La probabilidad de que una observación concreta no aparezca es $(1-1/n)^n$, que tiende a $e^{-1}\approx0.368$. En promedio, una réplica grande contiene cerca del 63.2% de las unidades originales distintas; las demás posiciones son repeticiones.

### 4.2 Implementación manual

```python
x = np.array([18, 20, 22, 24, 26])
B = 10000
rng = np.random.default_rng(42)
replicates = np.empty(B)
for b in range(B):
    sample = rng.choice(x, size=len(x), replace=True)
    replicates[b] = sample.mean()

plt.hist(replicates, bins=25, density=True)
plt.axvline(x.mean(), linestyle='--', label='Media original')
plt.xlabel('Media bootstrap (°C)')
plt.ylabel('Densidad')
plt.legend()
plt.show()
```

### 4.3 Sesgo y error estándar

$$\bar\theta^*=\frac1B\sum_{b=1}^B\hat\theta_b^*$$

$$\widehat{Bias}_{boot}=\bar\theta^*-\hat\theta$$

$$\widehat{SE}_{boot}=\sqrt{\frac{1}{B-1}\sum_{b=1}^B(\hat\theta_b^*-\bar\theta^*)^2}.$$

```python
estimate = x.mean()
bias = replicates.mean() - estimate
se = replicates.std(ddof=1)
print(estimate, bias, se)
```

Para la media, condicionalmente a los datos, $E_*(\bar X^*)=\bar x$ y $Var_*(\bar X^*)=\frac{1}{n^2}\sum_i (x_i-\bar x)^2$. Por ello, el sesgo teórico bootstrap de la media es cero; un pequeño sesgo simulado refleja error Monte Carlo. Para el ejemplo, el error estándar bootstrap teórico es $\sqrt{8/5}\approx1.265$ °C. El convencional $s/\sqrt n=\sqrt{10/5}\approx1.414$ °C usa la corrección muestral; ambos se aproximan cuando aumenta $n$.

## 5. Intervalos de confianza bootstrap

Sea $q_p^*$ el cuantil de orden $p$ de las réplicas y $\alpha=1-\text{confianza}$.

### 5.1 Percentil

$$IC_{perc}=[q_{\alpha/2}^*,q_{1-\alpha/2}^*].$$

```python
lo, hi = np.quantile(replicates, [.025, .975])
print(lo, hi)
```

Es sencillo y respeta transformaciones monótonas crecientes. Puede tener cobertura deficiente en muestras pequeñas, distribuciones muy sesgadas o parámetros en fronteras.

### 5.2 Básico

$$IC_{basic}=[2\hat\theta-q_{1-\alpha/2}^*,2\hat\theta-q_{\alpha/2}^*].$$

Refleja los cuantiles alrededor del estimador observado. Puede producir límites fuera del espacio permitido del parámetro.

```python
print(2*estimate-hi, 2*estimate-lo)
```

### 5.3 BCa: corrección de sesgo y aceleración

BCa modifica los niveles de los cuantiles para corregir desplazamiento y asimetría de la distribución del estimador.

$$z_0=\Phi^{-1}\left(\frac{\#\{\hat\theta_b^*<\hat\theta\}+\tfrac12\#\{\hat\theta_b^*=\hat\theta\}}{B}\right).$$

Con estimaciones jackknife $\hat\theta_{(-i)}$ y su media $\bar\theta_{(.)}$:

$$a=\frac{\sum_i(\bar\theta_{(.)}-\hat\theta_{(-i)})^3}{6[\sum_i(\bar\theta_{(.)}-\hat\theta_{(-i)})^2]^{3/2}}.$$

Para un nivel nominal $u$, el nivel ajustado es:

$$u'=\Phi\left[z_0+\frac{z_0+z_u}{1-a(z_0+z_u)}\right].$$

Se usan los cuantiles ajustados para $u=\alpha/2$ y $u=1-\alpha/2$. No es universalmente superior: puede fallar para estadísticas degeneradas o no suaves, especialmente en muestras pequeñas y con muchos empates.

```python
x_demo = np.random.default_rng(15).gamma(2, 3, 150)
for method in ['percentile', 'basic', 'BCa']:
    result = stats.bootstrap((x_demo,), np.mean,
        n_resamples=9999, confidence_level=.95,
        method=method, random_state=42, batch=256)
    print(method, result.confidence_interval, result.standard_error)
```

El argumento `random_state` permite compatibilidad con versiones anteriores de SciPy; las versiones recientes también ofrecen `rng`.

### 5.4 Interpretación

Como en el módulo 8, un IC del 95% describe la cobertura de un procedimiento repetido, no una probabilidad posterior sobre un parámetro fijo. La validez depende del diseño y de que el bootstrap reproduzca adecuadamente la distribución muestral.

## 6. Bootstrap paramétrico

Si suponemos $X\sim F_\theta$, ajustamos $\hat\theta$, generamos muestras de $F_{\hat\theta}$ y volvemos a estimar el parámetro.

Ejemplo: precipitaciones positivas con distribución gamma, sin incluir los días secos.

```python
rng = np.random.default_rng(42)
x_demo = rng.gamma(shape=2, scale=3, size=200)
a, loc, scale = stats.gamma.fit(x_demo, floc=0)
means = np.empty(2000)
for b in range(len(means)):
    xb = rng.gamma(a, scale, size=len(x_demo))
    ab, _, sb = stats.gamma.fit(xb, floc=0)
    means[b] = ab*sb
print(np.quantile(means, [.025, .975]))
```

El resultado depende de la calidad del modelo gamma. Si el objetivo es precipitación diaria total, hay que modelar también la probabilidad de cero y su incertidumbre.

## 7. Jackknife

En lugar de generar réplicas aleatorias, eliminamos una observación a la vez y recalculamos el estadístico. Se obtienen exactamente $n$ réplicas.

$$\widehat{Bias}_{jack}=(n-1)(\bar\theta_{(.)}-\hat\theta).$$

$$\widehat{SE}_{jack}=\sqrt{\frac{n-1}{n}\sum_i(\hat\theta_{(-i)}-\bar\theta_{(.)})^2}.$$

Ejemplo para las temperaturas anteriores:

| Unidad eliminada | Media restante |
|---|---:|
| 18 | 23 |
| 20 | 22.5 |
| 22 | 22 |
| 24 | 21.5 |
| 26 | 21 |

La media de réplicas es 22 y el sesgo jackknife es cero. La suma de cuadrados de las desviaciones es 2.5, por lo que el error estándar es $\sqrt{4/5\times2.5}=\sqrt2=1.414$.

```python
j = np.array([np.delete(x,i).mean() for i in range(len(x))])
print((len(x)-1)*(j.mean()-x.mean()))
print(np.sqrt((len(x)-1)/len(x)*np.sum((j-j.mean())**2)))
```

El jackknife es útil para estadísticos suaves y para evaluar influencia. No siempre es consistente para cuantiles como la mediana. Tampoco se deben eliminar días individuales si el diseño requiere tratar bloques como unidades.

## 8. Pruebas de permutación

Una prueba de permutación construye la distribución de un estadístico bajo una hipótesis de intercambiabilidad de las etiquetas. No equivale a bootstrap: generalmente no hay reemplazo dentro de cada permutación.

Ejemplo: comparar dos grupos de observaciones independientes bajo la hipótesis de igualdad de distribuciones.

$$T_{obs}=\bar x-\bar y.$$

En cada iteración se mezclan las observaciones y se reconstruyen grupos del mismo tamaño. Para un contraste bilateral aproximado:

$$p=\frac{1+\sum_{b=1}^B I(|T_b|\ge|T_{obs}|)}{B+1}.$$

El ajuste +1 evita declarar un valor p igual a cero en una prueba Monte Carlo. Para una enumeración exacta de todas las asignaciones, se usa la proporción exacta, sin ese ajuste adicional.

```python
x1 = np.array([18,20,22,24,26])
x2 = np.array([23,24,25,28,30])
result = stats.permutation_test((x1,x2),
    lambda a,b: a.mean()-b.mean(),
    permutation_type='independent',
    alternative='two-sided', n_resamples=9999,
    random_state=42)
print(result.statistic, result.pvalue)
```

SciPy puede definir el contraste bilateral como dos veces la menor cola; no siempre coincide con el criterio absoluto de la implementación manual. Si solo son iguales las medias, pero las distribuciones o varianzas difieren, permutar etiquetas sin más puede ser inválido. En diseños pareados se requiere permutar dentro de pares o usar cambios de signo bajo supuestos adecuados.

## 9. Simulación Monte Carlo

Sea $X\sim F$ y una función $g$. Queremos calcular $\theta=E[g(X)]$.

$$\hat\theta_M=\frac1M\sum_{i=1}^M g(X_i).$$

Para muestras iid con varianza finita, la ley de los grandes números garantiza convergencia y el teorema central del límite proporciona un error estándar aproximado:

$$SE_{MC}=\frac{s_g}{\sqrt M}.$$

Para reducir a la mitad el error estándar, se necesita aproximadamente cuadruplicar $M$. El error no disminuye necesariamente en cada nueva iteración individual.

### 9.1 Integración de una función

Calcular $I=\int_0^1 x^2\,dx=1/3$. Si $U\sim U(a,b)$, entonces:

$$I=(b-a)E[f(U)].$$

```python
rng = np.random.default_rng(42)
M = 100000
u = rng.uniform(0,1,M)
g = u**2
estimate_mc = g.mean()
se_mc = g.std(ddof=1)/np.sqrt(M)
print(estimate_mc, se_mc)
print(estimate_mc-1.96*se_mc, estimate_mc+1.96*se_mc)
```

### 9.2 Estimar pi

Generamos puntos uniformes en el cuadrado unitario. La proporción dentro del cuarto de círculo aproxima $\pi/4$.

```python
rng = np.random.default_rng(42)
points = rng.uniform(0,1,(10000,2))
inside = (points**2).sum(axis=1)<=1
p_hat = inside.mean()
pi_hat = 4*p_hat
se_pi = 4*np.sqrt(p_hat*(1-p_hat)/len(points))
plt.scatter(*points[~inside].T,s=3,label='Fuera')
plt.scatter(*points[inside].T,s=3,label='Dentro')
plt.axis('equal')
plt.legend()
plt.show()
print(pi_hat,se_pi)
```

### 9.3 Convergencia y eficiencia

```python
rng = np.random.default_rng(42)
u = rng.uniform(size=100000)
running = np.cumsum(u**2)/np.arange(1,len(u)+1)
plt.semilogx(np.arange(1,len(u)+1),running)
plt.axhline(1/3,linestyle='--')
plt.xlabel('Número de simulaciones')
plt.ylabel('Integral estimada')
plt.show()
```

La vectorización suele reducir tiempo de ejecución, pero una matriz de $B\times n$ elementos puede consumir mucha memoria: 10.000 réplicas de 100.000 observaciones en float64 requieren aproximadamente 8 GB solo para una matriz. Usa lotes o un bucle y guarda únicamente los estadísticos.

## 10. Dependencia temporal y bootstrap por bloques

En datos meteorológicos, días consecutivos pueden estar correlacionados. Un bootstrap iid rompe esa dependencia y puede subestimar la incertidumbre de la media cuando la autocorrelación es positiva.

Para una serie débilmente estacionaria, con autocovarianza $\gamma(k)$:

$$Var(\bar X)=\frac1n\left[\gamma(0)+2\sum_{k=1}^{n-1}(1-k/n)\gamma(k)\right].$$

El bootstrap de bloques móviles construye todos los bloques solapados de longitud $L$, selecciona bloques con reemplazo, concatena y recorta a $n$ observaciones.

Ejemplo: serie [1,2,3,4,5,6], $L=3$. Bloques posibles: [1,2,3], [2,3,4], [3,4,5], [4,5,6]. Una réplica puede ser [3,4,5,1,2,3]. Se conserva la dependencia dentro de los bloques, no entre sus fronteras.

- $L=1$ equivale al bootstrap iid.
- $L$ demasiado pequeño no preserva la dependencia; demasiado grande deja pocos bloques distintos.
- No existe una longitud universal. Compara varias longitudes y estudia autocorrelación y estacionalidad.
- La consistencia habitual requiere condiciones de dependencia débil, $L\to\infty$ y $L/n\to0$.
- No concatentes estaciones o fechas discontinuas como si fueran consecutivas. Para patrones estacionales, considera bloques por temporada o modelar primero la estacionalidad.

## 11. Laboratorio con weatherAUS.csv

### 11.1 Cargar y auditar

```python
df = pd.read_csv(ROOT/'data/raw/weatherAUS.csv', parse_dates=['Date'])
print(df.shape)
print(df[['Location','Date','MaxTemp','Rainfall','RainTomorrow']].isna().sum())
print(df.duplicated(['Location','Date']).sum())
```

Define primero el estimando: media de temperatura máxima diaria de Sydney en un período definido, o media de una población temporal hipotética. No es lo mismo describir todos los registros existentes que inferir sobre futuros días.

### 11.2 Mediana de precipitación positiva

```python
rain = df.loc[(df.Location=='Sydney') & (df.Rainfall>0),'Rainfall'].dropna().to_numpy()
result = stats.bootstrap((rain,),np.median,n_resamples=5000,
    method='percentile', random_state=42,batch=128)
print('Mediana:', np.median(rain))
print('IC iid ilustrativo:',result.confidence_interval)
```

Este ejercicio es condicional a los días con precipitación positiva y supone iid a efectos didácticos. No generalizar el intervalo sin evaluar dependencia y selección de registros válidos.

### 11.3 Comparar bootstrap iid y por bloques

Para evitar unir artificialmente fechas separadas por faltantes, seleccionamos el tramo diario completo más largo de una estación. La selección cambia el período objetivo y debe reportarse. El uso de una sola estación evita mezclar series distintas.

```python
import sys
sys.path.insert(0,str(ROOT))
from src.resampling import bootstrap_statistics, moving_block_bootstrap, bootstrap_interval

sydney = df.loc[df.Location=='Sydney',['Date','MaxTemp']].dropna().sort_values('Date')
if sydney.Date.duplicated().any():
    raise ValueError('Resolver fechas duplicadas antes de continuar')
run = sydney.Date.diff().ne(pd.Timedelta(days=1)).cumsum()
segment = max((g for _,g in sydney.groupby(run)),key=len)
series = segment.set_index('Date').MaxTemp
x = series.to_numpy()
print(series.index.min(),series.index.max(),len(series))

# Retirar una aproximación mensual de la estacionalidad como ejercicio.
# El análisis se refiere a anomalías respecto de las medias mensuales
# estimadas; no incluye incertidumbre por estimarlas.
anomaly = series-series.groupby(series.index.month).transform('mean')
a = anomaly.to_numpy()
print('Autocorrelación lag 1:', anomaly.autocorr(lag=1))

results = []
for L in [1,7,14,30]:
    if L >= len(a):
        continue
    r = moving_block_bootstrap(a,L,B=3000,seed=42)
    lo,hi = bootstrap_interval(r,a.mean())
    results.append({'block':L,'se':r.std(ddof=1),'lo':lo,'hi':hi})
summary = pd.DataFrame(results)
print(summary)
summary.plot(x='block',y='se',marker='o',legend=False)
plt.ylabel('Error estándar bootstrap (°C)')
plt.show()
```

Este ejemplo diagnostica sensibilidad del error estándar de anomalías. Para inferencia formal sobre la media original, usa un modelo estacional apropiado y remuestrea residuos, reestimando los componentes cuando corresponda, o un diseño de bloques que preserve la estructura temporal. La transformación mensual fuerza la media observada de anomalías a cero, por lo que sus intervalos no deben interpretarse como IC válidos de la temperatura media anual.

### 11.4 Bootstrap de correlación pareada

Los pares de humedad y temperatura deben mantenerse juntos. Remuestrear columnas independientemente destruiría su asociación.

```python
pairs = df.loc[df.Location=='Sydney',['MaxTemp','Humidity3pm']].dropna()
x,y = pairs.to_numpy().T
r = stats.bootstrap((x,y),lambda a,b: np.corrcoef(a,b)[0,1],
    paired=True,vectorized=False,n_resamples=2000,
    method='percentile',random_state=42,batch=64)
print(r.confidence_interval)
```

Intervalo iid ilustrativo. Una extensión correcta para dependencia temporal selecciona los mismos bloques de fechas para ambas columnas.

### 11.5 Exportar resultados

```python
out = ROOT/'results/tables'
out.mkdir(parents=True,exist_ok=True)
summary.to_csv(out/'11_block_sensitivity.csv',index=False)
```

No se han calculado resultados reales del CSV en esta guía, pues no está adjunto.

## 12. Simulación de cobertura

Podemos comprobar qué tan bien funciona un procedimiento bajo una población conocida. Simularemos muestras de una distribución exponencial de media 2 y compararemos intervalos t y percentiles.

```python
rng = np.random.default_rng(123)
R = 300
n = 30
B = 1500
mu = 2
cover_t = cover_boot = 0
for _ in range(R):
    x = rng.exponential(mu,n)
    center = x.mean()
    h = stats.t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n)
    cover_t += center-h <= mu <= center+h
    r = rng.choice(x,size=(B,n),replace=True).mean(axis=1)
    lo,hi = np.quantile(r,[.025,.975])
    cover_boot += lo <= mu <= hi
for name,count in [('t',cover_t),('bootstrap',cover_boot)]:
    p = count/R
    print(name,p,'SE Monte Carlo:',np.sqrt(p*(1-p)/R))
```

El número de experimentos externos $R$ determina la precisión con que estimamos la cobertura, mientras que $B$ determina la precisión de los cuantiles internos. No confundir ambos. La cobertura observada no tiene por qué ser exactamente 95%, y una simulación bajo una distribución no demuestra validez universal.

## 13. Funciones reutilizables: `src/resampling.py`

Copia el siguiente bloque al archivo. Las funciones exigen datos finitos y dejan la decisión de tratar faltantes al análisis. Los estadísticos deben devolver un escalar.

```python
import numpy as np
from scipy import stats

def _values(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('Se requieren al menos dos valores finitos')
    return x

def bootstrap_statistics(values, statistic=np.mean, B=5000, seed=42):
    x = _values(values)
    if B < 2: raise ValueError('B debe ser al menos 2')
    rng = np.random.default_rng(seed)
    return np.array([statistic(rng.choice(x, len(x), replace=True)) for _ in range(B)])

def bootstrap_interval(replicates, estimate, confidence=.95, method='percentile'):
    r = _values(replicates)
    if not 0 < confidence < 1: raise ValueError('Confianza inválida')
    a = (1-confidence)/2
    lo, hi = np.quantile(r, [a, 1-a])
    if method == 'percentile': return lo, hi
    if method == 'basic': return 2*estimate-hi, 2*estimate-lo
    raise ValueError('Método desconocido')

def jackknife_statistics(values, statistic=np.mean):
    x = _values(values)
    return np.array([statistic(np.delete(x,i)) for i in range(len(x))])

def jackknife_se(values, statistic=np.mean):
    j = jackknife_statistics(values, statistic)
    return np.sqrt((len(j)-1)/len(j)*np.sum((j-j.mean())**2))

def moving_block_bootstrap(values, block_length, B=5000, seed=42, statistic=np.mean):
    x = _values(values)
    n = len(x)
    if not isinstance(block_length, (int, np.integer)) or not 1 <= block_length <= n or B < 2:
        raise ValueError('Longitud de bloque o B inválidos')
    rng = np.random.default_rng(seed)
    m = (n+block_length-1)//block_length
    out = []
    for _ in range(B):
        starts = rng.integers(0,n-block_length+1,size=m)
        indices = (starts[:,None]+np.arange(block_length)).ravel()[:n]
        out.append(statistic(x[indices]))
    return np.asarray(out)

def permutation_mean_test(x, y, B=9999, seed=42):
    x,y = _values(x),_values(y)
    if B < 1: raise ValueError('B debe ser positivo')
    observed = x.mean()-y.mean()
    pooled = np.r_[x,y]
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(B):
        z = rng.permutation(pooled)
        delta = z[:len(x)].mean()-z[len(x):].mean()
        extreme += abs(delta) >= abs(observed)-1e-12*abs(observed)
    return observed, (extreme+1)/(B+1)

def mc_integral(f, a, b, M=10000, seed=42):
    if not a < b or M < 2: raise ValueError('Intervalo o M inválido')
    rng = np.random.default_rng(seed)
    y = np.asarray(f(rng.uniform(a,b,M)),dtype=float)
    if y.shape != (M,) or not np.isfinite(y).all(): raise ValueError('Integrando inválido')
    return (b-a)*y.mean(), (b-a)*y.std(ddof=1)/np.sqrt(M)
```

## 14. Pruebas unitarias: `tests/test_resampling.py`

```python
import numpy as np
import pytest
from src.resampling import *

def test_reproducibility():
    assert np.array_equal(bootstrap_statistics([1,2,3],B=20),bootstrap_statistics([1,2,3],B=20))
def test_constant():
    assert np.all(bootstrap_statistics([4,4],B=20)==4)
def test_percentile():
    assert np.allclose(bootstrap_interval([1,2,3,4],2.5,.5),[1.75,3.25])
def test_basic():
    assert np.allclose(bootstrap_interval([1,2,3,4],3,.5,'basic'),[2.75,4.25])
def test_jackknife():
    assert np.isclose(jackknife_se([1,2,3,4]),np.std([1,2,3,4],ddof=1)/2)
def test_jackknife_values():
    assert np.allclose(jackknife_statistics([1,2,3]),[2.5,2,1.5])
def test_blocks():
    assert np.all(moving_block_bootstrap([1,2,3,4],4,B=20)==2.5)
def test_blocks_constant():
    assert np.all(moving_block_bootstrap([3]*10,3,B=20)==3)
def test_permutation():
    d,p=permutation_mean_test([1,1],[1,1],B=20)
    assert d==0 and p==1
def test_integral():
    v,se=mc_integral(lambda x:x*x,0,1,M=100000)
    assert abs(v-1/3)<5*se
def test_invalid():
    with pytest.raises(ValueError): bootstrap_statistics([1,np.nan])
def test_invalid_block():
    with pytest.raises(ValueError): moving_block_bootstrap([1,2],3)
```

Ejecuta desde la raíz del proyecto:

```bash
python -m pytest tests/test_resampling.py -q
```

Las 12 pruebas se ejecutaron con éxito sobre las funciones de esta guía, utilizando datos pequeños de prueba y una simulación de integración. No se ha ejecutado el laboratorio con el CSV real.

## 15. Ejercicios prácticos

1. Calcula manualmente la media de una réplica [18,18,22,24,24].
2. Explica por qué el bootstrap utiliza reemplazo.
3. Calcula el sesgo bootstrap si el estimador original es 12 y la media de las réplicas es 12.3.
4. Calcula el IC básico si el estimador es 10 y los cuantiles 2.5% y 97.5% son 8 y 13.
5. Calcula el error estándar jackknife de [1,2,3,4] para la media.
6. En una prueba de 999 permutaciones, 19 son al menos tan extremas como la observada. Calcula p.
7. Integra $x^3$ entre 0 y 2 usando Monte Carlo y compara con la solución exacta.
8. Compara el error estándar Monte Carlo para 10.000 y 40.000 simulaciones.
9. Estima la mediana de la precipitación positiva de Sydney con bootstrap percentil.
10. Compara el bootstrap iid y por bloques usando longitudes 7, 14 y 30 en anomalías de temperatura.
11. Genera una serie AR(1) con coeficiente 0.8 y compara errores estándar iid y por bloques.
12. Evalúa cobertura de intervalos t y bootstrap para muestras exponenciales de tamaño 10 y 100.

## 16. Soluciones

### Ejercicios 1–6

1. $(18+18+22+24+24)/5=21.2$.
2. El reemplazo permite simular distintas muestras de igual tamaño desde la distribución empírica; sin él, solo se reordena la muestra original.
3. $12.3-12=0.3$.
4. $[20-13,20-8]=[7,12]$.
5. $s/\sqrt n=\sqrt{5/3}/2\approx0.6455$. Para la media coincide exactamente con el jackknife.
6. $(19+1)/(999+1)=0.02$.

### Ejercicios 7–8

```python
from src.resampling import mc_integral
for M in [10000,40000]:
    v,se = mc_integral(lambda x:x**3,0,2,M=M,seed=42)
    print(M,v,se)
```

La integral exacta es $[x^4/4]_0^2=4$. El error estándar teórico se reduce a la mitad al cuadruplicar M; los estimados pueden variar.

### Ejercicio 9

```python
from src.resampling import bootstrap_statistics, bootstrap_interval
rain = df.loc[(df.Location=='Sydney') & (df.Rainfall>0),'Rainfall'].dropna().to_numpy()
r = bootstrap_statistics(rain,np.median,B=5000)
print(np.median(rain),bootstrap_interval(r,np.median(rain)))
```

Interpretación: intervalo ilustrativo iid, condicionado a días positivos.

### Ejercicio 10

Ejecuta la sección 11.3 y compara la columna `se` para los bloques. No es obligatorio que aumente monótonamente. La longitud debe justificarse por estructura temporal y análisis de sensibilidad.

### Ejercicio 11

```python
from src.resampling import moving_block_bootstrap
rng = np.random.default_rng(42)
e = rng.normal(size=2500)
z = np.zeros(len(e))
for i in range(1,len(z)):
    z[i] = .8*z[i-1]+e[i]
z = z[500:] # descartar calentamiento
for L in [1,5,20,50]:
    r = moving_block_bootstrap(z,L,B=3000)
    print(L,r.std(ddof=1))
```

La autocorrelación positiva hace probable que el método iid subestime el error. En un AR(1) estacionario con innovación de varianza 1, la varianza de largo plazo es $1/(1-.8)^2=25$; por tanto el error estándar asintótico de la media es $5/\sqrt n$.

### Ejercicio 12

Repite la sección 12 con `n=10` y `n=100`, manteniendo R y B. Compara las coberturas y sus errores Monte Carlo. El tamaño mayor suele mejorar las aproximaciones, pero los resultados de cada simulación fluctúan.

## 17. Errores frecuentes y buenas prácticas

- Confundir réplicas bootstrap con observaciones nuevas.
- Aplicar bootstrap iid a datos agrupados o temporales sin justificación.
- Remuestrear columnas por separado cuando las mediciones son pareadas.
- Eliminar faltantes sin analizar el mecanismo de ausencia.
- Elegir retrospectivamente el método de IC que dé el resultado deseado.
- Usar permutación de etiquetas cuando no existe intercambiabilidad.
- Reiniciar la misma semilla dentro de cada iteración, produciendo réplicas idénticas.
- Confundir la incertidumbre del estimador con el error numérico de Monte Carlo.
- Ajustar transformaciones con datos de evaluación cuando el objetivo es predictivo.

## 18. Estructura del repositorio

```text
estadistica-computacional/
├── docs/11_bootstrap_montecarlo.md
├── notebooks/11_bootstrap_montecarlo.ipynb
├── src/
│   ├── __init__.py
│   └── resampling.py
├── tests/test_resampling.py
├── data/raw/weatherAUS.csv
└── results/tables/11_block_sensitivity.csv
```

Los archivos de módulos anteriores se conservan. El código de los nuevos archivos está incluido en esta guía para copiar al repositorio.

## 19. Bibliografía

- Efron, B. y Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Davison, A. C. y Hinkley, D. V. (1997). *Bootstrap Methods and Their Application*. Cambridge University Press.
- Lahiri, S. N. (2003). *Resampling Methods for Dependent Data*. Springer.
- [SciPy: bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)
- [SciPy: permutation_test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)
- [NumPy: random Generator](https://numpy.org/doc/stable/reference/random/generator.html)

## 20. Próximo módulo

Módulo 12: regresión lineal y logística, mínimos cuadrados, máxima verosimilitud, métricas de evaluación, validación cronológica y análisis de sensibilidad. Aplicaremos los conocimientos de inferencia, correlación y remuestreo a modelos predictivos meteorológicos.
