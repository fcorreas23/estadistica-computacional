# Estadística computacional para ciencia de datos

## Módulo 8 — Inferencia estadística e intervalos de confianza

**Nivel:** universitario / magíster.  
**Dataset:** [Rain in Australia — Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), `weatherAUS.csv`.  
**Requisitos:** módulos 1–7, Python, NumPy, Pandas, SciPy, Matplotlib y pytest.

> Objetivo: estimar parámetros desconocidos, comprender las propiedades de los estimadores y cuantificar la incertidumbre mediante intervalos de confianza y experimentos reproducibles.

## 1. ¿Qué es la inferencia estadística?

La estadística descriptiva resume los datos disponibles. La inferencia utiliza observaciones para aprender sobre una población o un proceso generador de datos, bajo supuestos explícitos. Por ejemplo, conocer la media de temperatura de los registros de Sydney no es lo mismo que estimar la temperatura media de un proceso climático futuro.

| Concepto | Notación | Ejemplo |
|---|---|---|
| Parámetro | $\theta$ | Probabilidad poblacional de lluvia |
| Estimador | $\hat\theta(X_1,\ldots,X_n)$ | Proporción muestral, antes de observar los datos |
| Estimación | $\hat\theta(x_1,\ldots,x_n)$ | Valor observado, por ejemplo 0.24 |
| Distribución muestral | Distribución de $\hat\theta$ | Proporciones de muchas muestras |
| Error estándar | $SE(\hat\theta)$ | Desviación estándar de esa distribución |
| Estimando | Cantidad objetivo | Proporción de días lluviosos de una localidad y período |

En inferencia frecuentista, el parámetro se considera fijo y desconocido; el estimador es aleatorio antes de observar la muestra. En inferencia bayesiana se asigna una distribución previa al parámetro y se actualiza mediante los datos. Este módulo se centra en el enfoque frecuentista.

**Pregunta guía:** ¿con qué precisión podemos estimar la temperatura media y la frecuencia de lluvia de una población definida?

## 2. Estimación puntual y propiedades

Para observaciones independientes e idénticamente distribuidas (iid), con media $\mu$ y varianza finita $\sigma^2$:

$$\bar X=\frac{1}{n}\sum_{i=1}^n X_i.$$

Por linealidad de la esperanza:

$$E[\bar X]=\frac{1}{n}\sum_i E[X_i]=\mu.$$

Por independencia:

$$\operatorname{Var}(\bar X)=\frac{1}{n^2}\sum_i\operatorname{Var}(X_i)=\frac{\sigma^2}{n}.$$

La independencia es relevante para la segunda igualdad; no es necesaria para la primera si todas las medias son iguales.

### 2.1 Insesgadez

Un estimador es insesgado cuando $E[\hat\theta]=\theta$. Esto no implica que cada estimación individual coincida con el parámetro.

### 2.2 Consistencia

Un estimador es consistente si para cada $\epsilon>0$:

$$P(|\hat\theta_n-\theta|>\epsilon)\longrightarrow0.$$

La ley de los grandes números garantiza la consistencia de la media iid con esperanza finita. Un estimador puede ser sesgado y consistente, como la varianza normal de máxima verosimilitud con divisor n.

### 2.3 Eficiencia y error cuadrático medio

Entre estimadores insesgados del mismo parámetro, uno es más eficiente que otro si posee menor varianza. Para incluir estimadores sesgados utilizamos:

$$MSE(\hat\theta)=\operatorname{Var}(\hat\theta)+\operatorname{Bias}(\hat\theta)^2.$$

Ejemplo: A tiene sesgo 0 y varianza 0.04; B tiene sesgo 0.1 y varianza 0.02. Sus MSE son 0.04 y 0.03, respectivamente. B tiene menor MSE aunque sea sesgado.

### 2.4 Simulación

```python
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
x = rng.normal(20, 4, size=(10000, 10))
for ddof in [0, 1]:
    estimates = x.var(axis=1, ddof=ddof)
    print(ddof, estimates.mean(), ((estimates - 16)**2).mean())
```

La varianza verdadera es 16. Esperamos que el promedio de las estimaciones con ddof=0 se aproxime a 14.4 y con ddof=1 a 16. El MSE observado puede favorecer al estimador sesgado; insesgadez no equivale a optimalidad bajo cualquier criterio.

## 3. Método de los momentos

Consiste en igualar momentos poblacionales teóricos y momentos empíricos. El momento de orden r es $E[X^r]$ y su análogo muestral es $m_r=n^{-1}\sum_i x_i^r$.

Para una distribución exponencial con tasa $\lambda$, $E[X]=1/\lambda$. Entonces:

$$\hat\lambda_{MM}=1/\bar x.$$

Para una Gamma con forma $\alpha$ y escala $\theta$:

$$E[X]=\alpha\theta,\qquad Var(X)=\alpha\theta^2.$$

Igualando media y varianza empírica (divisor n) obtenemos:

$$\hat\alpha=\bar x^2/m_2^c,\qquad \hat\theta=m_2^c/\bar x,$$

donde $m_2^c=n^{-1}\sum_i(x_i-\bar x)^2$.

Ejemplo con precipitaciones positivas simuladas [2, 4, 6, 8]: media 5, varianza con divisor n igual a 5, forma 5 y escala 1. Se requiere variabilidad positiva y media positiva.

```python
x = np.array([2, 4, 6, 8])
a = x.mean()**2 / x.var(ddof=0)
scale = x.var(ddof=0) / x.mean()
print(a, scale)
```

El método de momentos no garantiza insesgadez ni máxima eficiencia. Sirve, entre otros usos, para inicializar optimizadores.

## 4. Máxima verosimilitud (MLE)

Dado un modelo paramétrico $f(x;\theta)$ y observaciones iid, la verosimilitud es:

$$L(\theta;x)=\prod_{i=1}^n f(x_i;\theta).$$

Aquí los datos están fijos y el parámetro varía. La verosimilitud no es una distribución de probabilidad sobre el parámetro. En modelos continuos se construye con densidades, no probabilidades puntuales.

El estimador de máxima verosimilitud es:

$$\hat\theta_{MLE}=\arg\max_\theta L(\theta;x).$$

Es preferible trabajar con la log-verosimilitud porque transforma productos en sumas y evita muchos problemas de subdesbordamiento:

$$\ell(\theta;x)=\sum_i\log f(x_i;\theta).$$

Como el logaritmo es estrictamente creciente, ambos objetivos tienen el mismo máximo cuando la verosimilitud es positiva.

### 4.1 Bernoulli: demostración

Sea $X_i=1$ si llueve y 0 en caso contrario. Si $k=\sum_i x_i$:

$$L(p)=p^k(1-p)^{n-k}.$$

$$\ell(p)=k\log p+(n-k)\log(1-p).$$

Derivamos respecto a p:

$$\ell'(p)=\frac{k}{p}-\frac{n-k}{1-p}=0.$$

Multiplicando por $p(1-p)$ se obtiene $k-np=0$, por lo tanto:

$$\hat p=k/n.$$

Para $0<k<n$, la segunda derivada es negativa en todo el intervalo abierto:

$$\ell''(p)=-\frac{k}{p^2}-\frac{n-k}{(1-p)^2}<0.$$

El punto crítico es el máximo. Si k=0 o k=n, el máximo está en la frontera p=0 o p=1, respectivamente. Esto conecta con la optimización matemática: gradiente, puntos críticos y curvatura.

```python
from scipy.special import xlogy, xlog1py
from scipy.optimize import minimize_scalar

k, n = 24, 100

def loglik(p):
    return xlogy(k, p) + xlog1py(n-k, -p)

p_grid = np.linspace(0.001, 0.999, 500)
plt.plot(p_grid, loglik(p_grid))
plt.axvline(k/n, linestyle='--', label='MLE')
plt.xlabel('p')
plt.ylabel('Log-verosimilitud')
plt.legend()
plt.show()

result = minimize_scalar(lambda p: -loglik(p), bounds=(0, 1), method='bounded')
print(result.x, k/n)
```

El optimizador minimiza la log-verosimilitud negativa. En ejemplos con máximos de frontera debe comprobarse explícitamente la frontera; aquí el máximo es interior.

### 4.2 Distribución normal: demostración

Si $X_i\sim N(\mu,\sigma^2)$ iid:

$$\ell(\mu,\sigma^2)=-\frac n2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum_i(x_i-\mu)^2.$$

Al derivar respecto a $\mu$ y a $v=\sigma^2$:

$$\frac{\partial\ell}{\partial\mu}=\frac{\sum_i(x_i-\mu)}{v},\qquad \frac{\partial\ell}{\partial v}=-\frac{n}{2v}+\frac{\sum_i(x_i-\mu)^2}{2v^2}.$$

Igualando a cero se obtiene, para datos no constantes:

$$\hat\mu=\bar x,\qquad \hat\sigma^2_{MLE}=\frac1n\sum_i(x_i-\bar x)^2.$$

La varianza MLE es sesgada: su esperanza es $(n-1)\sigma^2/n$. La corrección de Bessel del módulo 3 proporciona el estimador insesgado, pero no el MLE. Si todos los datos son idénticos, no hay máximo finito con varianza estrictamente positiva.

```python
x = np.array([18, 20, 22, 24, 26])
mu, sigma = stats.norm.fit(x)
print(mu, sigma**2, x.var(ddof=1))  # 22, 8, 10
```

### 4.3 Información de Fisher (introducción)

Bajo condiciones de regularidad, la información por observación es $I(\theta)=E[(\partial_\theta\log f(X;\theta))^2]$. Para Bernoulli con $0<p<1$, $I(p)=1/[p(1-p)]$. La cota de Cramér–Rao para estimadores insesgados regulares es $1/[n I(p)]$. La proporción muestral alcanza esa cota. En modelos regulares, MLE suele ser asintóticamente normal con varianza aproximada $1/[nI(\theta)]$; no es una garantía universal, especialmente en fronteras o modelos no identificables.

## 5. Intervalos de confianza: significado

Un intervalo de confianza es un procedimiento que genera límites aleatorios $L(X)$ y $U(X)$. Un procedimiento de nivel 95% tiene cobertura del 95% (exacta o aproximada según el método y los supuestos):

$$P_\theta(L(X)\leq\theta\leq U(X))\approx0.95.$$

Después de observar los datos, el intervalo es fijo. No significa que el parámetro fijo tenga una probabilidad frecuentista de 95% de pertenecer a ese intervalo particular. Tampoco significa que el 95% de los datos individuales esté dentro de él.

| Intervalo | Objetivo |
|---|---|
| Confianza | Parámetro poblacional, por ejemplo media |
| Predicción | Una observación futura |
| Credibilidad | Probabilidad posterior sobre un parámetro bajo modelo bayesiano |

La forma estimación ± valor crítico × error estándar funciona en varios procedimientos simétricos, pero no en todos. El nivel de confianza, la variabilidad y el tamaño muestral afectan la amplitud.

## 6. Intervalo para una media con varianza conocida

Para una muestra normal iid con sigma conocida:

$$Z=\frac{\bar X-\mu}{\sigma/\sqrt n}\sim N(0,1).$$

Si $z_{1-\alpha/2}$ es el cuantil normal:

$$IC=\bar x\pm z_{1-\alpha/2}\frac{\sigma}{\sqrt n}.$$

Ejemplo: media 24 °C, sigma=5 °C y n=100, confianza 95%.

$$SE=5/10=0.5,\qquad IC=24\pm1.96(0.5)=[23.02,24.98].$$

```python
z = stats.norm.ppf(0.975)
print(24-z*0.5, 24+z*0.5)
```

Si los datos no son normales, el intervalo puede ser aproximado por el TCL bajo condiciones adecuadas. No existe una regla universal de n=30 que garantice buena aproximación.

## 7. Intervalo t de Student para una media

En la práctica sigma suele ser desconocida. Bajo normalidad iid:

$$T=\frac{\bar X-\mu}{S/\sqrt n}\sim t_{n-1}.$$

Los grados de libertad son n-1 porque la varianza se calcula después de estimar la media. La distribución t tiene colas más pesadas que la normal y converge a ella a medida que crecen sus grados de libertad.

$$IC=\bar x\pm t_{1-\alpha/2,n-1}\frac{s}{\sqrt n}.$$

Ejemplo: temperaturas [18,20,22,24,26], n=5, media=22 y s²=10. El error estándar es $\sqrt{10/5}=1.4142$. Para cuatro grados de libertad, t crítico es 2.7764. El IC 95% es aproximadamente [18.074,25.926] °C.

```python
x = np.array([18,20,22,24,26])
n = x.size
se = x.std(ddof=1)/np.sqrt(n)
critical = stats.t.ppf(0.975, df=n-1)
print(x.mean() + np.array([-1, 1])*critical*se)
```

Para datos no normales el intervalo t puede ser asintóticamente válido bajo condiciones del TCL; no es exacto en general. La dependencia temporal invalida el error estándar iid usual.

### Comparar normal y t

```python
z = np.linspace(-5, 5, 500)
plt.plot(z, stats.norm.pdf(z), label='Normal estándar')
for dfree in [2, 5, 30]:
    plt.plot(z, stats.t.pdf(z, dfree), label=f't, gl={dfree}')
plt.legend()
plt.xlabel('Estadístico estandarizado')
plt.ylabel('Densidad')
plt.show()
```

## 8. Intervalos para proporciones

Con k éxitos de n ensayos Bernoulli iid, $\hat p=k/n$ y $Var(\hat p)=p(1-p)/n$.

### 8.1 Wald

$$\hat p\pm z\sqrt{\hat p(1-\hat p)/n}.$$

Es fácil de calcular, pero tiene mala cobertura para muestras pequeñas o proporciones extremas. Incluso puede producir límites negativos o mayores que 1. Para k=0, n=10, produce [0,0], una incertidumbre artificialmente nula.

### 8.2 Wilson (recomendado como método general aproximado iid)

Se obtiene invirtiendo el estadístico de puntuación normal $|\hat p-p|\le z\sqrt{p(1-p)/n}$ y resolviendo la desigualdad cuadrática en p.

$$c=\frac{\hat p+z^2/(2n)}{1+z^2/n},\qquad h=\frac{z}{1+z^2/n}\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}.$$

El intervalo es [c-h,c+h]. Para 24 días lluviosos de 100, el IC 95% es aproximadamente [0.167,0.332]. Para 0 de 10, el límite superior es aproximadamente 0.278, no cero.

### 8.3 Clopper–Pearson

Se obtiene invirtiendo las colas binomiales. Su cobertura es al menos nominal en el modelo binomial, y puede ser conservador. SciPy implementa los tres métodos siguientes (Wilson con y sin corrección y exacto):

```python
result = stats.binomtest(24, 100)
print(result.proportion_ci(confidence_level=.95, method='wilson'))
print(result.proportion_ci(confidence_level=.95, method='exact'))
```

Ninguno corrige automáticamente la dependencia temporal ni el sesgo de selección.

## 9. Intervalo para la varianza

Bajo normalidad iid y n>=2:

$$\frac{(n-1)S^2}{\sigma^2}\sim\chi^2_{n-1}.$$

Despejando sigma² obtenemos:

$$IC=\left[\frac{(n-1)s^2}{\chi^2_{1-\alpha/2,n-1}},\frac{(n-1)s^2}{\chi^2_{\alpha/2,n-1}}\right].$$

Observa que los cuantiles aparecen invertidos debido a la relación recíproca. El intervalo es asimétrico. Para obtener un intervalo de sigma, toma las raíces cuadradas de ambos límites.

```python
x = np.array([18,20,22,24,26])
df = len(x)-1
numerator = df*x.var(ddof=1)
print(numerator / stats.chi2.ppf([.975,.025], df))
```

Este intervalo es especialmente sensible a desviaciones de normalidad; no se debe aplicar sin evaluar el modelo.

## 10. Diferencia entre dos medias: intervalo de Welch

Para dos muestras independientes, con varianzas posiblemente diferentes, estimamos $\Delta=\mu_1-\mu_2$ con $\bar x_1-\bar x_2$.

$$SE=\sqrt{s_1^2/n_1+s_2^2/n_2}.$$

$$\nu\approx\frac{(s_1^2/n_1+s_2^2/n_2)^2}{(s_1^2/n_1)^2/(n_1-1)+(s_2^2/n_2)^2/(n_2-1)}.$$

$$IC=\bar x_1-\bar x_2\pm t_{1-\alpha/2,\nu}SE.$$

Si las observaciones son pareadas, se analiza la diferencia dentro de cada par, no dos grupos independientes. Para datos meteorológicos, temperaturas de dos estaciones el mismo día pueden estar correlacionadas. Este ejemplo se practica con datos sintéticos independientes antes de usarlo en datos reales.

## 11. Implementación reutilizable: `src/inference.py`

Copia el siguiente bloque completo. Las funciones rechazan datos no finitos y no eliminan silenciosamente valores faltantes; realiza la limpieza explícitamente en el Notebook. Los intervalos devuelven una tupla (estimación, inferior, superior).

```python
import numpy as np
from scipy import stats
from scipy.special import xlogy, xlog1py


def _sample(values, minimum=2):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size < minimum or not np.isfinite(x).all():
        raise ValueError('Se requiere una muestra unidimensional finita')
    return x


def _alpha(confidence):
    if not 0 < confidence < 1:
        raise ValueError('confidence debe estar entre 0 y 1')
    return 1-confidence


def bernoulli_mle(values):
    x = _sample(values, minimum=1)
    if not np.isin(x, [0, 1]).all():
        raise ValueError('Se requieren ceros y unos')
    return float(x.mean())


def bernoulli_loglik(p, values):
    x = _sample(values, minimum=1)
    if not 0 <= p <= 1:
        raise ValueError('p debe estar entre 0 y 1')
    bernoulli_mle(x)  # valida la codificación binaria
    # El conteo exacto evita errores de redondeo en las fronteras.
    k = int(x.sum())
    return float(xlogy(k, p) + xlog1py(len(x)-k, -p))


def mean_ci_t(values, confidence=.95):
    x = _sample(values)
    alpha = _alpha(confidence)
    m = x.mean()
    s = x.std(ddof=1)
    if s == 0:
        raise ValueError('La muestra debe tener variabilidad positiva')
    h = stats.t.isf(alpha/2, len(x)-1)*s/np.sqrt(len(x))
    return float(m), float(m-h), float(m+h)


def proportion_ci_wilson(k, n, confidence=.95):
    alpha = _alpha(confidence)
    if not isinstance(n, (int, np.integer)) or not isinstance(k, (int, np.integer)) or not 0 <= k <= n or n < 1:
        raise ValueError('Se requiere 0 <= k <= n, con n entero positivo')
    p = k/n
    z = stats.norm.isf(alpha/2)
    den = 1+z*z/n
    c = (p+z*z/(2*n))/den
    h = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return p, max(0., float(c-h)), min(1., float(c+h))


def variance_ci_normal(values, confidence=.95):
    x = _sample(values)
    alpha = _alpha(confidence)
    s2 = x.var(ddof=1)
    if s2 == 0:
        raise ValueError('La muestra debe tener variabilidad positiva')
    df = len(x)-1
    return float(s2), float(df*s2/stats.chi2.isf(alpha/2, df)), float(df*s2/stats.chi2.ppf(alpha/2, df))


def mean_difference_ci_welch(first, second, confidence=.95):
    x, y = _sample(first), _sample(second)
    alpha = _alpha(confidence)
    a, b = x.var(ddof=1)/len(x), y.var(ddof=1)/len(y)
    if a+b == 0:
        raise ValueError('Se requiere variabilidad positiva')
    df = (a+b)**2/(a*a/(len(x)-1)+b*b/(len(y)-1))
    delta = x.mean()-y.mean()
    h = stats.t.isf(alpha/2, df)*np.sqrt(a+b)
    return float(delta), float(delta-h), float(delta+h)
```

## 12. Pruebas unitarias: `tests/test_inference.py`

Desde la raíz del repositorio, ejecuta `python -m pytest tests/test_inference.py -q` después de copiar los bloques en los archivos indicados. Comparamos contra SciPy y verificamos casos de frontera.

```python
import numpy as np
import pytest
from scipy import stats
from src.inference import (
    bernoulli_mle, bernoulli_loglik, mean_ci_t,
    proportion_ci_wilson, variance_ci_normal,
    mean_difference_ci_welch,
)


def test_bernoulli():
    assert bernoulli_mle([0, 1, 1, 0]) == .5


def test_loglik():
    assert bernoulli_loglik(.5, [0, 1]) == pytest.approx(2*np.log(.5))


def test_boundary():
    assert bernoulli_loglik(0, [0, 0]) == 0
    assert bernoulli_loglik(1, [0, 0]) == -np.inf


def test_mean_interval():
    x = np.array([18, 20, 22, 24, 26])
    expected = stats.t.interval(.95, 4, loc=x.mean(), scale=stats.sem(x))
    assert mean_ci_t(x)[1:] == pytest.approx(expected)


@pytest.mark.parametrize('k,n', [(24,100), (0,10), (10,10)])
def test_wilson(k,n):
    expected = stats.binomtest(k,n).proportion_ci(method='wilson')
    assert proportion_ci_wilson(k,n)[1:] == pytest.approx(tuple(expected))


def test_variance():
    assert variance_ci_normal([18,20,22,24,26])[0] == 10
    _, lo, hi = variance_ci_normal([18,20,22,24,26])
    assert 0 < lo < 10 < hi


def test_welch():
    x, y = [1,2,4,5], [2,4,6,9,12]
    expected = stats.ttest_ind(x,y,equal_var=False).confidence_interval()
    assert mean_difference_ci_welch(x,y)[1:] == pytest.approx(tuple(expected))


@pytest.mark.parametrize('bad', [[1], [1,np.nan], [2,2]])
def test_invalid(bad):
    with pytest.raises(ValueError):
        mean_ci_t(bad)
```

## 13. Simulación de cobertura de intervalos

La mejor manera de comprender el nivel de confianza es repetir el experimento bajo un modelo con parámetro conocido. Generaremos 5000 muestras normales iid con media 22 y desviación estándar 4. Cada muestra contiene 20 observaciones.

```python
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

rng = np.random.default_rng(2026)
B, n, mu, sigma = 5000, 20, 22, 4
x = rng.normal(mu, sigma, size=(B,n))
means = x.mean(axis=1)
se = x.std(axis=1, ddof=1)/np.sqrt(n)
critical = stats.t.ppf(.975, n-1)
lo, hi = means-critical*se, means+critical*se
covered = (lo <= mu) & (mu <= hi)
print('Cobertura:', covered.mean())
print('Error Monte Carlo:', np.sqrt(covered.mean()*(1-covered.mean())/B))

fig, ax = plt.subplots(figsize=(9,6))
for i in range(50):
    ax.plot([lo[i],hi[i]], [i,i], color='tab:blue' if covered[i] else 'tab:red')
    ax.plot(means[i], i, '.', color='black')
ax.axvline(mu, linestyle='--', color='black', label='Media verdadera')
ax.set(xlabel='Temperatura (°C)', ylabel='Muestra', title='50 intervalos t al 95%')
ax.legend()
plt.show()
```

Cada segmento es un intervalo diferente. Algunos no contienen 22. Esperamos alrededor de 95% de cobertura en el total de repeticiones, no exactamente 95% en cada simulación. Con B=5000, el error Monte Carlo esperado cerca de 0.95 es 0.0031.

### 13.1 Comparar Wilson y Wald cerca de la frontera

```python
p, n, B = .05, 20, 10000
k = rng.binomial(n,p,size=B)
phat = k/n
z = stats.norm.ppf(.975)
h = z*np.sqrt(phat*(1-phat)/n)
wald = ((phat-h <= p) & (p <= phat+h)).mean()
den = 1+z*z/n
c = (phat+z*z/(2*n))/den
h = z*np.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/den
wilson = ((c-h <= p) & (p <= c+h)).mean()
print('Wald:', wald, 'Wilson:', wilson)
```

La discreción binomial hace que la cobertura cambie con p y n; Wilson tampoco garantiza exactamente 95% para todos los casos. Repite para p=.5 y tamaños mayores.

## 14. Dependencia temporal y validez de la inferencia

Para una serie estacionaria débil con autocovarianza $\gamma_h$:

$$Var(\bar X)=\frac{1}{n^2}\left[n\gamma_0+2\sum_{h=1}^{n-1}(n-h)\gamma_h\right].$$

Si las autocovarianzas son positivas, el error estándar iid puede subestimar la incertidumbre. En un proceso AR(1) estacionario con autocorrelación $\rho$, para n grande y $|\rho|<1$, se obtiene aproximadamente:

$$Var(\bar X)\approx\frac{\gamma_0}{n}\frac{1+\rho}{1-\rho}.$$

Así, con rho=0.8, la varianza de la media es aproximadamente nueve veces la iid y su error estándar tres veces mayor. Esta fórmula no es una corrección universal para cualquier serie meteorológica.

### Simulación comparativa

```python
rng = np.random.default_rng(42)
B, n, rho = 3000, 100, .8
x = np.empty((B,n))
x[:,0] = rng.normal(size=B)
for j in range(1,n):
    x[:,j] = rho*x[:,j-1] + np.sqrt(1-rho**2)*rng.normal(size=B)
means = x.mean(axis=1)
h = stats.t.ppf(.975,n-1)*x.std(axis=1,ddof=1)/np.sqrt(n)
print('Cobertura ingenua:', (np.abs(means)<=h).mean())
print('Varianza empírica de medias:', means.var(ddof=1))
```

El proceso tiene varianza marginal 1 y media 0. Los intervalos t ingenuos normalmente presentan cobertura muy inferior a 95%. En el módulo 11 estudiaremos bootstrap por bloques. Otros enfoques incluyen errores estándar HAC y modelos de series temporales, con supuestos propios. Las tendencias, la estacionalidad, los datos faltantes y la dependencia espacial requieren análisis adicional.

## 15. Laboratorio: inferencia con `weatherAUS.csv`

Crea `notebooks/08_inferencia_estadistica.ipynb`. Ejecuta desde la carpeta notebooks o desde la raíz del proyecto; este bloque admite ambas ubicaciones. Conservamos el CSV original. Las conclusiones numéricas dependen de tu versión del dataset.

```python
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

root = Path.cwd()
if root.name == 'notebooks':
    root = root.parent
sys.path.insert(0, str(root))
from src.inference import mean_ci_t, proportion_ci_wilson, variance_ci_normal, bernoulli_mle

weather = pd.read_csv(root/'data/raw/weatherAUS.csv', parse_dates=['Date'])
print(weather.shape)
print(weather[['Date','Location','MaxTemp','RainTomorrow']].isna().sum())
print('Duplicados localidad-fecha:', weather.duplicated(['Location','Date']).sum())
if weather.duplicated(['Location','Date']).any():
    raise ValueError('Revisar registros duplicados antes de continuar')
```

### 15.1 Definir la población de referencia

Para un experimento controlado, consideramos los registros válidos de temperatura máxima de Sydney como una población finita accesible. Su media exacta se conoce; podremos evaluar la cobertura de intervalos construidos a partir de muestras con reemplazo. Esto no permite inferir directamente la temperatura futura ni todo el clima australiano.

```python
station = weather.loc[weather['Location'].eq('Sydney')].sort_values('Date')
frame = station['MaxTemp'].dropna().to_numpy()
if len(frame) < 2:
    raise ValueError('Se necesitan al menos dos registros válidos')
print('N:',len(frame),'media del marco:', frame.mean())
rng = np.random.default_rng(42)
sample = rng.choice(frame, size=100, replace=True)
print('Estimación e IC t aproximado:', mean_ci_t(sample))
```

Cada extracción con reemplazo del marco fijo es independiente por diseño, aunque los registros originales sean temporalmente dependientes. La normalidad no está garantizada, por lo que el IC t aquí es aproximado. Si se muestrea sin reemplazo, la corrección por población finita del módulo 7 es pertinente.

### 15.2 Evaluar cobertura sobre el marco real

```python
B, n = 3000, 100
samples = rng.choice(frame, size=(B,n), replace=True)
means = samples.mean(axis=1)
h = stats.t.ppf(.975,n-1)*samples.std(axis=1,ddof=1)/np.sqrt(n)
coverage = (np.abs(means-frame.mean()) <= h).mean()
print('Cobertura empírica:', coverage)
```

Compara n=10, 30, 100 y 300. Distingue el comportamiento de este marco empírico de la simulación normal exacta del apartado 13.

### 15.3 Estimar la proporción de lluvia

```python
rain_frame = station['RainTomorrow'].dropna().map({'No':0,'Yes':1})
if rain_frame.isna().any() or rain_frame.empty:
    raise ValueError('Revisar etiquetas de lluvia')
print('Proporción exacta del marco:',rain_frame.mean())
rain_sample = rng.choice(rain_frame.to_numpy(), size=100, replace=True)
k = int(rain_sample.sum())
print('MLE:', bernoulli_mle(rain_sample))
print('Wilson:', proportion_ci_wilson(k,len(rain_sample)))
print('Exacto:', stats.binomtest(k,len(rain_sample)).proportion_ci(method='exact'))
```

El denominador excluye registros cuya etiqueta es desconocida. No equivale necesariamente a la proporción de todos los días del período; los faltantes podrían estar asociados con la lluvia.

### 15.4 Comparar localidades sin confundir descripción e inferencia

```python
summary = weather.groupby('Location')['MaxTemp'].agg(['count','mean','std'])
summary = summary.sort_values('mean',ascending=False)
print(summary.head(10))
```

Esta tabla es descriptiva. No añadimos intervalos iid a los registros originales porque no se ha modelado su dependencia temporal, ni afirmamos que las diferencias sean causales. Las localidades pueden tener períodos de observación distintos. Para una comparación climática, define período común, estacionalidad y diseño inferencial antes de construir intervalos.

### 15.5 Explorar autocorrelación de un día

```python
series = station.set_index('Date')['MaxTemp'].sort_index().asfreq('D')
pairs = pd.concat([series.rename('today'), series.shift(1).rename('previous')],axis=1).dropna()
print('Pares consecutivos válidos:', len(pairs))
print('Correlación de rezago 1:', pairs['today'].corr(pairs['previous']))
```

Reindexar a frecuencia diaria evita confundir el registro anterior disponible con el día anterior cuando hay fechas ausentes. La correlación puede incluir estacionalidad y tendencia, por lo que no identifica por sí sola un proceso AR(1).

### 15.6 Ajustar una distribución gamma a precipitaciones positivas

```python
positive = station.loc[station['Rainfall']>0,'Rainfall'].dropna().to_numpy()
if len(positive)<2 or positive.var()==0:
    raise ValueError('Se requiere variabilidad en precipitaciones positivas')
mean, var = positive.mean(), positive.var(ddof=0)
mm = (mean**2/var,var/mean)
a, loc, scale = stats.gamma.fit(positive,floc=0)
print('Momentos (forma, escala):',mm)
print('MLE (forma, escala):',a,scale)
```

Estamos ajustando la distribución condicional a lluvia positiva, no a todos los días. El ajuste es descriptivo de un modelo candidato; la dependencia y la estacionalidad pueden invalidar la interpretación iid de la verosimilitud y sus intervalos.

### 15.7 Exportar resultados

```python
output = root/'results/tables'
output.mkdir(parents=True, exist_ok=True)
summary.to_csv(output/'08_resumen_temperaturas.csv')
m, lower, upper = mean_ci_t(sample)
pd.DataFrame([{'estimand':'media de registros validos de Sydney',
               'design':'muestreo con reemplazo del marco fijo',
               'n':len(sample),'confidence':.95,'estimate':m,
               'lower':lower,'upper':upper}]).to_csv(output/'08_ic_media.csv',index=False)
```

## 16. Ejercicios propuestos

1. Explica la diferencia entre parámetro, estimador y estimación para RainTomorrow.
2. Un estimador tiene esperanza 12 y el parámetro es 10. Su varianza es 3. Calcula sesgo y MSE.
3. Para una muestra exponencial [2,4,6,8], calcula la tasa por momentos.
4. Obtén el MLE de p para 7 días lluviosos de 20 y escribe la log-verosimilitud.
5. Para [18,20,22,24,26], calcula la varianza MLE y la varianza insesgada.
6. Calcula el IC normal al 95% para media 30, sigma=6 y n=36.
7. Calcula el IC t al 99% para las cinco temperaturas del ejercicio 5.
8. Compara Wald, Wilson y exacto para cero éxitos de diez ensayos.
9. Calcula el IC al 95% de la varianza de las temperaturas del ejercicio 5.
10. Compara dos muestras independientes [18,20,22,24] y [20,24,28,32] mediante el IC de Welch.
11. Simula cobertura de intervalos t con muestras AR(1) para rho=0, .3, .8. Interpreta.
12. Repite el experimento de muestreo de Sydney en Melbourne. Explica qué población representa el IC y por qué no es automáticamente un intervalo para el clima futuro.

## 17. Soluciones

1. Parámetro: proporción de lluvia del proceso o población definida; estimador: proporción de éxitos en la muestra aleatoria; estimación: su valor numérico observado.
2. Sesgo = 2; MSE = 3+2²=7.
3. Media=5; tasa=0.2.
4. p=0.35; log-verosimilitud = 7 log(p)+13 log(1-p). Su máximo se alcanza en 0.35.
5. Suma de cuadrados=40; MLE=8; insesgada=10.
6. SE=1; IC=[28.04,31.96].
7. Usa `mean_ci_t([18,20,22,24,26], confidence=.99)`. t crítico≈4.6041; IC≈[15.489,28.511]. El aumento de confianza amplía el intervalo.
8. Wald=[0,0]; Wilson≈[0,0.278]; exacto≈[0,0.308]. El intervalo degenerado de Wald no refleja la incertidumbre.
9. `variance_ci_normal([18,20,22,24,26])`; límites aproximadamente [3.59,82.57] °C².
10. `mean_difference_ci_welch([18,20,22,24],[20,24,28,32])`. Diferencia=-5; el intervalo incluye 0. Esto no demuestra igualdad de medias.
11. Cambia rho en la simulación del apartado 14 y reinicia la semilla para facilitar la comparación. A mayor dependencia positiva, menor cobertura esperada de los intervalos ingenuos. Con rho=0 se aproxima a 95%.
12. Sustituye Sydney por Melbourne en el apartado 15.1, repite 15.2 y registra la cobertura. El estimando es la media de los registros válidos del marco fijo de Melbourne; extrapolar requiere un modelo y supuestos adicionales.

## 18. Buenas prácticas y errores frecuentes

- No confundir dispersión individual con error estándar de un estimador.
- No interpretar un IC frecuentista como una probabilidad posterior.
- No utilizar automáticamente el intervalo normal para proporciones pequeñas.
- No asumir independencia por tener muchas filas.
- No confundir la varianza MLE con la varianza insesgada.
- No reportar intervalos sin especificar estimando, diseño, método y nivel de confianza.
- No seleccionar únicamente intervalos favorables a una hipótesis.
- Reportar unidades, denominadores válidos, semillas y versiones de bibliotecas.

## 19. Estructura actualizada

```text
estadistica-computacional/
├── data/raw/weatherAUS.csv
├── docs/08_inferencia_estadistica.md
├── notebooks/08_inferencia_estadistica.ipynb
├── src/
│   ├── __init__.py
│   └── inference.py
├── tests/test_inference.py
└── results/tables/
```

Conserva todos los módulos anteriores. Los archivos Python y Notebook son bloques de código de esta guía para incorporar al repositorio; no se distribuyen como archivos separados.

## 20. Bibliografía y siguiente módulo

- [OpenIntro Statistics](https://www.openintro.org/book/os/): inferencia, intervalos y muestreo.
- [NIST Engineering Statistics Handbook](https://www.itl.nist.gov/div898/handbook/): fundamentos y métodos estadísticos.
- [SciPy Statistics](https://docs.scipy.org/doc/scipy/reference/stats.html): distribuciones, estimación e intervalos.

**Módulo 9:** pruebas de hipótesis, errores tipo I y II, valor p, potencia estadística, pruebas paramétricas y no paramétricas, tamaño del efecto y comparaciones múltiples.
