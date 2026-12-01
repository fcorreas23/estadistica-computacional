# Estadística computacional para ciencia de datos

## Módulo 6 — Distribuciones de probabilidad

**Nivel:** universitario / magíster.  
**Dataset:** [Rain in Australia — Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), `weatherAUS.csv`.  
**Requisitos:** módulos 1–5, álgebra, nociones de integrales y Python.

> Objetivo: pasar de eventos individuales a modelos completos de incertidumbre; comprender sus parámetros, calcular probabilidades, simular datos y evaluar si un modelo es adecuado para una variable meteorológica.

## 1. Variables aleatorias y distribuciones

Una variable aleatoria $X$ es una función que asigna un número real a cada resultado elemental de un experimento. Una distribución describe cómo se reparte la probabilidad entre sus posibles valores. No es lo mismo que un histograma: el histograma describe una muestra; la distribución es un modelo probabilístico (o una distribución empírica si asignamos masa a las observaciones).

Ejemplo: $X=1$ si llueve mañana y $X=0$ si no llueve. El evento lluvia se convierte en un valor numérico, y su distribución queda determinada por $p=P(X=1)$.

| Concepto | Discreta | Continua |
|---|---|---|
| Valores posibles | Conjunto contable | Intervalos reales |
| Función principal | PMF: masa | PDF: densidad |
| Probabilidad puntual | Puede ser positiva | Cero si tiene densidad |
| Ejemplo | Número de días lluviosos | Temperatura máxima |

También existen distribuciones mixtas, como una precipitación con masa positiva en cero y una componente continua para cantidades positivas.

## 2. PMF, PDF, CDF y cuantiles

### 2.1. Función de masa (PMF)

Para una variable discreta, $p_X(x)=P(X=x)$, con $p_X(x)\geq0$ y $\sum_x p_X(x)=1$. Para un conjunto $A$, $P(X\in A)=\sum_{x\in A}p_X(x)$.

### 2.2. Función de densidad (PDF)

Para una variable absolutamente continua, $f_X(x)\geq0$ y

$$\int_{-\infty}^{\infty} f_X(x)\,dx=1.$$

$$P(a<X<b)=\int_a^b f_X(x)\,dx.$$

La altura de la densidad no es una probabilidad. Puede superar 1; es el área bajo la curva la que representa probabilidad. Sus unidades son las inversas de las unidades de X. Por ejemplo, para temperatura la densidad se expresa en $1/°C$.

### 2.3. Función de distribución acumulada (CDF)

$$F_X(t)=P(X\leq t).$$

Es no decreciente, continua por la derecha y tiene límites 0 y 1. En una variable discreta se obtiene sumando masas; en una variable con densidad se obtiene integrando desde menos infinito hasta t.

Para cualquier distribución, $P(a<X\leq b)=F(b)-F(a)$. En una variable discreta hay que respetar los extremos: $P(a\leq X\leq b)=F(b)-F(a^-)$.

### 2.4. Supervivencia y cuantiles

$S(t)=P(X>t)=1-F(t)$. El cuantil de nivel q se define como $Q(q)=\inf\{x:F(x)\geq q\}$ para $0<q<1$. En SciPy, `sf` calcula la supervivencia directamente y suele ser más estable que restar `1-cdf` en colas extremas; `ppf` calcula cuantiles.

```python
from scipy import stats

model = stats.binom(n=5, p=0.2)
print(model.pmf(2))      # exactamente 2
print(model.cdf(2))      # hasta 2
print(model.sf(2))       # más de 2
print(model.ppf(0.95))   # cuantil 95%
```

## 3. Esperanza, varianza y transformación

La esperanza es un promedio ponderado por probabilidades, no necesariamente un valor posible de X.

$$E[X]=\sum_x xp_X(x)\quad\text{o}\quad E[X]=\int x f_X(x)\,dx.$$

$$\operatorname{Var}(X)=E[(X-\mu)^2]=E[X^2]-E[X]^2.$$

La segunda igualdad se deduce expandiendo el cuadrado y usando $E[X]=\mu$. Las expresiones requieren momentos finitos.

Para constantes a y b: $E[aX+b]=aE[X]+b$ y $\operatorname{Var}(aX+b)=a^2\operatorname{Var}(X)$. Para dos variables con segundos momentos finitos:

$$\operatorname{Var}(X+Y)=\operatorname{Var}(X)+\operatorname{Var}(Y)+2\operatorname{Cov}(X,Y).$$

La independencia implica covarianza cero, pero el recíproco no es general. Esta identidad explica por qué sumar días meteorológicos dependientes no equivale a sumar varianzas independientes.

Ejemplo manual: X toma valores 0, 1, 2 con probabilidades 0.5, 0.3, 0.2. Entonces $E[X]=0.7$, $E[X^2]=1.1$ y $\operatorname{Var}(X)=1.1-0.49=0.61$.

```python
import numpy as np
x = np.array([0, 1, 2])
p = np.array([.5, .3, .2])
mu = np.sum(x*p)
var = np.sum((x-mu)**2*p)
print(mu, var)
```

## 4. Distribución Bernoulli

Un ensayo con dos resultados, éxito (1) y fracaso (0), con probabilidad p de éxito.

$$P(X=x)=p^x(1-p)^{1-x},\quad x\in\{0,1\}.$$

$$E[X]=p,\qquad \operatorname{Var}(X)=p(1-p).$$

Demostración: $E[X]=0(1-p)+1p=p$; como $X^2=X$, $E[X^2]=p$, por lo tanto la varianza es $p-p^2$.

Ejemplo: si p=0.2, la esperanza es 0.2 y la varianza 0.16. No significa que un día pueda tener 0.2 ocurrencias de lluvia.

```python
rng = np.random.default_rng(42)
x = rng.binomial(1, .2, size=10000)
print(x.mean(), x.var(ddof=0))
print(stats.bernoulli(.2).pmf([0,1]))
```

## 5. Distribución binomial

Sea $X=\sum_{i=1}^n X_i$, donde los ensayos Bernoulli son independientes y tienen la misma probabilidad p. Entonces $X\sim\operatorname{Binomial}(n,p)$.

$$P(X=k)=\binom nk p^k(1-p)^{n-k},\qquad k=0,\ldots,n.$$

$$E[X]=np,\qquad \operatorname{Var}(X)=np(1-p).$$

La combinación cuenta las formas de ubicar k éxitos entre n ensayos. Cada secuencia tiene probabilidad $p^k(1-p)^{n-k}$ por independencia. La esperanza y varianza se deducen de la suma de Bernoulli independientes.

Ejemplo: en cinco días hipotéticos independientes con p=0.2, la probabilidad de exactamente dos días de lluvia es $10(0.2)^2(0.8)^3=0.2048$. La de al menos uno es $1-0.8^5=0.67232$.

```python
from math import comb
n, p, k = 5, .2, 2
print(comb(n,k)*p**k*(1-p)**(n-k))
print(stats.binom.pmf(k,n,p))
print(stats.binom.sf(0,n,p))
```

**Advertencia meteorológica:** los días consecutivos no necesariamente son independientes y p puede variar por mes y localidad. La binomial es aquí un modelo de referencia; no asumir que predice adecuadamente el número de días de lluvia sin evaluación.

## 6. Distribución Poisson

Describe conteos no negativos. En un proceso homogéneo de Poisson, los incrementos son independientes y la tasa es constante; el parámetro $\lambda$ es el número esperado de eventos en el intervalo considerado.

$$P(X=k)=e^{-\lambda}\frac{\lambda^k}{k!},\quad k=0,1,\ldots.$$

$$E[X]=\operatorname{Var}(X)=\lambda.$$

Si se espera un promedio de 3 eventos por intervalo, $P(X=0)=e^{-3}\approx0.0498$ y $P(X=2)=e^{-3}9/2\approx0.2240$.

```python
print(stats.poisson.pmf([0,2], mu=3))
print(stats.poisson.sf(5, mu=3))
```

La binomial converge a Poisson cuando n aumenta, p disminuye y np tiende a una constante. No aplicar Poisson automáticamente a milímetros de lluvia (no son conteos) ni a un conteo acotado de días lluviosos. Si la varianza supera claramente la media, investigar heterogeneidad, dependencia y modelos como binomial negativa.

## 7. Distribución uniforme continua

Para $X\sim U(a,b)$, con a<b, $f(x)=1/(b-a)$ dentro de [a,b] y cero fuera.

$$E[X]=(a+b)/2,\quad \operatorname{Var}(X)=(b-a)^2/12.$$

Dentro del intervalo, $F(x)=(x-a)/(b-a)$. Ejemplo: $U(10,30)$ tiene $P(15<X<20)=5/20=0.25$.

```python
u = stats.uniform(loc=10, scale=20)
print(u.cdf(20)-u.cdf(15))
```

En SciPy, `scale` es b-a, no b. La uniforme es útil para generar números aleatorios e introducir el muestreo por transformación inversa: si U es uniforme en (0,1), $X=Q(U)$ sigue la distribución cuya función cuantil es Q.

## 8. Distribución normal

$$X\sim N(\mu,\sigma^2),\qquad f(x)=\frac{1}{\sigma\sqrt{2\pi}}\exp\left[-\frac{(x-\mu)^2}{2\sigma^2}\right].$$

La media determina el centro y la desviación estándar determina la dispersión; $\sigma>0$. La distribución es simétrica, unimodal y tiene soporte en todos los reales. Media, mediana y moda coinciden.

### 8.1. Estandarización

$$Z=\frac{X-\mu}{\sigma}\sim N(0,1).$$

Si $X\sim N(22,4^2)$, entonces $P(X>30)=P(Z>2)\approx0.02275$. El intervalo de 18 a 26 contiene aproximadamente 68.27% de la probabilidad. La regla 68–95–99.7 corresponde a uno, dos y tres desvíos estándar bajo normalidad.

```python
normal = stats.norm(loc=22, scale=4)
print(normal.sf(30))
print(normal.cdf(26)-normal.cdf(18))
print(normal.ppf([.025,.975]))
```

En `stats.norm`, `scale` es la desviación estándar, no la varianza. Las temperaturas pueden aproximarse a una normal dentro de una localidad y estación del año, pero mezclar estaciones puede generar asimetría o multimodalidad.

### 8.2. Teorema central del límite (introducción)

Para variables iid con media finita y varianza finita positiva, la media muestral estandarizada converge en distribución a la normal estándar cuando n crece:

$$\frac{\bar X-\mu}{\sigma/\sqrt n}\xrightarrow{d}N(0,1).$$

No afirma que los datos originales se vuelvan normales. Tampoco garantiza que n=30 sea suficiente en cualquier caso. La dependencia temporal requiere condiciones adicionales.

```python
import matplotlib.pyplot as plt
rng = np.random.default_rng(42)
for n in [1, 5, 30, 100]:
    samples = rng.exponential(scale=4, size=(5000,n))
    z = (samples.mean(axis=1)-4)/(4/np.sqrt(n))
    plt.figure()
    plt.hist(z, bins=45, density=True, alpha=.6)
    grid = np.linspace(-4,5,300)
    plt.plot(grid,stats.norm.pdf(grid))
    plt.title(f'Medias estandarizadas: n={n}')
    plt.show()
```

## 9. Distribución exponencial

Para tasa $\lambda>0$, $f(t)=\lambda e^{-\lambda t}$ si $t\geq0$ y cero fuera.

$$F(t)=1-e^{-\lambda t},\quad E[T]=1/\lambda,\quad \operatorname{Var}(T)=1/\lambda^2.$$

Modela tiempos de espera en un proceso homogéneo de Poisson. Tiene propiedad de falta de memoria: $P(T>s+t\mid T>s)=P(T>t)$ para s,t no negativos. Se obtiene dividiendo las supervivencias $e^{-\lambda(s+t)}/e^{-\lambda s}$.

Si el tiempo medio es 4 horas, $P(T>8)=e^{-2}\approx0.1353$.

```python
exp = stats.expon(scale=4)
print(exp.sf(8))
```

La escala es 1/tasa. Los intervalos entre lluvias reales pueden depender de la temporada y de la duración de episodios secos; además los registros diarios discretizan el tiempo.

## 10. Distribución gamma

Para forma $\alpha>0$ y escala $\theta>0$:

$$f(x)=\frac{x^{\alpha-1}e^{-x/\theta}}{\Gamma(\alpha)\theta^\alpha},\qquad x>0.$$

$$E[X]=\alpha\theta,\quad \operatorname{Var}(X)=\alpha\theta^2.$$

La función gamma es $\Gamma(a)=\int_0^\infty t^{a-1}e^{-t}dt$; para enteros positivos $\Gamma(n)=(n-1)!$. La exponencial es el caso $\alpha=1$. Una parametrización alternativa usa tasa $\beta=1/\theta$; no confundir ambas.

Ejemplo: forma 2, escala 3 mm: media 6 mm y varianza 18 mm². Es candidata para cantidades de precipitación positivas; no representa por sí sola los ceros.

```python
gamma = stats.gamma(a=2, scale=3)
print(gamma.mean(), gamma.var(), gamma.sf(10))
```

### 10.1. Modelo de precipitación en dos partes

Sea $p=P(R>0)$ y $Y\sim\operatorname{Gamma}(\alpha,\theta)$ para las cantidades positivas. Entonces P(R=0)=1-p y para r>0:

$$F_R(r)=1-p+pF_Y(r).$$

$$E[R]=p\alpha\theta,$$
$$\operatorname{Var}(R)=p\alpha\theta^2+p(1-p)(\alpha\theta)^2.$$

La varianza se deriva usando $E[R^2]=pE[Y^2]$. No es una gamma simple ni una PDF continua en todo el soporte. Si p=.3 y Y tiene media 6, la precipitación media incluyendo días secos es 1.8 mm. El criterio R>0 no necesariamente coincide con la definición de `RainToday` del dataset.

## 11. Distribuciones t de Student y chi-cuadrado

### 11.1. Chi-cuadrado

Si $Z_i$ son normales estándar independientes, $V=\sum_{i=1}^\nu Z_i^2\sim\chi^2_\nu$. Tiene soporte no negativo, media $\nu$ y varianza $2\nu$. Es una gamma con forma $\nu/2$ y escala 2. Bajo muestreo iid normal, $(n-1)S^2/\sigma^2\sim\chi^2_{n-1}$.

### 11.2. t de Student

Si Z es normal estándar y V es chi-cuadrado con $\nu$ grados de libertad, independientes:

$$T=\frac{Z}{\sqrt{V/\nu}}\sim t_\nu.$$

Tiene colas más pesadas que la normal, media 0 si $\nu>1$ y varianza $\nu/(\nu-2)$ si $\nu>2$. Bajo observaciones iid normales, $(\bar X-\mu)/(S/\sqrt n)$ tiene distribución t con n-1 grados de libertad. Se aproxima a la normal cuando aumentan los grados de libertad.

```python
print(stats.t.ppf(.975, df=9))      # aprox. 2.262
print(stats.norm.ppf(.975))         # aprox. 1.960
print(stats.chi2.ppf([.025,.975], df=9))
```

Estas distribuciones serán fundamentales en los módulos de inferencia y pruebas de hipótesis; no se deben ajustar automáticamente a cualquier variable meteorológica.

## 12. Comparación de distribuciones

| Modelo | Parámetros | Esperanza | Varianza | Uso ilustrativo |
|---|---|---|---|---|
| Bernoulli | p | p | p(1-p) | Lluvia sí/no |
| Binomial | n,p | np | np(1-p) | Días de lluvia independientes |
| Poisson | lambda | lambda | lambda | Conteo de eventos |
| Uniforme | a,b | (a+b)/2 | (b-a)²/12 | Simulación básica |
| Normal | mu,sigma | mu | sigma² | Temperatura en grupo homogéneo |
| Exponencial | lambda | 1/lambda | 1/lambda² | Espera idealizada |
| Gamma | alpha,theta | alpha theta | alpha theta² | Lluvia positiva |
| t | nu | 0 si nu>1 | nu/(nu-2) si nu>2 | Inferencia de media |
| Chi-cuadrado | nu | nu | 2nu | Inferencia de varianza |

## 13. Laboratorio: visualizar distribuciones y simular

Ejecutar en `notebooks/06_distribuciones_probabilidad.ipynb`. Cada figura compara modelos teóricos, no datos meteorológicos reales.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

rng = np.random.default_rng(42)
figdir = Path('../results/figures')
figdir.mkdir(parents=True, exist_ok=True)

for n,p in [(10,.2),(10,.5),(30,.2)]:
    k = np.arange(n+1)
    plt.plot(k, stats.binom.pmf(k,n,p), 'o-', label=f'n={n}, p={p}')
plt.xlabel('Número de éxitos'); plt.ylabel('Masa'); plt.legend()
plt.show()

x = np.linspace(-10,50,600)
for mu,sigma in [(20,3),(20,7),(30,3)]:
    plt.plot(x,stats.norm.pdf(x,mu,sigma),label=f'mu={mu}, sigma={sigma}')
plt.legend(); plt.xlabel('x'); plt.ylabel('Densidad'); plt.show()

x = np.linspace(.01,30,500)
for a in [.5,1,2,5]:
    plt.plot(x,stats.gamma.pdf(x,a,scale=2),label=f'forma={a}')
plt.legend(); plt.xlabel('x'); plt.ylabel('Densidad'); plt.show()

x = np.linspace(-5,5,500)
for nu in [2,5,30]:
    plt.plot(x,stats.t.pdf(x,nu),label=f't, gl={nu}')
plt.plot(x,stats.norm.pdf(x),'--',label='Normal')
plt.legend(); plt.show()
```

Para comparar una simulación continua con su densidad:

```python
sample = rng.normal(22,4,size=10000)
x = np.linspace(5,40,300)
plt.hist(sample,bins=40,density=True,alpha=.5)
plt.plot(x,stats.norm.pdf(x,22,4))
plt.xlabel('Temperatura simulada'); plt.ylabel('Densidad'); plt.show()
print(sample.mean(), sample.var(ddof=0))
```

## 14. Laboratorio meteorológico con weatherAUS

### 14.1. Carga y separación temporal

```python
df = pd.read_csv('../data/raw/weatherAUS.csv',parse_dates=['Date'])
assert not df['Date'].isna().any()
print(df.shape)
print(df.duplicated(['Location','Date']).sum())
# Fijamos un corte temporal reproducible, no optimizado con los resultados.
train = df[df.Date < '2016-01-01'].copy()
test = df[df.Date >= '2016-01-01'].copy()
assert len(train) and len(test)
```

No reemplazar NA por cero. El corte es una decisión didáctica; no es una partición óptima demostrada. Si se construye un pronóstico de RainTomorrow, se debe excluir del entrenamiento cualquier etiqueta que corresponda al período de prueba (por ejemplo, el día anterior al corte). Aquí ajustamos distribuciones descriptivas y no entrenamos un clasificador.

### 14.2. Bernoulli y heterogeneidad

```python
valid = train['RainTomorrow'].dropna()
assert valid.isin(['Yes','No']).all()
p = valid.eq('Yes').mean()
print(p, p*(1-p))
by_location = (train.assign(rain=train.RainTomorrow.map({'Yes':1,'No':0}))
               .groupby('Location')['rain'].agg(['count','mean']))
print(by_location.sort_values('mean'))
```

El promedio global pondera registros disponibles, no localidades por igual ni superficie geográfica. Examinar si las proporciones cambian entre estaciones y meses.

### 14.3. Ajuste normal a temperatura

```python
loc = 'Sydney'
month = 1
x = train.loc[(train.Location==loc)&(train.Date.dt.month==month),'MaxTemp'].dropna()
y = test.loc[(test.Location==loc)&(test.Date.dt.month==month),'MaxTemp'].dropna()
assert len(x)>1 and len(y)>1 and x.std()>0
mu,sigma = stats.norm.fit(x)  # estimación de máxima verosimilitud
print(mu,sigma,x.std(ddof=0),x.std(ddof=1))
grid = np.linspace(min(x.min(),y.min()),max(x.max(),y.max()),300)
plt.hist(y,bins=20,density=True,alpha=.5,label='Evaluación')
plt.plot(grid,stats.norm.pdf(grid,mu,sigma),label='Normal ajustada')
plt.legend(); plt.xlabel('MaxTemp (°C)'); plt.show()
stats.probplot(y,dist=stats.norm, sparams=(mu,sigma),plot=plt)
plt.show()
print('P modelada >30:',stats.norm.sf(30,mu,sigma))
print('Proporción observada >30:',(y>30).mean())
```

`norm.fit` estima sigma con divisor n; no confundir máxima verosimilitud con varianza insesgada. Un Q-Q plot examina la forma; para evaluar calibración también comparar cuantiles predichos con observados, y no solo el ajuste de una recta.

### 14.4. Ajuste gamma a precipitación positiva

```python
r = train.loc[train.Location==loc,'Rainfall'].dropna()
r_test = test.loc[test.Location==loc,'Rainfall'].dropna()
assert (r>=0).all() and (r_test>=0).all()
positive = r[r>0]
p_wet = (r>0).mean()
a, _, theta = stats.gamma.fit(positive,floc=0)
print(p_wet,a,theta)
print('Media modelada:',p_wet*a*theta)
print('P(R>20) modelada:',p_wet*stats.gamma.sf(20,a,scale=theta))
print('P(R>20) empírica de evaluación:',(r_test>20).mean())
q = np.linspace(.01,.99,99)
plt.scatter(stats.gamma.ppf(q,a,scale=theta),np.quantile(r_test[r_test>0],q))
lo,hi = plt.xlim(); plt.plot([lo,hi],[lo,hi],'--')
plt.xlabel('Cuantiles gamma predichos'); plt.ylabel('Cuantiles observados positivos'); plt.show()
```

La precipitación observada está redondeada; una gamma continua es una aproximación. No incluir ceros en `gamma.fit(...,floc=0)`.

### 14.5. Binomial frente a conteos semanales reales

```python
s = train.loc[train.Location==loc,['Date','RainToday']].copy()
assert not s.Date.duplicated().any()
s['wet'] = s.RainToday.map({'Yes':1,'No':0})
s = s.set_index('Date').sort_index()
w = s['wet'].resample('W-SUN').agg(['count','sum'])
w = w[w['count']==7]  # solo semanas con siete días observados
p_week = w['sum'].sum()/(7*len(w))
k = np.arange(8)
observed = w['sum'].value_counts(normalize=True).reindex(k,fill_value=0)
plt.bar(k-.18,observed,width=.36,label='Empírico')
plt.bar(k+.18,stats.binom.pmf(k,7,p_week),width=.36,label='Binomial')
plt.legend(); plt.xlabel('Días lluviosos por semana'); plt.show()
print(w['sum'].var(),7*p_week*(1-p_week))
```

Se trata de una comparación descriptiva en entrenamiento. Las diferencias pueden reflejar dependencia, variación estacional o selección de semanas completas; no identifican por sí solas cuál causa predomina.

## 15. Evaluar el ajuste de un modelo probabilístico

1. Verificar el soporte y el mecanismo generador antes de ajustar.
2. Examinar histogramas, ECDF y Q-Q plots por grupos relevantes.
3. Estimar parámetros solamente con datos de entrenamiento.
4. Comparar probabilidades de eventos relevantes y cuantiles en evaluación.
5. Reconocer dependencia, incertidumbre, datos faltantes y cambios temporales.

### 15.1. Log-verosimilitud, AIC y BIC

Para observaciones iid, $\ell(\theta)=\sum_i\log f(x_i\mid\theta)$ (o log PMF). La máxima verosimilitud maximiza esta cantidad. Los criterios $AIC=2k-2\ell$ y $BIC=k\log n-2\ell$ penalizan el número k de parámetros. Menor es preferible entre modelos comparables sobre las mismas observaciones y escala de respuesta. No comparar directamente un ajuste a precipitación positiva con otro que incluye ceros.

```python
# Comparar gamma y exponencial sobre exactamente las mismas lluvias positivas.
models = {'gamma':(stats.gamma(a,scale=theta),2),
          'exponencial':(stats.expon(scale=positive.mean()),1)}
rows=[]
for name,(model,k) in models.items():
    ll = model.logpdf(positive).sum()
    rows.append({'modelo':name,'AIC':2*k-2*ll,
                 'BIC':k*np.log(len(positive))-2*ll,
                 'log_score_test':model.logpdf(r_test[r_test>0]).mean()})
print(pd.DataFrame(rows))
```

Estos criterios usan una verosimilitud iid de trabajo. Con dependencia no deben interpretarse como validación definitiva. Un test KS estándar contra una distribución con parámetros estimados en los mismos datos no tiene en general el p-valor usual; más adelante veremos calibración por simulación. Con tamaños enormes, una discrepancia pequeña puede resultar estadísticamente significativa sin ser importante para la aplicación.

## 16. Código reutilizable: src/distributions.py

Crear este archivo. Las funciones manuales sirven para comprender las fórmulas; SciPy es preferible para cálculos de colas y tamaños grandes.

```python
import math
import numpy as np
from scipy import stats


def _prob(p):
    p = float(p)
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError('Probabilidad fuera de [0,1]')
    return p


def _integer(x):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError('Se requiere un entero')
    return int(x)


def binomial_pmf(k, n, p):
    k, n, p = _integer(k), _integer(n), _prob(p)
    if n < 0:
        raise ValueError('n debe ser no negativo')
    if not 0 <= k <= n:
        return 0.0
    if p in (0, 1):
        return float(k == n*p)
    log_mass = (math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)
                + k*math.log(p)+(n-k)*math.log1p(-p))
    return math.exp(log_mass)


def poisson_pmf(k, rate):
    k, rate = _integer(k), float(rate)
    if not math.isfinite(rate) or rate < 0:
        raise ValueError('Tasa inválida')
    if k < 0:
        return 0.0
    if rate == 0:
        return float(k == 0)
    return math.exp(k*math.log(rate)-rate-math.lgamma(k+1))


def normal_pdf(x, mu=0, sigma=1):
    if not math.isfinite(sigma) or sigma <= 0 or not math.isfinite(mu):
        raise ValueError('Parámetros normales inválidos')
    z = (np.asarray(x, dtype=float)-mu)/sigma
    return np.exp(-0.5*z*z)/(sigma*np.sqrt(2*np.pi))


def exponential_sf(t, rate):
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError('Tasa debe ser positiva')
    return np.exp(-rate*np.maximum(np.asarray(t,dtype=float),0))


def fit_rain_mixture(values):
    x = np.asarray(values,dtype=float)
    if x.ndim != 1:
        raise ValueError('Se requiere un vector')
    x = x[~np.isnan(x)]
    if not len(x) or not np.isfinite(x).all() or (x<0).any():
        raise ValueError('Precipitaciones inválidas')
    pos = x[x>0]
    if len(pos)<2 or np.ptp(pos)==0:
        raise ValueError('Se requieren cantidades positivas variables')
    a, _, theta = stats.gamma.fit(pos,floc=0)
    return len(pos)/len(x), a, theta


def rain_mixture_cdf(x, p, a, theta):
    p = _prob(p)
    if not all(math.isfinite(v) and v>0 for v in (a,theta)):
        raise ValueError('Parámetros gamma inválidos')
    x = np.asarray(x,dtype=float)
    return np.where(x<0,0,1-p+p*stats.gamma.cdf(x,a,scale=theta))
```

## 17. Pruebas unitarias: tests/test_distributions.py

```python
import numpy as np
import pytest
from scipy import stats
from src.distributions import (binomial_pmf, poisson_pmf, normal_pdf,
    exponential_sf, fit_rain_mixture, rain_mixture_cdf)


def test_binomial():
    assert binomial_pmf(2,5,.2) == pytest.approx(.2048)


def test_binomial_edges():
    assert binomial_pmf(0,0,1)==1
    assert binomial_pmf(2,2,1)==1
    assert binomial_pmf(3,2,.5)==0


def test_binomial_invalid():
    with pytest.raises(ValueError):
        binomial_pmf(1,2,1.5)


def test_poisson():
    assert poisson_pmf(2,3)==pytest.approx(stats.poisson.pmf(2,3))


def test_poisson_zero():
    assert poisson_pmf(0,0)==1
    assert poisson_pmf(1,0)==0


def test_normal():
    x=np.linspace(-4,4,10)
    np.testing.assert_allclose(normal_pdf(x),stats.norm.pdf(x))


def test_normal_invalid():
    with pytest.raises(ValueError):
        normal_pdf(0,sigma=0)


def test_exponential():
    np.testing.assert_allclose(exponential_sf([-1,0,8],.25),[1,1,np.exp(-2)])


def test_mixture():
    assert rain_mixture_cdf(0,.3,2,3)==pytest.approx(.7)
    assert rain_mixture_cdf(-1,.3,2,3)==0
    assert rain_mixture_cdf(np.inf,.3,2,3)==pytest.approx(1)


def test_fit():
    p,a,theta=fit_rain_mixture([0,0,1,3,5,np.nan])
    assert p==pytest.approx(.6)
    assert a>0 and theta>0


def test_fit_invalid():
    with pytest.raises(ValueError):
        fit_rain_mixture([0,-1,3])


def test_normalization():
    assert sum(binomial_pmf(k,20,.4) for k in range(21))==pytest.approx(1)
```

Desde la raíz del repositorio:

```bash
python -m pip install pytest
python -m pytest tests/test_distributions.py -q
```

## 18. Ejercicios (intentar antes de mirar las soluciones)

1. Para Bernoulli p=.35, calcular masa, esperanza y varianza.
2. Calcular exactamente tres éxitos en diez ensayos independientes con p=.2.
3. Calcular al menos un día lluvioso en siete ensayos independientes con p=.2.
4. Para Poisson con tasa 4 por intervalo, calcular P(X>5).
5. Para uniforme de 5 a 15, calcular el cuantil 90% y P(7<X<10).
6. Para normal con media 25 y sigma 5, calcular P(X>35) y el percentil 95.
7. Para exponencial con espera media de 6 horas, calcular P(T>12).
8. Para gamma con forma 3 y escala 2, determinar media, varianza y P(X>8).
9. Para una mezcla con p=.25 y gamma(3,2), calcular P(R=0), media y varianza total.
10. Comparar los cuantiles 97.5% de t con 5 y 50 grados de libertad y la normal.
11. Ajustar una normal a MaxTemp en dos localidades en enero. Comparar P(MaxTemp>35) en evaluación, identificando diferencias de tamaño muestral.
12. Comparar la gamma y la exponencial para lluvias positivas en una localidad distinta a Sydney. Evaluar AIC, log-score en evaluación y Q-Q. Explicar por qué no se puede usar una gamma simple para toda la precipitación.

## 19. Soluciones

```python
# 1
print(stats.bernoulli(.35).pmf([0,1]), .35, .35*.65)
# 2: 0.201326592
print(stats.binom.pmf(3,10,.2))
# 3: 0.7902848
print(stats.binom.sf(0,7,.2))
# 4: aprox 0.21487
print(stats.poisson.sf(5,4))
# 5: 14 y 0.3
u=stats.uniform(5,10)
print(u.ppf(.9),u.cdf(10)-u.cdf(7))
# 6: aprox 0.02275 y 33.2243
print(stats.norm.sf(35,25,5),stats.norm.ppf(.95,25,5))
# 7: aprox 0.135335
print(stats.expon.sf(12,scale=6))
# 8: 6, 12 y aprox 0.2381
print(stats.gamma.mean(3,scale=2),stats.gamma.var(3,scale=2),stats.gamma.sf(8,3,scale=2))
# 9: P(R=0)=.75, media=1.5, varianza=9.75
p=.25; mu=6; var=12
print(1-p,p*mu,p*var+p*(1-p)*mu**2)
# 10: aprox 2.571, 2.009, 1.960
print(stats.t.ppf(.975,[5,50]),stats.norm.ppf(.975))
# 11
for loc2 in ['Sydney','Melbourne']:
    xx=train.loc[(train.Location==loc2)&(train.Date.dt.month==1),'MaxTemp'].dropna()
    yy=test.loc[(test.Location==loc2)&(test.Date.dt.month==1),'MaxTemp'].dropna()
    if len(xx)<2 or not len(yy) or xx.std()==0:
        print(loc2,'datos insuficientes'); continue
    m,s=stats.norm.fit(xx)
    print(loc2,len(xx),len(yy),stats.norm.sf(35,m,s),(yy>35).mean())
# 12
loc2='Melbourne'
r2=train.loc[train.Location==loc2,'Rainfall'].dropna()
y2=test.loc[test.Location==loc2,'Rainfall'].dropna()
pos=r2[r2>0]; hold=y2[y2>0]
a2,_,th2=stats.gamma.fit(pos,floc=0)
q=np.linspace(.01,.99,99)
for name,model,k in [('gamma',stats.gamma(a2,scale=th2),2),
                     ('expon',stats.expon(scale=pos.mean()),1)]:
    print(name,2*k-2*model.logpdf(pos).sum(),model.logpdf(hold).mean())
    theoretical=model.ppf(q); empirical=np.quantile(hold,q)
    plt.figure(); plt.scatter(theoretical,empirical)
    low=min(theoretical.min(),empirical.min()); high=max(theoretical.max(),empirical.max())
    plt.plot([low,high],[low,high],'--'); plt.title(name); plt.show()
```

En 10, las colas de t se acercan a las normales conforme aumentan los grados de libertad. En 11 y 12, no hay un resultado numérico preestablecido: ejecutar con el CSV y reportar tamaños muestrales, parámetros y discrepancias. En 12, la gamma continua no tiene una masa en cero, por lo que se requiere una componente para días secos. Un mejor AIC en entrenamiento no garantiza mejor calibración en evaluación.

## 20. Errores frecuentes y cierre

- Confundir densidad con probabilidad puntual o usar `pdf` en lugar de `pmf`.
- Confundir sigma con sigma² o tasa con escala.
- Usar `cdf(k)` para calcular P(X=k).
- Tratar una frecuencia empírica como probabilidad universal de pronóstico.
- Ignorar ceros, dependencia temporal, redondeo y heterogeneidad espacial.
- Ajustar modelos y elegirlos únicamente por apariencia visual.
- Confundir normalidad de la media muestral con normalidad de las observaciones.
- Comparar AIC de modelos ajustados a conjuntos diferentes.

### Estructura del proyecto

```text
estadistica-computacional/
├── docs/06_distribuciones_probabilidad.md
├── notebooks/06_distribuciones_probabilidad.ipynb
├── src/distributions.py
├── tests/test_distributions.py
├── data/raw/weatherAUS.csv
└── results/figures/
```

Se añaden estos archivos a los módulos anteriores. El código de src y tests se proporciona dentro de esta guía para copiarlo a sus ubicaciones; no se incluye un CSV ni un Notebook separado. Los ejemplos numéricos teóricos no son resultados meteorológicos reales.

### Lecturas complementarias

- [OpenIntro Statistics](https://www.openintro.org/book/os/).
- [SciPy: statistical functions](https://docs.scipy.org/doc/scipy/reference/stats.html).
- [NumPy: random sampling](https://numpy.org/doc/stable/reference/random/index.html).
- [Khan Academy: estadística y probabilidad](https://es.khanacademy.org/math/statistics-probability).

**Siguiente módulo:** muestreo, representatividad, sesgo de selección, distribuciones muestrales, generación de datos sintéticos y evaluación de simulaciones reproducibles.
