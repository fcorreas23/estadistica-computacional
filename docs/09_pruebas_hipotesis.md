# Estadística computacional para ciencia de datos

## Módulo 9 — Pruebas de hipótesis

**Nivel:** universitario / magíster.  
**Dataset:** [Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), `weatherAUS.csv`.  
**Requisitos:** módulos 1–8, NumPy, Pandas, SciPy, Matplotlib, Statsmodels y pytest.

**Objetivo:** formular hipótesis, justificar los contrastes, cuantificar efectos e incertidumbre y distinguir evidencia estadística de relevancia práctica.

## 1. Fundamentos

Una prueba de hipótesis compara los datos con las predicciones de un modelo nulo. No demuestra que una hipótesis sea verdadera ni reemplaza un diseño experimental adecuado.

- Estimando: cantidad que queremos conocer (por ejemplo, diferencia de temperaturas medias).
- Hipótesis nula $H_0$: afirmación de referencia sobre un parámetro o distribución.
- Hipótesis alternativa $H_1$: conjunto de posibilidades que contrastamos con la nula.
- Estadístico de prueba: función de los datos que mide discrepancia con la hipótesis nula.
- Distribución nula: distribución del estadístico cuando se cumplen $H_0$ y los supuestos del modelo.

Ejemplo: queremos determinar si la humedad media de la tarde difiere entre registros anteriores a días lluviosos y no lluviosos.

$$H_0:\mu_{Yes}-\mu_{No}=0,$$
$$H_1:\mu_{Yes}-\mu_{No}\ne0.$$

Definir previamente la población, período, unidad de análisis, variable de respuesta y diferencia de interés. Una asociación entre humedad y lluvia no establece causalidad.

## 2. Nivel de significancia y valor p

El nivel $\alpha$ controla la probabilidad de rechazo erróneo bajo la hipótesis nula, para una prueba válida. Se fija antes de observar los resultados; 0.05 es una convención y no una ley universal.

Para un estadístico $T$ cuya magnitud refleja discrepancia, un valor p bilateral puede escribirse como

$$p=P_{H_0}(|T|\ge |t_{obs}|),$$

cuando esa es la regla de extremidad elegida. No todas las pruebas bilaterales usan exactamente esta definición.

- Si $p\le\alpha$, rechazamos $H_0$.
- Si $p>\alpha$, no rechazamos $H_0$; esto no demuestra igualdad.

El valor p no es la probabilidad de que $H_0$ sea verdadera ni la probabilidad de que el resultado se deba al azar. Depende del tamaño muestral, variabilidad, magnitud del efecto y supuestos del modelo.

Ejemplo: para una normal estándar y $z=2.1$,

$$p=2[1-\Phi(2.1)]\approx0.03573.$$

```python
from scipy import stats
z = 2.1
print(2 * stats.norm.sf(abs(z)))
```

## 3. Errores tipo I, II y potencia

| Decisión | H0 verdadera | H0 falsa |
|---|---|---|
| Rechazar H0 | Error tipo I | Detección correcta |
| No rechazar H0 | Decisión correcta | Error tipo II |

$$\alpha=P(\text{rechazar }H_0\mid H_0),$$
$$\beta(\theta)=P_\theta(\text{no rechazar }H_0),$$
$$\text{Potencia}(\theta)=1-\beta(\theta).$$

La potencia depende del efecto verdadero especificado, tamaño muestral, ruido, diseño y nivel alfa. Reducir alfa manteniendo todo lo demás fijo generalmente reduce la potencia. Aumentar n suele aumentarla bajo independencia.

### 3.1 Derivación de potencia para una prueba Z bilateral

Supongamos $X_i\sim N(\mu,\sigma^2)$ iid, sigma conocida, y queremos contrastar $H_0:\mu=\mu_0$.

$$Z=\frac{\bar X-\mu_0}{\sigma/\sqrt n}.$$

Bajo una alternativa $\mu=\mu_0+\Delta$, tenemos $Z\sim N(\delta,1)$, con $\delta=\sqrt n\Delta/\sigma$. Se rechaza si $|Z|>c$, donde $c=\Phi^{-1}(1-\alpha/2)$.

$$\pi(\Delta)=\Phi(-c-\delta)+1-\Phi(c-\delta).$$

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
n = np.arange(5, 501)
alpha = 0.05
c = stats.norm.ppf(1-alpha/2)
for d in [0.1, 0.3, 0.5]:
    delta = np.sqrt(n)*d
    power = stats.norm.cdf(-c-delta) + stats.norm.sf(c-delta)
    plt.plot(n, power, label=f'd={d}')
plt.axhline(0.8, linestyle='--')
plt.xlabel('Tamaño muestral')
plt.ylabel('Potencia')
plt.legend()
plt.show()
```

La fórmula corresponde a una prueba de una media con sigma conocida, no a cualquier diseño. Para dos grupos independientes de igual tamaño, una aproximación normal requiere $n$ por grupo de $2(z_{1-\alpha/2}+z_{1-\beta})^2/d^2$. Para d=0.5, alfa=0.05 y potencia=0.8, resulta aproximadamente 63 por grupo; la prueba t requiere un cálculo específico.

## 4. Contrastes unilaterales y bilaterales

| Alternativa | Región de rechazo típica |
|---|---|
| $\mu\ne\mu_0$ | Ambas colas |
| $\mu>\mu_0$ | Cola derecha |
| $\mu<\mu_0$ | Cola izquierda |

La dirección debe decidirse antes de observar los datos. No conviertas una prueba bilateral no significativa en unilateral después de conocer el resultado. En SciPy: `alternative='two-sided'`, `'greater'` o `'less'`, según la función.

## 5. Supuestos y selección de pruebas

La independencia es una propiedad del diseño, no algo que Shapiro pueda comprobar. Las observaciones repetidas de una estación y días consecutivos pueden estar correlacionadas.

| Objetivo | Diseño | Método candidato |
|---|---|---|
| Media frente a referencia | Una muestra | t de una muestra |
| Dos medias | Grupos independientes | Welch |
| Dos medias | Pares | t pareada |
| Más de dos medias | Grupos independientes | ANOVA clásico o Welch |
| Distribuciones de dos grupos | Independientes | Mann–Whitney |
| Diferencias pareadas | Pares independientes | Wilcoxon de rangos con signo |
| Distribuciones de varios grupos | Independientes | Kruskal–Wallis |
| Varios tratamientos | Bloques completos independientes | Friedman |
| Asociación categórica | Conteos independientes | Chi-cuadrado o Fisher |

### 5.1 Normalidad

Shapiro–Wilk contrasta la normalidad. Un valor p grande no demuestra normalidad; con muestras enormes, desviaciones pequeñas pueden resultar significativas. En SciPy, para n>5000 el valor p puede ser poco preciso. Examina gráficos Q-Q y el contexto. En una t pareada, interesa la distribución de las diferencias; en ANOVA, la de los errores dentro de los grupos.

```python
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
rng = np.random.default_rng(42)
x = rng.normal(22, 4, 100)
print(stats.shapiro(x))
stats.probplot(x, dist='norm', plot=plt)
plt.show()
```

### 5.2 Homogeneidad de varianzas

Levene centrada en la mediana (Brown–Forsythe) evalúa igualdad de varianzas. Welch es una opción razonable de partida para dos grupos independientes, incluso si las varianzas parecen iguales. No se recomienda elegir una prueba únicamente mediante una secuencia automática de pretests.

```python
a = rng.normal(22, 3, 40)
b = rng.normal(24, 6, 45)
print(stats.levene(a, b, center='median'))
```

## 6. Prueba Z y t de una muestra

Con sigma conocida y datos normales iid, Z sigue una normal estándar bajo H0. Con sigma desconocida, usamos

$$t=\frac{\bar x-\mu_0}{s/\sqrt n},\qquad gl=n-1.$$

Bajo normalidad e independencia, esta cantidad sigue exactamente una t de Student. Para muestras grandes puede ser una aproximación útil en otras distribuciones con varianza finita.

Ejemplo manual: x=[18,20,22,24,26], media=22, varianza muestral=10, error estándar=$\sqrt{10/5}=1.4142$. Para $\mu_0=20$, t=1.4142, gl=4, p bilateral aproximadamente 0.2302.

```python
x = np.array([18,20,22,24,26])
t = (x.mean()-20)/(x.std(ddof=1)/np.sqrt(len(x)))
print(t, 2*stats.t.sf(abs(t), len(x)-1))
print(stats.ttest_1samp(x, popmean=20))
```

No rechazamos al 5%. No podemos concluir que la media sea 20.

## 7. Dos medias independientes: Welch

$$t=\frac{\bar x-\bar y}{\sqrt{s_x^2/n_x+s_y^2/n_y}}.$$

Los grados de libertad aproximados de Welch–Satterthwaite son

$$\nu=\frac{(s_x^2/n_x+s_y^2/n_y)^2}{(s_x^2/n_x)^2/(n_x-1)+(s_y^2/n_y)^2/(n_y-1)}.$$

```python
a = np.array([18,20,22,24,26])
b = np.array([23,24,25,28,30,31])
result = stats.ttest_ind(a,b,equal_var=False)
print(result)
print(result.confidence_interval())
```

El intervalo de confianza del contraste bilateral y la decisión al mismo alfa deben concordar salvo redondeos y convenciones de frontera. Reporta diferencia de medias a-b, IC, t, grados de libertad, p y tamaños muestrales.

## 8. Diseños pareados

Medimos dos condiciones sobre las mismas unidades. Definimos $d_i=x_i-y_i$ y aplicamos una t de una muestra sobre las diferencias.

```python
morning = np.array([15,16,18,19,20,21])
afternoon = np.array([22,23,24,24,26,25])
print(stats.ttest_rel(afternoon,morning))
print(stats.ttest_1samp(afternoon-morning,0))
```

Los pares deben mantenerse alineados. No elimines NaN separadamente en cada vector. En datos meteorológicos, la dependencia entre pares diarios todavía requiere atención.

## 9. ANOVA de un factor

Contrasta $H_0:\mu_1=\cdots=\mu_k$. Descompone la suma de cuadrados total en variación entre y dentro de grupos:

$$SS_T=SS_B+SS_W,$$
$$SS_B=\sum_j n_j(\bar x_j-\bar x)^2,$$
$$SS_W=\sum_j\sum_i(x_{ij}-\bar x_j)^2,$$
$$F=\frac{SS_B/(k-1)}{SS_W/(N-k)}.$$

Bajo independencia, normalidad dentro de grupos e igualdad de varianzas, F sigue una distribución F con k-1 y N-k grados de libertad. Rechazar solo indica que al menos una media difiere.

```python
groups = [[18,20,22],[22,24,26],[26,28,30]]
print(stats.f_oneway(*groups))
# F=12, gl=(2,6), p=0.008
```

### 9.1 Comparaciones post hoc

Tukey HSD compara pares de medias con control del error familiar bajo el modelo ANOVA clásico. Para varianzas desiguales, una opción es Welch por pares con ajuste Holm.

```python
from statsmodels.stats.multicomp import pairwise_tukeyhsd
values = np.concatenate(groups)
labels = np.repeat(['A','B','C'],3)
print(pairwise_tukeyhsd(values, labels))
```

Para ANOVA de Welch se puede utilizar `statsmodels.stats.oneway.anova_oneway(groups, use_var='unequal')`. El modelo sigue requiriendo independencia.

## 10. Pruebas basadas en rangos

No paramétrico no significa libre de supuestos. Estas pruebas no son automáticamente contrastes de medianas.

### 10.1 Mann–Whitney U

Para grupos independientes, contrasta igualdad de distribuciones bajo la hipótesis nula habitual. Si las formas son comparables y difieren solo por localización, admite una interpretación de desplazamiento. Si difieren en dispersión o forma, no debe interpretarse simplemente como diferencia de medianas.

$$U_x=R_x-n_x(n_x+1)/2,$$

donde $R_x$ es la suma de rangos del primer grupo, con rangos promedio para empates.

```python
a = [1,3,5]
b = [2,4,6]
print(stats.mannwhitneyu(a,b,alternative='two-sided'))
# Rangos de a: 1,3,5. U=9-6=3.
```

### 10.2 Wilcoxon pareado

Usa rangos de las diferencias absolutas no nulas y sus signos. Para interpretar como un contraste de localización, la distribución de diferencias debe ser simétrica. Los empates y ceros afectan la distribución nula y el método de cálculo.

```python
print(stats.wilcoxon(afternoon-morning, alternative='two-sided'))
```

### 10.3 Kruskal–Wallis

Para k grupos independientes, con N observaciones totales y suma de rangos $R_j$ por grupo:

$$H=\frac{12}{N(N+1)}\sum_j\frac{R_j^2}{n_j}-3(N+1).$$

Con empates se aplica una corrección. La aproximación chi-cuadrado con k-1 grados de libertad requiere tamaños adecuados. Si se rechaza, no identifica qué grupos difieren. Dunn por pares con Holm es una alternativa post hoc que conserva los rangos globales.

```python
print(stats.kruskal(*groups))
# Opcional: pip install scikit-posthocs
import scikit_posthocs as sp
print(sp.posthoc_dunn(groups, p_adjust='holm'))
```

Dunn no es idéntico a realizar Mann–Whitney por pares. Los dos procedimientos pueden contestar preguntas relacionadas pero utilizan rangos distintos.

### 10.4 Friedman

Para tres o más mediciones sobre los mismos bloques independientes. Ordena los tratamientos dentro de cada bloque. Requiere bloques completos y preserva el emparejamiento.

```python
a = [18,19,22,21,20,17,23,25]
b = [20,21,23,22,21,18,22,26]
c = [22,23,24,23,25,20,24,27]
print(stats.friedmanchisquare(a,b,c))
```

La aproximación asintótica puede ser deficiente en diseños pequeños. Para comparaciones pareadas posteriores, puede utilizarse Wilcoxon con Holm si sus supuestos se satisfacen.

## 11. Variables categóricas

### 11.1 Chi-cuadrado de independencia

Para una tabla de contingencia de r filas y c columnas, bajo independencia:

$$E_{ij}=\frac{n_{i\cdot}n_{\cdot j}}{N},$$
$$\chi^2=\sum_{ij}\frac{(O_{ij}-E_{ij})^2}{E_{ij}},\quad gl=(r-1)(c-1).$$

```python
table = np.array([[30,70],[10,90]])
chi,p,dfree,expected = stats.chi2_contingency(table,correction=False)
print(chi,p,dfree,expected)
```

Esperados: [[20,80],[20,80]], chi-cuadrado=12.5, gl=1, p aproximadamente 0.000407. Requiere unidades independientes y esperados suficientemente grandes. Una regla conservadora exige esperados >=5. Los conteos no son porcentajes.

### 11.2 Fisher y odds ratio

Para una tabla 2x2 con conteos pequeños, Fisher puede ser preferible. El odds ratio de la tabla [[a,b],[c,d]] es ad/bc cuando el denominador es positivo.

```python
small = [[1,9],[8,2]]
print(stats.fisher_exact(small,alternative='two-sided'))
```

El odds ratio no equivale al riesgo relativo. No interpreta causalidad y no corrige dependencia temporal.

## 12. Comparaciones múltiples

Si realizamos m contrastes independientes bajo nulas verdaderas con alfa=0.05, la probabilidad de al menos un falso positivo es $1-(1-0.05)^m$. Con 20 pruebas, es aproximadamente 64.15%.

- Bonferroni: $p_i^*=\min(1,mp_i)$; controla FWER incluso con dependencia arbitraria.
- Holm: ordena p y compara sucesivamente con $\alpha/(m-i+1)$; controla FWER y suele ser menos conservadora que Bonferroni.
- Benjamini–Hochberg: controla la tasa esperada de falsos descubrimientos bajo independencia o ciertas formas de dependencia positiva. No garantiza que cada resultado sea verdadero.

```python
from statsmodels.stats.multitest import multipletests
pvalues = [0.001,0.012,0.03,0.04,0.2]
for method in ['bonferroni','holm','fdr_bh']:
    reject, adjusted, _, _ = multipletests(pvalues,alpha=.05,method=method)
    print(method,adjusted,reject)
```

Define la familia de pruebas antes del análisis. Reporta p crudos y ajustados. Si hay dependencia arbitraria y se desea controlar FDR, considerar Benjamini–Yekutieli.

## 13. Tamaño del efecto y relevancia práctica

Para dos grupos independientes, la desviación estándar combinada es

$$s_p=\sqrt{\frac{(n_x-1)s_x^2+(n_y-1)s_y^2}{n_x+n_y-2}},$$
$$d=\frac{\bar x-\bar y}{s_p}.$$

Hedges g corrige aproximadamente el sesgo de d en muestras pequeñas: $g=Jd$, con $J\approx1-3/[4(n_x+n_y-2)-1]$.

Si las varianzas difieren mucho, la estandarización combinada puede ocultar diferencias de escala; reporta también la diferencia en unidades originales e IC.

Delta de Cliff:

$$\delta=P(X>Y)-P(X<Y)\approx\frac{2U_x}{n_xn_y}-1.$$

V de Cramér para asociación categórica:

$$V=\sqrt{\frac{\chi^2}{N\min(r-1,c-1)}}.$$

No hay umbrales universales de importancia científica. Una diferencia de 0.1 °C puede ser significativa con miles de registros sin ser relevante para una decisión determinada. No significancia tampoco demuestra equivalencia; para ello se requiere un margen práctico preespecificado y un contraste de equivalencia, por ejemplo TOST.

## 14. Simulación: error tipo I y potencia

Simula muestras independientes normales. Bajo H0 la fracción de rechazos aproxima alfa; bajo la alternativa aproxima potencia. Usa el generador moderno de NumPy y fija una semilla.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(42)
B = 10000
n = 30
for effect in [0,0.2,0.5,0.8]:
    a = rng.normal(effect,1,(B,n))
    b = rng.normal(0,1,(B,n))
    p = stats.ttest_ind(a,b,axis=1,equal_var=False).pvalue
    rate = (p <= 0.05).mean()
    mcse = np.sqrt(rate*(1-rate)/B)
    print(effect,rate,mcse)
```

MCSE cuantifica el error de Monte Carlo de la proporción estimada. No es el error estándar de la diferencia de medias original. El resultado no tiene que coincidir exactamente con alfa en cada simulación.

## 15. Laboratorio weatherAUS

Desde `notebooks/09_pruebas_hipotesis.ipynb`, utiliza el archivo original. Los valores numéricos reales se obtendrán al ejecutar el notebook.

```python
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multitest import multipletests

path = Path('../data/raw/weatherAUS.csv')
df = pd.read_csv(path,parse_dates=['Date'])
assert not df.duplicated(['Date','Location']).any(), 'Revisar claves repetidas'
```

### 15.1 Exploración descriptiva: humedad y lluvia futura

```python
valid = df.dropna(subset=['Humidity3pm','RainTomorrow']).copy()
valid = valid[valid.RainTomorrow.isin(['Yes','No'])]
print(valid.groupby('RainTomorrow')['Humidity3pm'].agg(['count','mean','median','std']))
sns.boxplot(data=valid,x='RainTomorrow',y='Humidity3pm')
plt.show()
```

Las comparaciones siguientes de filas crudas sirven para aprender el cálculo, **no para afirmar inferencia válida sobre el clima**. Los días consecutivos y localidades cercanas no son necesariamente independientes.

```python
a = valid.loc[valid.RainTomorrow.eq('Yes'),'Humidity3pm']
b = valid.loc[valid.RainTomorrow.eq('No'),'Humidity3pm']
print(stats.ttest_ind(a,b,equal_var=False))
print(stats.mannwhitneyu(a,b,alternative='two-sided'))
```

Pregunta: ¿coinciden las conclusiones? ¿están contrastando el mismo estimando? La diferencia media está en puntos porcentuales de humedad.

### 15.2 Prueba pareada: temperatura mañana versus tarde

```python
paired = df.loc[df.Location.eq('Sydney')].dropna(subset=['Temp9am','Temp3pm'])
d = paired.Temp3pm-paired.Temp9am
print(d.describe())
print(stats.ttest_rel(paired.Temp3pm,paired.Temp9am))
```

Resultado convencional ilustrativo. Revisa la dependencia temporal en lugar de tratar cada par diario como independiente sin justificación.

### 15.3 Asociación RainToday y RainTomorrow

```python
valid = df.dropna(subset=['RainToday','RainTomorrow'])
tab = pd.crosstab(valid.RainToday,valid.RainTomorrow).reindex(index=['No','Yes'],columns=['No','Yes'])
print(tab)
print(tab.div(tab.sum(axis=1),axis=0))
print(stats.chi2_contingency(tab,correction=False))
```

La probabilidad condicional y el odds ratio describen la asociación. Las parejas de días se superponen, de modo que el p convencional no es evidencia inferencial calibrada sin modelar esa dependencia.

### 15.4 Comparación entre localidades y ajuste múltiple

```python
from itertools import combinations
locations = ['Sydney','Melbourne','Perth']
groups = {loc: df.loc[df.Location.eq(loc),'MaxTemp'].dropna() for loc in locations}
rows = []
for a,b in combinations(locations,2):
    res = stats.ttest_ind(groups[a],groups[b],equal_var=False)
    rows.append({'a':a,'b':b,'difference':groups[a].mean()-groups[b].mean(),'p':res.pvalue})
results = pd.DataFrame(rows)
results['p_holm'] = multipletests(results.p,method='holm')[1]
print(results)
```

El ajuste múltiple no soluciona la dependencia ni la confusión por estación del año. Considera el balance de fechas y cobertura antes de comparar localidades.

### 15.5 Inferencia temporal ilustrativa mediante HAC

Para una sola localidad, estimamos el promedio de las diferencias de temperatura tarde-mañana durante un período completo, en un modelo con intercepto. HAC (heteroskedasticity and autocorrelation consistent) estima una incertidumbre asintótica que incorpora autocovarianzas hasta un rezago elegido. Requiere condiciones de dependencia débil y estabilidad adecuadas. No corrige tendencias, estacionalidad, selección o dependencia arbitraria.

```python
import statsmodels.api as sm
s = df.loc[df.Location.eq('Sydney'), ['Date','Temp9am','Temp3pm']].set_index('Date').sort_index()
s = s.asfreq('D')
d = (s.Temp3pm-s.Temp9am).loc['2015-01-01':'2015-12-31']
if len(d)==365 and d.notna().all():
    for lag in [7,14,30]:
        model = sm.OLS(d.to_numpy(), np.ones((len(d),1))).fit(cov_type='HAC',cov_kwds={'maxlags':lag})
        print(lag,model.params,model.conf_int(),model.pvalues)
else:
    print('Serie incompleta: revisar faltantes; no comprimir fechas para HAC.')
```

La elección del año y rezagos es didáctica; no debe seleccionarse según el p obtenido. Si hay estacionalidad, modelarla explícitamente o redefinir el estimando. Para un análisis multiestación se requieren métodos que contemplen dependencia espacial y temporal, no simplemente HAC sobre filas concatenadas. El módulo 11 abordará remuestreo por bloques.

### 15.6 Guardar resultados

```python
out = Path('../results/tables')
out.mkdir(parents=True,exist_ok=True)
results.to_csv(out/'09_welch_localidades_exploratorio.csv',index=False)
```

Documenta el alcance exploratorio, unidades, n válidos, período, hipótesis y limitaciones.

## 16. Código reutilizable: `src/hypothesis.py`

Las funciones siguientes trabajan con muestras unidimensionales finitas. Se rechazan entradas inválidas en vez de eliminar silenciosamente observaciones. Para datos pareados se debe aplicar una máscara conjunta antes de llamar al método.

```python
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


def _sample(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError('Se requieren al menos dos valores finitos')
    return x


def _alpha(alpha):
    if not 0 < alpha < 1:
        raise ValueError('alpha debe estar entre 0 y 1')
    return alpha


def z_test_mean(values, mu0, sigma, alternative='two-sided'):
    x = _sample(values)
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(mu0):
        raise ValueError('Parámetros inválidos')
    z = (x.mean()-mu0)/(sigma/np.sqrt(x.size))
    if alternative == 'two-sided':
        p = 2*stats.norm.sf(abs(z))
    elif alternative == 'greater':
        p = stats.norm.sf(z)
    elif alternative == 'less':
        p = stats.norm.cdf(z)
    else:
        raise ValueError('Alternativa inválida')
    return float(z), float(p)


def welch_test(a, b, alpha=0.05):
    x, y = _sample(a), _sample(b)
    _alpha(alpha)
    if x.var(ddof=1) == 0 and y.var(ddof=1) == 0:
        raise ValueError('Ambas muestras son constantes')
    result = stats.ttest_ind(x,y,equal_var=False)
    ci = result.confidence_interval(confidence_level=1-alpha)
    return dict(difference=float(x.mean()-y.mean()),
                statistic=float(result.statistic), df=float(result.df),
                pvalue=float(result.pvalue),
                lower=float(ci.low), upper=float(ci.high))


def hedges_g(a,b):
    x,y = _sample(a),_sample(b)
    df = x.size+y.size-2
    sp = np.sqrt(((x.size-1)*x.var(ddof=1)+(y.size-1)*y.var(ddof=1))/df)
    if sp == 0:
        raise ValueError('Desviación combinada nula')
    return float((1-3/(4*df-1))*(x.mean()-y.mean())/sp)


def cliffs_delta(a,b):
    x,y = _sample(a),_sample(b)
    u = stats.mannwhitneyu(x,y,method='asymptotic').statistic
    return float(2*u/(x.size*y.size)-1)


def cramers_v(table):
    t = np.asarray(table,dtype=float)
    if (t.ndim != 2 or min(t.shape)<2 or not np.isfinite(t).all()
        or (t<0).any() or (t!=np.floor(t)).any()
        or (t.sum(axis=0)==0).any() or (t.sum(axis=1)==0).any()):
        raise ValueError('Tabla de conteos inválida')
    chi = stats.chi2_contingency(t,correction=False).statistic
    return float(np.sqrt(chi/(t.sum()*(min(t.shape)-1))))


def adjust_pvalues(pvalues, method='holm', alpha=0.05):
    _alpha(alpha)
    p = np.asarray(pvalues,dtype=float)
    if p.ndim!=1 or not p.size or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Valores p inválidos')
    reject, adjusted, _, _ = multipletests(p,alpha=alpha,method=method)
    return reject, adjusted


def z_power(n, delta, sigma, alpha=0.05):
    _alpha(alpha)
    if not isinstance(n,(int,np.integer)) or n<1 or not np.isfinite(sigma) or sigma<=0 or not np.isfinite(delta):
        raise ValueError('Parámetros inválidos')
    c = stats.norm.ppf(1-alpha/2)
    d = np.sqrt(n)*delta/sigma
    return float(stats.norm.cdf(-c-d)+stats.norm.sf(c-d))
```

Uso desde Jupyter (si el directorio actual es notebooks):

```python
import sys
from pathlib import Path
sys.path.insert(0,str(Path('..').resolve()))
from src.hypothesis import welch_test, hedges_g, cliffs_delta
x = [18,20,22,24,26]
y = [23,24,25,28,30,31]
print(welch_test(x,y))
print(hedges_g(x,y), cliffs_delta(x,y))
```

## 17. Pruebas unitarias: `tests/test_hypothesis.py`

```python
import numpy as np
import pytest
from scipy import stats
from src.hypothesis import (z_test_mean, welch_test, hedges_g,
    cliffs_delta, cramers_v, adjust_pvalues, z_power)


def test_z_zero():
    assert z_test_mean([1,2,3],2,1)==pytest.approx((0,1))


def test_z_direction():
    assert z_test_mean([2,3,4],0,1,'greater')[1]<0.001


def test_invalid_sigma():
    with pytest.raises(ValueError):
        z_test_mean([1,2],0,0)


def test_welch():
    a,b=[1,2,3],[3,4,5,6]
    r=welch_test(a,b)
    assert r['pvalue']==pytest.approx(stats.ttest_ind(a,b,equal_var=False).pvalue)
    assert r['lower']<r['difference']<r['upper']


def test_welch_invalid():
    with pytest.raises(ValueError):
        welch_test([1,1],[2,2])


def test_hedges_sign():
    assert hedges_g([1,2,3],[4,5,6])==pytest.approx(-hedges_g([4,5,6],[1,2,3]))


def test_cliff_complete_separation():
    assert cliffs_delta([4,5],[1,2])==pytest.approx(1)


def test_cliff_ties():
    assert cliffs_delta([1,2],[1,2])==pytest.approx(0)


def test_cramer():
    assert cramers_v([[30,70],[10,90]])==pytest.approx(0.25)


def test_holm():
    reject,p=adjust_pvalues([.01,.04,.2])
    assert p==pytest.approx([.03,.08,.2])
    assert reject.tolist()==[True,False,False]


def test_power_null():
    assert z_power(30,0,1)==pytest.approx(.05)


def test_power_increases():
    assert z_power(100,.5,1)>z_power(10,.5,1)
```

Ejecutar desde la raíz del proyecto: `python -m pytest tests/test_hypothesis.py -v`.

## 18. Ejercicios propuestos

1. Formula H0 y H1 para comparar humedad promedio entre días previos a lluvia y no lluvia. Define población, unidad y estimando.
2. Calcula manualmente el valor p bilateral para Z=2.1. ¿Qué ocurre con alfa=0.01?
3. Explica errores tipo I y II en un sistema de alerta meteorológica.
4. Calcula t y grados de libertad para [18,20,22,24,26] con referencia 20.
5. Compara los dos grupos de la sección 7 mediante Welch. Reporta diferencia e IC, además de p.
6. Contrasta las temperaturas de mañana y tarde del ejemplo pareado. ¿Por qué no utilizar una t independiente?
7. Calcula SS entre y dentro, F y grados de libertad para los grupos de la sección 9.
8. Calcula U y delta de Cliff para [1,3,5] frente a [2,4,6].
9. Calcula los esperados, chi-cuadrado y V de Cramér para [[30,70],[10,90]].
10. Ajusta [0.01,0.04,0.2] mediante Bonferroni y Holm. Compara decisiones al 5%.
11. Simula la potencia de Welch para efectos 0, 0.2, 0.5, 0.8 y distintos tamaños muestrales.
12. En weatherAUS, compara la humedad de Sydney antes de días lluviosos y no lluviosos. Reporta resultados descriptivos, efecto y limitaciones inferenciales. Propón un análisis que respete la dependencia temporal.

## 19. Soluciones

1. H0: diferencia media=0; H1: diferencia media distinta de 0. Definir, por ejemplo, registros diarios de Sydney en un período preespecificado con datos válidos. Estimando: diferencia media condicional entre las dos categorías. Generalizar a un proceso climático requiere supuestos adicionales.
2. `2*stats.norm.sf(2.1)` ≈ 0.03573; rechazo al 5%, no rechazo al 1%.
3. Tipo I: emitir alerta al rechazar una hipótesis de ausencia de riesgo cuando realmente es válida. Tipo II: no detectar un efecto verdadero especificado. La correspondencia con falsas alarmas operacionales depende del diseño y de cómo se define H0; no confundir con clasificación individual de lluvia.
4. Media 22, s²=10, t=1.4142, gl=4, p≈0.2302. No rechazo.
5. `stats.ttest_ind([18,20,22,24,26],[23,24,25,28,30,31],equal_var=False)` y `result.confidence_interval()`. Diferencia = -4.8333 °C. Interpretar el IC como incertidumbre sobre la diferencia poblacional bajo el modelo independiente.
6. `stats.ttest_rel(afternoon,morning)`. Las diferencias de cada par son [7,7,6,5,6,4]; su media es 5.8333. Se conserva la relación entre mediciones de una misma unidad.
7. Media global 24; SS entre=96; SS dentro=24; gl=(2,6); F=12; p=0.008. Rechazo al 5%, sin identificar pares concretos.
8. U=3, delta=2*3/9-1=-1/3. Interpretación: la superioridad del primer grupo es menos frecuente que la inferioridad, descontando empates.
9. Esperados [[20,80],[20,80]], chi²=12.5, gl=1; V=0.25. `stats.chi2_contingency(table,correction=False)`.
10. Bonferroni=[0.03,0.12,0.6]; Holm=[0.03,0.08,0.2]. Ambos rechazan solo la primera hipótesis.
11. Reutilizar sección 14 cambiando `n` por un bucle sobre [20,50,100,200]. El caso de efecto cero aproxima alfa, y la potencia crece típicamente con el tamaño y magnitud de efecto.
12. Código de referencia:

```python
sydney = df.loc[df.Location.eq('Sydney')].dropna(subset=['Humidity3pm','RainTomorrow'])
a = sydney.loc[sydney.RainTomorrow.eq('Yes'),'Humidity3pm']
b = sydney.loc[sydney.RainTomorrow.eq('No'),'Humidity3pm']
print(a.describe(),b.describe())
print('Diferencia media:',a.mean()-b.mean())
print('Delta de Cliff:',cliffs_delta(a,b))
```

No inventar valores: ejecutar sobre el CSV. Explorar diferencias por mes y año; considerar regresión con estacionalidad y errores HAC en una serie regular o remuestreo por bloques temporales. Los faltantes y la dependencia deben evaluarse explícitamente. No concluir causalidad.

## 20. Buenas prácticas y estructura del proyecto

Antes de reportar una prueba: definir estimando, población, diseño y unidad independiente; preespecificar hipótesis, alfa y familia de contrastes; examinar supuestos; reportar tamaño del efecto, IC, estadístico, grados de libertad cuando corresponda, p exacto (o límite numérico), denominadores y método de ajuste; documentar faltantes y limitaciones.

Ejemplo de redacción: «En el ejemplo simulado, la diferencia media fue de ... °C (IC 95% ...), prueba de Welch, t=..., gl=..., p=.... Bajo los supuestos del modelo, los datos proporcionan ... evidencia contra H0. La relevancia práctica se evalúa considerando ...».

Evita `p=0.000`; usa un valor en notación científica o un límite apropiado. No confundas no rechazo con equivalencia. No utilices las pruebas como filtros automáticos sin considerar el diseño.

```text
estadistica-computacional/
├── data/raw/weatherAUS.csv
├── docs/09_pruebas_hipotesis.md
├── notebooks/09_pruebas_hipotesis.ipynb
├── src/hypothesis.py
├── tests/test_hypothesis.py
└── results/tables/
```

Conserva los módulos previos. Los archivos Python y Notebook se proporcionan como bloques de código para incorporar al repositorio. Instala dependencias faltantes con `pip install statsmodels pytest seaborn`; `scikit-posthocs` es opcional para Dunn. Se requiere SciPy con soporte de `TtestResult.confidence_interval` (1.11 o posterior).

## 21. Bibliografía y siguiente módulo

- [OpenIntro Statistics](https://www.openintro.org/book/os/)
- [SciPy Statistics](https://docs.scipy.org/doc/scipy/reference/stats.html)
- [NIST Engineering Statistics Handbook](https://www.itl.nist.gov/div898/handbook/)
- [Statsmodels: Statistics](https://www.statsmodels.org/stable/stats.html)
- [American Statistical Association: Statement on p-values](https://doi.org/10.1080/00031305.2016.1154108)

**Módulo 10:** covarianza, correlación de Pearson, Spearman y Kendall, correlación parcial, multicolinealidad, VIF, matrices de correlación, autovalores y su aplicación al dataset meteorológico.
