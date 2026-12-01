# Módulo 10 — Correlación, covarianza y multicolinealidad

Curso de Estadística Computacional para Ciencia de Datos | Dataset: `weatherAUS.csv`

## 1. Objetivos y preparación

Al finalizar podrás interpretar asociaciones lineales y monótonas, construir matrices de covarianza, calcular correlaciones parciales, diagnosticar colinealidad y aplicar PCA sin fuga de información. El módulo conecta estadística, álgebra lineal y regresión. Requiere los módulos 1–9.

Desde la raíz del proyecto, activa el entorno virtual e instala las dependencias si faltan:

```bash
source .venv/bin/activate
pip install numpy pandas scipy matplotlib seaborn statsmodels scikit-learn pytest
pip freeze > requirements.txt
```

En `notebooks/10_correlacion_multicolinealidad.ipynb`:

```python
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
ROOT = Path.cwd().resolve()
if ROOT.name == 'notebooks':
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
df = pd.read_csv(ROOT / 'data/raw/weatherAUS.csv', parse_dates=['Date'])
```

Los ejemplos manuales son simulados; los resultados meteorológicos se obtienen ejecutando el CSV original. No se presupone que los días ni las estaciones sean independientes.

## 2. Covarianza: variación conjunta

Sean $X$ e $Y$ dos variables medidas sobre las mismas unidades. La covarianza poblacional es

$$\operatorname{Cov}(X,Y)=E[(X-\mu_X)(Y-\mu_Y)]=E[XY]-E[X]E[Y].$$

Para una muestra de $n$ pares:

$$s_{xy}=\frac{1}{n-1}\sum_{i=1}^n(x_i-\bar x)(y_i-\bar y).$$

Si las desviaciones tienen el mismo signo, el producto es positivo; si tienen signos opuestos, es negativo. La covarianza es simétrica, y $\operatorname{Cov}(X,X)=\operatorname{Var}(X)$. Además, $\operatorname{Cov}(aX+b,cY+d)=ac\operatorname{Cov}(X,Y)$. Por tanto, sus unidades son el producto de las unidades originales y su magnitud depende de la escala.

### Ejemplo manual

| Día | Temperatura X (°C) | Humedad Y (%) | X−20 | Y−60 | Producto |
|---|---:|---:|---:|---:|---:|
| 1 | 16 | 70 | −4 | 10 | −40 |
| 2 | 18 | 65 | −2 | 5 | −10 |
| 3 | 20 | 60 | 0 | 0 | 0 |
| 4 | 22 | 55 | 2 | −5 | −10 |
| 5 | 24 | 50 | 4 | −10 | −40 |

Las medias son 20 y 60. La suma de productos es −100, y la covarianza muestral es −25 °C·puntos porcentuales. Las varianzas son 10 y 62,5, respectivamente.

```python
x = np.array([16, 18, 20, 22, 24])
y = np.array([70, 65, 60, 55, 50])
manual = ((x-x.mean())*(y-y.mean())).sum()/(len(x)-1)
print(manual, np.cov(x,y,ddof=1)[0,1])
```

## 3. Correlación de Pearson

La correlación normaliza la covarianza mediante las desviaciones estándar:

$$r=\frac{s_{xy}}{s_xs_y}=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum_i(x_i-\bar x)^2\sum_i(y_i-\bar y)^2}}.$$

Por Cauchy–Schwarz, $-1\le r\le1$. Es el coseno del ángulo entre los vectores centrados. No tiene unidades y es invariante a traslaciones y escalas positivas. Si alguna variable es constante, no está definido.

En el ejemplo anterior, $r=-25/\sqrt{10\cdot62.5}=-1$. Esto refleja una relación lineal negativa perfecta. No significa que una variable cause la otra.

```python
print(np.corrcoef(x,y)[0,1])
print(stats.pearsonr(x,y))
```

El valor p habitual de Pearson contrasta correlación poblacional cero bajo supuestos de independencia y normalidad bivariada para el contraste exacto habitual. No es necesario asumir normalidad para calcular el coeficiente descriptivo.

### Correlación cero no implica independencia

```python
x = np.arange(-5,6)
y = x**2
print(stats.pearsonr(x,y).statistic)  # 0 aproximadamente
plt.scatter(x,y)
plt.show()
```

La dependencia es determinista, pero no lineal. La independencia implica covarianza cero si existen los momentos necesarios; la inversa no se cumple en general (sí en el caso normal conjunto).

## 4. Spearman y Kendall

Spearman es Pearson aplicado a los rangos, usando rangos promedio ante empates. Detecta asociaciones monótonas, no necesariamente lineales. Sin empates:

$$r_s=1-\frac{6\sum_i d_i^2}{n(n^2-1)}.$$

Kendall compara pares de observaciones concordantes y discordantes. Sin empates, $\tau=(C-D)/\binom n2$. Con empates se usa habitualmente tau-b:

$$\tau_b=\frac{C-D}{\sqrt{(C+D+T_x)(C+D+T_y)}}.$$

Aquí $T_x,T_y$ cuentan pares empatados únicamente en X o Y. Los pares empatados en ambas no se incluyen.

Ejemplo: X=[1,2,3,4], Y=[1,3,2,4]. Hay cinco pares concordantes y uno discordante; tau=4/6. Las diferencias de rango al cuadrado suman 2, por lo que Spearman=0,8.

```python
x = [1,2,3,4]
y = [1,3,2,4]
print(stats.spearmanr(x,y).statistic)
print(stats.kendalltau(x,y).statistic)
```

| Método | Qué cuantifica | Limitación |
|---|---|---|
| Pearson | Asociación lineal | Sensible a observaciones influyentes |
| Spearman | Asociación monótona por rangos | No detecta toda dependencia no monótona |
| Kendall tau-b | Concordancia relativa de pares | Su magnitud no es directamente comparable con Pearson |

No elegir un método únicamente mediante una prueba de normalidad; considerar el estimando, la escala de medición y el diseño.

## 5. Matrices de covarianza y correlación

Para una matriz $X$ con $n$ filas y $p$ variables, sea $X_c$ la matriz centrada por columnas:

$$S=\frac{X_c^TX_c}{n-1},\qquad R=D^{-1/2}SD^{-1/2},$$

con $D=\operatorname{diag}(S)$. S y R son simétricas y semidefinidas positivas cuando se calculan con un conjunto común de filas. R tiene unos en la diagonal para variables no constantes. Para cualquier vector $a$, $a^TSa=\operatorname{Var}(Xa)\ge0$.

```python
features = ['MinTemp','MaxTemp','Temp9am','Temp3pm',
            'Humidity9am','Humidity3pm','Pressure9am','Pressure3pm']
complete = df[features].dropna()
S = complete.cov()
R = complete.corr()
print(S)
sns.heatmap(R, vmin=-1, vmax=1, center=0, cmap='coolwarm', annot=True, fmt='.2f')
plt.tight_layout(); plt.show()
```

### Faltantes por pares

Pandas puede utilizar distintos conjuntos de filas para cada correlación. Esto conserva más datos, pero las asociaciones pueden referirse a poblaciones distintas y la matriz resultante puede no ser semidefinida positiva.

```python
numeric = df[features]
valid = numeric.notna().astype('int64')
counts = valid.T @ valid
print(numeric.corr(min_periods=30))
print(counts)
```

Para PCA y VIF usa un conjunto común de filas o un procedimiento de imputación entrenado sin fuga. El análisis de casos completos tampoco garantiza ausencia de sesgo.

## 6. Correlación parcial y confusión

La correlación parcial lineal entre X e Y controlando Z es

$$r_{XY\cdot Z}=\frac{r_{XY}-r_{XZ}r_{YZ}}{\sqrt{(1-r_{XZ}^2)(1-r_{YZ}^2)}}.$$

Equivale a correlacionar los residuos de regresiones lineales de X e Y sobre Z, incluyendo intercepto. Para varias covariables se utiliza la misma idea. No garantiza causalidad ni elimina confusores no medidos; controlar un colisionador también puede inducir asociaciones.

Ejemplo: si $r_{XY}=0.6$, $r_{XZ}=0.8$ y $r_{YZ}=0.75$, la correlación parcial es cero.

```python
z = df[['MaxTemp','Humidity3pm','MinTemp']].dropna()
r = z.corr()
a,b,c = r.iloc[0,1],r.iloc[0,2],r.iloc[1,2]
print((a-b*c)/np.sqrt((1-b*b)*(1-c*c)))
```

### Estratificación meteorológica

```python
d = df.assign(Month=df.Date.dt.month)
rows = []
for (location, month), g in d.groupby(['Location','Month']):
    pair = g[['MaxTemp','Humidity3pm']].dropna()
    if len(pair)>=30:
        rows.append({'Location':location,'Month':month,'n':len(pair),
                     'r':pair.corr().iloc[0,1]})
strata = pd.DataFrame(rows)
print(strata.head())
```

Comparar la correlación global con la distribución de correlaciones por localidad y mes. Las diferencias pueden reflejar estacionalidad, composición de grupos o variación de mecanismos. No promediar coeficientes sin definir un estimando y ponderación.

## 7. Multicolinealidad

En una regresión $y=X\beta+\epsilon$, existe colinealidad exacta si alguna columna de X es combinación lineal de otras. En ese caso $X^TX$ es singular y los coeficientes no son identificables de forma única. La colinealidad aproximada hace inestable la estimación.

Bajo los supuestos clásicos de regresión lineal con varianza de error constante:

$$\operatorname{Var}(\hat\beta\mid X)=\sigma_\epsilon^2(X^TX)^{-1}.$$

La multicolinealidad no produce por sí sola sesgo en OLS bajo exogeneidad, pero puede aumentar varianzas, cambiar signos y dificultar la interpretación. La predicción dentro de la distribución de entrenamiento puede seguir siendo buena; extrapolar puede ser problemático.

### Ejemplo sin correlación perfecta por pares

```python
rng = np.random.default_rng(42)
a = rng.normal(size=500)
b = rng.normal(size=500)
c = a+b
X = pd.DataFrame({'a':a,'b':b,'c':c})
print(X.corr())
print(np.linalg.matrix_rank(X))  # 2, no 3
```

Aunque ninguna pareja tenga correlación absoluta 1, existe una dependencia exacta entre las tres variables. Una matriz de correlación por sí sola no basta para diagnosticarla.

## 8. Factor de inflación de varianza (VIF)

Para cada predictor $X_j$, realiza una regresión auxiliar sobre todos los otros predictores con intercepto. Si su coeficiente de determinación es $R_j^2$:

$$VIF_j=\frac{1}{1-R_j^2},\qquad \text{Tolerancia}_j=1-R_j^2.$$

Un VIF de 5 significa que la varianza del coeficiente es cinco veces la que tendría con predictores ortogonales, manteniendo la varianza del error y la suma de cuadrados del predictor. El error estándar aumenta por $\sqrt5$. Si solo hay dos predictores, $R_j^2=r^2$.

| R² auxiliar | VIF |
|---:|---:|
| 0 | 1 |
| 0.5 | 2 |
| 0.8 | 5 |
| 0.9 | 10 |
| 0.99 | 100 |

Los umbrales 5 y 10 son orientativos, no reglas universales de eliminación.

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
z = (complete-complete.mean())/complete.std(ddof=0)
A = sm.add_constant(z).to_numpy()
print(pd.Series([variance_inflation_factor(A,i+1) for i in range(z.shape[1])],
                index=z.columns).sort_values(ascending=False))
```

## 9. Autovalores, SVD y número de condición

Si $Z$ es una matriz centrada y estandarizada, su descomposición singular es $Z=U\Sigma V^T$. Los autovalores de su matriz de correlación son $\lambda_i=s_i^2/(n-1)$ cuando la estandarización usa desviaciones muestrales.

$$\kappa(Z)=\frac{s_{max}}{s_{min}},\qquad \kappa(R)=\frac{\lambda_{max}}{\lambda_{min}}=\kappa(Z)^2.$$

Cuando el menor valor singular se acerca a cero, la inversión es inestable. Una dependencia exacta produce número de condición infinito. La escala afecta el diagnóstico; estandariza predictores numéricos antes de comparar.

```python
z = (complete-complete.mean())/complete.std(ddof=1)
print(np.linalg.eigvalsh(z.corr()))
print(np.linalg.cond(z.to_numpy()))
```

## 10. Simulación: coeficientes inestables

```python
rng = np.random.default_rng(42)
rows = []
for rho in [0, .5, .9, .99, .999]:
    for rep in range(200):
        x1 = rng.normal(size=100)
        x2 = rho*x1 + np.sqrt(1-rho**2)*rng.normal(size=100)
        y = 2*x1 + 2*x2 + rng.normal(size=100)
        A = np.column_stack([np.ones(100),x1,x2])
        beta = np.linalg.lstsq(A,y,rcond=None)[0]
        rows.append((rho,beta[1],beta[2]))
sim = pd.DataFrame(rows,columns=['rho','beta1','beta2'])
print(sim.groupby('rho')[['beta1','beta2']].agg(['mean','std']))
sns.boxplot(data=sim,x='rho',y='beta1'); plt.axhline(2,ls='--'); plt.show()
```

A mayor correlación se espera mayor dispersión de las estimaciones individuales, no necesariamente mayor sesgo. La semilla hace reproducible el experimento.

## 11. Análisis de componentes principales (PCA)

PCA es una transformación lineal no supervisada que busca direcciones ortogonales de máxima varianza. La primera dirección resuelve

$$\max_{\|v\|=1}v^TSv.$$

Usando multiplicadores de Lagrange, $Sv=\lambda v$; se elige el autovector con mayor autovalor. Los siguientes componentes maximizan la varianza sujetos a ortogonalidad con los anteriores. Para una matriz centrada $X_c$ y autovectores $V_k$, los scores son $T=X_cV_k$.

$$\text{Varianza explicada}_j=\frac{\lambda_j}{\sum_i\lambda_i}.$$

Con R=[[1,0.8],[0.8,1]], los autovalores son 1,8 y 0,2. PC1 es proporcional a (1,1) y explica 90%; PC2 es proporcional a (1,−1) y explica 10%. El signo de un autovector es arbitrario.

PCA sobre covarianza conserva la escala original; PCA sobre correlación estandariza las variables. La varianza explicada no equivale a importancia predictiva. Los componentes pueden perder interpretación física; una componente de baja varianza podría ser útil para predecir lluvia.

## 12. Laboratorio: PCA meteorológico sin fuga

Usaremos un corte cronológico ilustrativo (ajústalo según el objetivo). Para pronosticar mañana, separamos además un día antes del corte para evitar etiquetas que cruzan la frontera. El preprocesamiento aprende exclusivamente del entrenamiento. La humedad y temperatura de las 15 h solo pueden usarse para predicciones emitidas después de disponer de ellas.

```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
cut = pd.Timestamp('2016-01-01')
train = df.loc[df.Date < cut-pd.Timedelta(days=1)].copy()
test = df.loc[df.Date >= cut].copy()
assert len(train)>0 and len(test)>0
assert train[features].notna().any().all()
pipe = Pipeline([
    ('impute',SimpleImputer(strategy='median')),
    ('scale',StandardScaler()),
    ('pca',PCA())
])
train_scores = pipe.fit_transform(train[features])
test_scores = pipe.transform(test[features])
pca = pipe.named_steps['pca']
ratio = pca.explained_variance_ratio_
print(pd.DataFrame({'PC':np.arange(1,len(ratio)+1),'ratio':ratio,'cumulative':ratio.cumsum()}))
plt.plot(np.arange(1,len(ratio)+1),ratio.cumsum(),'o-')
plt.axhline(.9,ls='--'); plt.xlabel('Componentes'); plt.ylabel('Varianza acumulada'); plt.show()
weights = pd.DataFrame(pca.components_.T,index=features,
                       columns=[f'PC{i+1}' for i in range(len(ratio))])
print(weights)
plot = pd.DataFrame(train_scores[:5000,:2],columns=['PC1','PC2'])
plot['RainTomorrow'] = train.RainTomorrow.iloc[:5000].to_numpy()
sns.scatterplot(data=plot,x='PC1',y='PC2',hue='RainTomorrow',alpha=.3)
plt.show()
```

Los pesos son coeficientes de los autovectores; algunas convenciones llaman cargas a esos pesos multiplicados por la raíz del autovalor. No confundir scores (filas) con pesos (variables). Si buscas generalización a estaciones nuevas, usa separación por localidad además del diseño temporal. La imputación por mediana es un punto de partida, no una solución universal.

## 13. Estrategias ante multicolinealidad

| Estrategia | Ventaja | Limitación |
|---|---|---|
| Eliminar variables redundantes | Interpretación más simple | Puede perder información útil |
| Construir variables físicas | Aprovecha conocimiento del dominio | Requiere justificar la transformación |
| Ridge | Estabiliza coeficientes mediante penalización L2 | Introduce sesgo; requiere ajustar hiperparámetro |
| Lasso | Puede generar coeficientes cero | Selección inestable entre predictores correlacionados |
| PCA | Componentes ortogonales en entrenamiento | Menor interpretabilidad y no supervisado |

Ejemplo: `MaxTemp-MinTemp` es amplitud térmica. No introducir simultáneamente amplitud, máxima y mínima en una regresión sin reconocer su relación algebraica exacta. Escalar por sí solo no resuelve multicolinealidad. La selección de variables y la elección de hiperparámetros se realizan dentro de la validación de entrenamiento.

## 14. Dependencia temporal y significancia

Una correlación calculada sobre todos los registros es descriptiva de esos registros. Los valores p e intervalos convencionales pueden ser demasiado optimistas por autocorrelación y dependencia espacial. Las tendencias comunes generan correlaciones espurias. Examina una estación, ordena fechas, respeta los huecos y compara asociaciones por estación del año. Para inferencia considera bootstrap por bloques (módulo 11), modelos temporales o errores HAC en regresiones con una estructura temporal apropiada. No aplicar HAC a filas concatenadas arbitrariamente de distintas estaciones.

## 15. Código reutilizable: `src/correlation.py`

Crea este archivo. Las funciones usan casos completos, rechazan infinitos y variables constantes cuando la medida no está definida.

```python
import numpy as np
import pandas as pd
from scipy import stats


def paired_values(x, y):
    a, b = np.asarray(x, float), np.asarray(y, float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Se requieren vectores del mismo tamaño")
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    if len(a) < 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Se requieren al menos dos pares finitos")
    return a, b


def sample_covariance(x, y):
    a, b = paired_values(x, y)
    return float(np.dot(a-a.mean(), b-b.mean())/(len(a)-1))


def pearson_r(x, y):
    a, b = paired_values(x, y)
    a, b = a-a.mean(), b-b.mean()
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    if denominator == 0:
        raise ValueError("Correlación indefinida para variables constantes")
    return float(np.clip(np.dot(a,b)/denominator,-1,1))


def spearman_r(x, y):
    a, b = paired_values(x,y)
    return pearson_r(stats.rankdata(a),stats.rankdata(b))


def _matrix(frame):
    a = np.asarray(frame, float)
    if a.ndim != 2 or a.shape[1] < 1:
        raise ValueError("Se requiere una matriz no vacía")
    a = a[~np.isnan(a).any(axis=1)]
    if len(a)<2 or not np.isfinite(a).all():
        raise ValueError("Se requieren filas completas finitas")
    return a


def partial_correlation(x, y, controls):
    z = np.asarray(controls,float)
    if z.ndim == 1:
        z = z[:,None]
    a = _matrix(np.column_stack([x,y,z]))
    C = np.column_stack([np.ones(len(a)),a[:,2:]])
    if np.linalg.matrix_rank(C) != C.shape[1] or len(a)<=C.shape[1]+1:
        raise ValueError("Controles redundantes o grados de libertad insuficientes")
    residual = a[:,:2]-C@np.linalg.lstsq(C,a[:,:2],rcond=None)[0]
    if np.any(np.linalg.norm(residual,axis=0)<=1e-12*np.maximum(1,np.linalg.norm(a[:,:2],axis=0))):
        raise ValueError("Varianza residual prácticamente nula")
    return pearson_r(residual[:,0],residual[:,1])


def vif_table(frame):
    a = _matrix(frame)
    s = a.std(axis=0)
    if np.any(s==0):
        raise ValueError("Predictores constantes")
    z = (a-a.mean(axis=0))/s
    result = []
    for j in range(z.shape[1]):
        y = z[:,j]
        X = np.delete(z,j,axis=1)
        residual = y-X@np.linalg.lstsq(X,y,rcond=None)[0] if X.shape[1] else y
        tolerance = np.dot(residual,residual)/np.dot(y,y)
        result.append(np.inf if tolerance<=1e-12 else 1/tolerance)
    names = frame.columns if isinstance(frame,pd.DataFrame) else range(z.shape[1])
    return pd.Series(result,index=names,name="VIF")


def condition_number(frame):
    a = _matrix(frame)
    if np.any(a.std(axis=0)==0):
        raise ValueError("Predictores constantes")
    z = (a-a.mean(axis=0))/a.std(axis=0)
    if np.linalg.matrix_rank(z)<z.shape[1]:
        return np.inf
    return float(np.linalg.cond(z))
```

## 16. Pruebas unitarias: `tests/test_correlation.py`

```python
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from src.correlation import (sample_covariance, pearson_r, spearman_r,
    partial_correlation, vif_table, condition_number)


def test_covariance():
    assert sample_covariance([16,18,20,22,24],[70,65,60,55,50]) == -25


def test_pearson():
    assert pearson_r([1,2,3],[6,4,2]) == pytest.approx(-1)


def test_missing():
    assert pearson_r([1,np.nan,3,4],[2,9,6,8]) == pytest.approx(1)


def test_constant():
    with pytest.raises(ValueError):
        pearson_r([1,1],[2,3])


def test_spearman_ties():
    x,y=[1,1,3,4],[1,3,2,4]
    assert spearman_r(x,y)==pytest.approx(stats.spearmanr(x,y).statistic)


def test_partial():
    z=np.array([-1,-1,1,1,0,0])
    a=np.array([1,-1,1,-1,0,0])
    b=np.array([0,0,0,0,1,-1])
    assert partial_correlation(z+a,z+b,z)==pytest.approx(0,abs=1e-12)


def test_vif_orthogonal():
    X=pd.DataFrame({'a':[1,-1,1,-1],'b':[1,1,-1,-1]})
    assert np.allclose(vif_table(X),1)


def test_vif_exact():
    X=pd.DataFrame({'a':[1,2,3,4],'b':[2,4,6,8]})
    assert np.isinf(vif_table(X)).all()
    assert np.isinf(condition_number(X))


def test_condition():
    assert condition_number([[1,1],[-1,1],[1,-1],[-1,-1]])==pytest.approx(1)


def test_vif_two_predictors():
    X=pd.DataFrame({'a':[1,2,3,4,5],'b':[2,1,4,3,5]})
    r=X.corr().iloc[0,1]
    assert np.allclose(vif_table(X),1/(1-r*r))
```

Desde la raíz: `python -m pytest tests/test_correlation.py -q`.

## 17. Ejercicios propuestos

1. Calcula manualmente la covarianza y Pearson de X=[1,2,3], Y=[2,4,6].
2. Explica por qué la covarianza cambia al expresar temperatura en Fahrenheit pero Pearson no.
3. Calcula Spearman y Kendall para [1,2,3,4] y [4,3,2,1].
4. Construye una relación determinista con Pearson cero.
5. Construye la matriz de correlación meteorológica y cuenta los pares válidos.
6. Compara Pearson y Spearman de Rainfall y Humidity3pm; explica posibles diferencias.
7. Calcula correlación parcial de MaxTemp y Humidity3pm controlando MinTemp.
8. Si R² auxiliar es 0,96, calcula el VIF y el factor de aumento del error estándar.
9. Demuestra colinealidad exacta al incluir MinTemp, MaxTemp y amplitud térmica.
10. Calcula el número de condición de las variables meteorológicas estandarizadas.
11. Ajusta PCA con entrenamiento cronológico y selecciona el mínimo número de componentes que explique al menos 90% de la varianza de entrenamiento.
12. Redacta una conclusión científica que distinga asociación, causalidad, relevancia predictiva y dependencia temporal.

## 18. Soluciones

1. Medias 2 y 4; suma de productos centrados 4; covarianza 2; desviaciones 1 y 2; r=1.
2. Fahrenheit = 1,8·Celsius+32. La covarianza con una variable no transformada se multiplica por 1,8; el mismo factor aparece en el denominador de Pearson y se cancela.
3. Ambos son −1 porque el orden es exactamente inverso.
4. X=[−2,−1,0,1,2], Y=X²; simetría implica covarianza cero, aunque Y depende de X.
5. `df[features].corr()` y `valid.T @ valid`, con `valid=df[features].notna().astype(int)`. Reporta denominadores y compara con casos completos.
6. `df[['Rainfall','Humidity3pm']].corr(method='pearson')` y `method='spearman'`. La masa en cero, los empates, valores extremos y la no linealidad pueden alterar ambos coeficientes; observa el gráfico antes de concluir.
7. `from src.correlation import partial_correlation; partial_correlation(df.MaxTemp, df.Humidity3pm, df.MinTemp)`. Es asociación residual lineal, no causal.
8. VIF=1/(1−0,96)=25; aumento del error estándar =5.
9. La tercera variable es la diferencia de las otras dos; las columnas son linealmente dependientes. Comprueba con `vif_table(df.assign(Amplitude=df.MaxTemp-df.MinTemp)[['MinTemp','MaxTemp','Amplitude']])`.
10. `from src.correlation import condition_number; condition_number(df[features])`. Reporta el resultado junto con autovalores y decisiones sobre faltantes.
11. `k = np.searchsorted(ratio.cumsum(), .9) + 1`. Selecciona `train_scores[:,:k]` y `test_scores[:,:k]`. El 90% es un criterio didáctico, no garantía de buen desempeño predictivo.
12. Ejemplo de redacción: «Se cuantificó la asociación lineal y monótona entre variables meteorológicas en los registros disponibles. Las asociaciones pueden variar por localidad y estación del año. No se estableció causalidad; la utilidad predictiva debe evaluarse en datos futuros y la incertidumbre debe considerar dependencia temporal». Completa con tus resultados reales, tamaños muestrales y limitaciones.

## 19. Informe reproducible y estructura

```text
estadistica-computacional/
├── docs/10_correlacion_multicolinealidad.md
├── notebooks/10_correlacion_multicolinealidad.ipynb
├── src/correlation.py
├── tests/test_correlation.py
├── data/raw/weatherAUS.csv
└── results/
    ├── figures/
    └── tables/
```

```python
from src.correlation import vif_table
out = ROOT/'results/tables'
out.mkdir(parents=True,exist_ok=True)
complete.corr().to_csv(out/'correlation_complete.csv')
counts.to_csv(out/'correlation_pair_counts.csv')
vif_table(complete).to_csv(out/'vif.csv')
weights.to_csv(out/'pca_weights.csv')
```

Documenta el período analizado, número de filas válidas, tratamiento de faltantes, criterios de selección, versión de bibliotecas y semilla. Conserva los datos originales intactos.

## 20. Bibliografía y continuación

- James et al., *An Introduction to Statistical Learning*, https://www.statlearning.com/ (regresión, regularización y aprendizaje no supervisado).
- NIST/SEMATECH e-Handbook of Statistical Methods, https://www.itl.nist.gov/div898/handbook/.
- SciPy, documentación de estadística: https://docs.scipy.org/doc/scipy/reference/stats.html.
- Statsmodels, documentación: https://www.statsmodels.org/.
- Scikit-learn, guía de PCA y preprocesamiento: https://scikit-learn.org/stable/user_guide.html.
- Dataset: https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package.

Siguiente módulo: Bootstrap y simulación Monte Carlo. Estudiaremos remuestreo, intervalos percentiles y BCa, error Monte Carlo y bootstrap por bloques para series dependientes.
