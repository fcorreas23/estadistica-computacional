# Módulo 12 — Regresión y análisis de sensibilidad

**Curso:** Estadística Computacional para Ciencia de Datos  
**Dataset:** [Weather in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), `weatherAUS.csv`  
**Requisitos:** módulos 1–11, Python, Pandas, NumPy, SciPy, Statsmodels y Scikit-learn.

## 1. Objetivos

- Derivar los estimadores de mínimos cuadrados y comprender su conexión con la optimización.
- Interpretar coeficientes, residuos y medidas de ajuste sin confundir asociación con causalidad.
- Construir modelos lineales y logísticos, evaluar regularización y evitar fuga de información.
- Evaluar predicciones fuera de muestra, calibración y sensibilidad a cambios en las entradas.
- Documentar resultados y limitaciones de forma reproducible.

Instala las dependencias adicionales en el entorno del proyecto:

```bash
pip install numpy pandas scipy matplotlib seaborn statsmodels scikit-learn pytest jupyterlab
pip freeze > requirements.txt
```

Usaremos `notebooks/12_regresion_sensibilidad.ipynb`, `src/regression.py` y `tests/test_regression.py`. Todos los bloques del laboratorio están pensados para ejecutarse desde el Notebook ubicado en `notebooks/`. Los ejemplos numéricos pequeños son didácticos, no resultados del CSV real.

## 2. Qué es un modelo de regresión

Un modelo representa una relación entre una respuesta $Y$ y un conjunto de predictores $X$. Podemos perseguir tres objetivos distintos: descripción, inferencia o predicción. Un buen predictor no es necesariamente una causa. Una variable omitida puede confundir una asociación y un modelo con alta precisión predictiva puede tener coeficientes difíciles de interpretar.

| Problema | Respuesta | Modelo inicial |
|---|---|---|
| Estimar temperatura máxima diaria | Continua | Regresión lineal |
| Predecir lluvia mañana | Binaria | Regresión logística |

Definimos dos momentos de decisión: para temperatura máxima, a las 9 h de hoy (estimación de la máxima del día, no necesariamente una máxima que aún no haya ocurrido); para lluvia mañana, después de disponer de los registros diarios de hoy. No se utilizarán mediciones futuras.

## 3. Regresión lineal simple

$$Y_i=\beta_0+\beta_1 x_i+\varepsilon_i.$$

- $\beta_0$: intercepto; media condicional en $x=0$, si ese valor es interpretable.
- $\beta_1$: cambio de la media condicional por unidad de $x$.
- $\varepsilon_i$: error aleatorio no observado.
- $e_i=y_i-\hat y_i$: residuo observado después del ajuste.

El objetivo de mínimos cuadrados es minimizar

$$SSE(\beta_0,\beta_1)=\sum_i(y_i-\beta_0-\beta_1x_i)^2.$$

Derivando respecto a los coeficientes:

$$\frac{\partial SSE}{\partial\beta_0}=-2\sum_i(y_i-\beta_0-\beta_1x_i)=0,$$

$$\frac{\partial SSE}{\partial\beta_1}=-2\sum_i x_i(y_i-\beta_0-\beta_1x_i)=0.$$

De la primera ecuación obtenemos $\hat\beta_0=\bar y-\hat\beta_1\bar x$. Al sustituir en la segunda:

$$\hat\beta_1=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2}=\frac{s_{xy}}{s_x^2}=r\frac{s_y}{s_x}.$$

### Ejemplo manual

| Temperatura a las 9 h, x | Máxima, y | x menos su media | y menos su media | Producto |
|---:|---:|---:|---:|---:|
| 10 | 16 | -2 | -3 | 6 |
| 12 | 19 | 0 | 0 | 0 |
| 14 | 22 | 2 | 3 | 6 |

$\bar x=12$, $\bar y=19$, pendiente $12/8=1.5$, intercepto $19-1.5(12)=1$.

Por tanto, $\hat y=1+1.5x$. Para x=13, la predicción es 20.5 °C. No extrapoles sin justificación fuera del dominio observado. Estos tres puntos son deliberadamente colineales para facilitar el cálculo.

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
x = np.array([10, 12, 14])
y = np.array([16, 19, 22])
fit = stats.linregress(x, y)
print(fit.slope, fit.intercept)
plt.scatter(x, y)
plt.plot(x, fit.intercept + fit.slope*x)
plt.xlabel('Temperatura 9 h (°C)')
plt.ylabel('Máxima (°C)')
plt.show()
```

## 4. Regresión múltiple y formulación matricial

$$Y_i=\beta_0+\beta_1x_{i1}+\cdots+\beta_px_{ip}+\varepsilon_i.$$

La pendiente parcial representa una asociación manteniendo constantes los otros predictores del modelo. Si hay interacción, esa interpretación depende de los valores de otras variables.

Sea $A$ la matriz de diseño con una columna de unos y $p$ predictores, de dimensión $n\times(p+1)$. El vector de parámetros tiene dimensión $(p+1)\times1$.

$$\mathbf y=A\beta+\varepsilon,\qquad J(\beta)=\frac{1}{2n}\|A\beta-\mathbf y\|^2.$$

$$\nabla J=\frac{A^T(A\beta-\mathbf y)}{n},\qquad H=\frac{A^TA}{n}.$$

El Hessiano es semidefinido positivo; si A tiene rango columna completo, es definido positivo y existe un mínimo único. Igualando el gradiente a cero se obtienen las ecuaciones normales:

$$A^TA\hat\beta=A^T\mathbf y.$$

La solución formal es $(A^TA)^{-1}A^T\mathbf y$ cuando la inversa existe. En la práctica no calculamos explícitamente esa inversa: QR o SVD son alternativas numéricamente más estables. Si existe colinealidad exacta, los coeficientes no son identificables individualmente.

```python
A = np.column_stack([np.ones(len(x)), x])
beta, residuals, rank, singular_values = np.linalg.lstsq(A, y, rcond=None)
print(beta, rank)
```

## 5. Descenso del gradiente

La regla iterativa es

$$\beta^{(k+1)}=\beta^{(k)}-\eta\nabla J(\beta^{(k)}).$$

$\eta$ es la tasa de aprendizaje. Para la pérdida cuadrática anterior y rango completo, una tasa fija entre cero y $2/L$, donde $L=\lambda_{max}(A^TA/n)$, garantiza convergencia. El escalado mejora el condicionamiento y puede acelerar la convergencia.

Ejemplo: x=(-1,0,1), y=(1,3,5), beta inicial=(0,0). El gradiente inicial es (-3,-4/3). Con eta=0.1, el primer paso produce (0.3,0.133333). El óptimo es (3,2).

```python
x = np.array([-1., 0., 1.])
y = np.array([1., 3., 5.])
A = np.column_stack([np.ones(len(x)), x])
beta = np.zeros(2)
history = []
for k in range(300):
    r = A @ beta - y
    history.append(np.mean(r**2)/2)
    beta -= 0.1 * A.T @ r / len(y)
print(beta)
plt.plot(history)
plt.yscale('log')
plt.xlabel('Iteración')
plt.ylabel('Pérdida J')
plt.show()
```

No confundas el valor de la función objetivo con la norma del gradiente. Ambas son útiles como criterios de convergencia; una pérdida pequeña no garantiza un mínimo si el problema no es convexo.

## 6. Supuestos e inferencia en regresión lineal

Para interpretar OLS como estimador insesgado se requiere, entre otras condiciones, que la media condicional del error dado el diseño sea cero. Para los errores estándar clásicos, se requiere una estructura de errores no correlacionados y homocedásticos; la normalidad permite inferencia exacta clásica en muestras pequeñas bajo los demás supuestos. La normalidad de los predictores no es un requisito.

| Diagnóstico | Qué buscar | Posible respuesta |
|---|---|---|
| Residuos vs ajustados | Curvatura, forma de abanico | Transformación, términos no lineales, HC3 |
| Q-Q de residuos | Colas o asimetría | Revisar modelo y supuestos inferenciales |
| Autocorrelación de residuos | Dependencia temporal | HAC, modelos temporales |
| VIF y rango de diseño | Predictores redundantes | Revisar variables, Ridge |
| Distancia de Cook | Influencia elevada | Investigar, no eliminar automáticamente |

Los errores estándar robustos HC3 no corrigen autocorrelación. HAC puede tratar dependencia temporal bajo condiciones adecuadas; no arregla una especificación incorrecta ni dependencia espacial arbitraria. Un intervalo de predicción individual incluye variabilidad residual, por lo que generalmente es más ancho que un intervalo para la media condicional.

## 7. Métricas de regresión

$$MAE=\frac1n\sum_i|y_i-\hat y_i|,$$
$$MSE=\frac1n\sum_i(y_i-\hat y_i)^2,\qquad RMSE=\sqrt{MSE},$$
$$R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}.$$

MAE y RMSE tienen las unidades de la respuesta, MSE tiene unidades al cuadrado. RMSE penaliza más los errores grandes. R² puede ser negativo fuera de muestra; si la respuesta es constante, la expresión matemática no está definida. No es una medida de causalidad.

Ejemplo: y=(20,25,30), pred=(22,24,27). MAE=2, MSE=14/3, RMSE≈2.160, R²=0.72.

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
y, pred = [20,25,30], [22,24,27]
print(mean_absolute_error(y,pred), np.sqrt(mean_squared_error(y,pred)), r2_score(y,pred))
```

## 8. Regresión logística

Una regresión lineal aplicada a una respuesta binaria puede producir predicciones fuera de [0,1]. La logística modela la probabilidad condicional:

$$p(x)=P(Y=1\mid X=x)=\frac{1}{1+e^{-z}},\qquad z=\beta_0+\sum_j\beta_jx_j.$$

Despejando se obtiene el logit:

$$\log\frac{p}{1-p}=z.$$

Los odds son $p/(1-p)$ y $e^{\beta_j}$ es la razón de odds por una unidad de cambio de x, manteniendo los otros predictores constantes (sin interacción). No es una razón de probabilidades ni un cambio porcentual constante en p.

Ejemplo: $z=-4+0.06h$, donde h es humedad en puntos porcentuales. Para h=50, z=-1 y p≈0.269; para h=80, z=0.8 y p≈0.690. El odds ratio para 10 puntos de humedad es $e^{0.6}\approx1.822$. Los coeficientes son simulados.

```python
from scipy.special import expit
h = np.linspace(0,100,201)
plt.plot(h,expit(-4+.06*h))
plt.xlabel('Humedad (%)')
plt.ylabel('Probabilidad de lluvia')
plt.ylim(0,1)
plt.show()
```

## 9. Máxima verosimilitud y log-loss

Bajo un modelo Bernoulli condicional independiente:

$$L(\beta)=\prod_i p_i^{y_i}(1-p_i)^{1-y_i}.$$

La log-verosimilitud negativa promedio es

$$J(\beta)=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)].$$

Equivalentemente $J=n^{-1}\sum_i[\log(1+e^{z_i})-y_i z_i]$. El gradiente es $A^T(p-y)/n$ y el Hessiano es $A^TWA/n$, con $W=\operatorname{diag}(p_i(1-p_i))$. La convexidad no garantiza un estimador finito sin regularización: la separación completa puede hacer divergir los coeficientes.

```python
z = np.array([-2., 1., 3.])
y = np.array([0,1,1])
# Forma estable incluso con logits de gran magnitud
loss = np.logaddexp(0, np.where(y == 1, -z, z)).mean()
print(loss)
```

## 10. Regularización: Ridge y Lasso

Para regresión lineal, con intercepto no penalizado, una convención es:

$$J_{ridge}=\frac{1}{2n}\|y-A\beta\|^2+\frac{\lambda}{2}\sum_{j=1}^p\beta_j^2,$$
$$J_{lasso}=\frac{1}{2n}\|y-A\beta\|^2+\lambda\sum_{j=1}^p|\beta_j|.$$

Ridge reduce la magnitud de los coeficientes y mejora estabilidad ante colinealidad. Lasso puede llevar coeficientes a cero, pero entre variables muy correlacionadas la selección puede ser inestable. La penalización introduce sesgo a cambio de potencial reducción de varianza. La escala de los predictores importa, por eso ajustaremos `StandardScaler` solamente sobre entrenamiento.

Las convenciones de penalización dependen de la biblioteca: `Ridge(alpha=...)` usa SSE sin dividir por n; `Lasso(alpha=...)` usa SSE/(2n). En logística de Scikit-learn, C es inverso de la fuerza de regularización. No compares sus valores numéricos como si fueran la misma lambda.

## 11. Métricas de clasificación

| | Predicción 0 | Predicción 1 |
|---|---:|---:|
| Real 0 | TN | FP |
| Real 1 | FN | TP |

$$Accuracy=\frac{TP+TN}{N},\quad Precision=\frac{TP}{TP+FP},\quad Recall=\frac{TP}{TP+FN},$$
$$Specificity=\frac{TN}{TN+FP},\quad F1=\frac{2PR}{P+R}.$$

Ejemplo: TN=70, FP=10, FN=8, TP=12. Accuracy=0.82, precision≈0.545, recall=0.60, especificidad=0.875, F1≈0.571. Un modelo que siempre predice no lluvia logra 80% de accuracy pero recall cero. Por eso necesitamos más de una métrica.

ROC representa TPR frente a FPR para diferentes umbrales. ROC-AUC resume la capacidad de ordenar positivos por encima de negativos; 0.5 corresponde a una referencia sin discriminación. Precision-Recall es informativa cuando la clase positiva es minoritaria. Average precision resume esa curva con una convención distinta de la integración trapezoidal. La referencia de un clasificador sin información para AP es aproximadamente la prevalencia positiva.

## 12. Calibración, umbral y costos

Un modelo calibrado que asigna p≈0.7 a muchas observaciones debería acertar lluvia aproximadamente en el 70% de ellas. Una buena discriminación no garantiza calibración. El Brier score mide el error cuadrático de las probabilidades:

$$BS=\frac1n\sum_i(p_i-y_i)^2.$$

El umbral de clasificación no tiene que ser 0.5. Con costos constantes $C_{FP}$ y $C_{FN}$, probabilidades calibradas y costos de decisiones correctas nulos, se predice lluvia si $p>C_{FP}/(C_{FP}+C_{FN})$. Para costos 1 y 4, el umbral es 0.2. En la práctica también puede seleccionarse mediante validación, nunca mediante el conjunto de prueba.

## 13. Laboratorio: cargar y dividir los datos

```python
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn import metrics

root = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
df = pd.read_csv(root/'data/raw/weatherAUS.csv', parse_dates=['Date'])
df = df.dropna(subset=['Date', 'Location']).sort_values('Date').reset_index(drop=True)
assert not df.duplicated(['Date','Location']).any(), 'Revisar duplicados antes de continuar'
# Cortes didácticos basados en fechas únicas; no separar filas del mismo día.
dates = np.sort(df['Date'].unique())
a, b = dates[int(.6*len(dates))], dates[int(.8*len(dates))]
# Un día de embargo para etiquetas del día siguiente.
train = df[df.Date < pd.Timestamp(a)-pd.Timedelta(days=1)].copy()
valid = df[(df.Date >= a)&(df.Date < pd.Timestamp(b)-pd.Timedelta(days=1))].copy()
test = df[df.Date >= b].copy()
print(train.Date.agg(['min','max']), valid.Date.agg(['min','max']), test.Date.agg(['min','max']))
```

Todos los registros de una fecha quedan en una partición. No se imputan respuestas faltantes. El test queda reservado para evaluación final; no modificar hiperparámetros después de observarlo. El objetivo es generalizar a fechas futuras de estaciones conocidas, no necesariamente a nuevas estaciones. Para esto último se requiere una validación espacial adicional.

## 14. Laboratorio: regresión de temperatura máxima

```python
num = ['MinTemp','Temp9am','Humidity9am','Pressure9am','WindSpeed9am']
# MinTemp debe estar disponible a las 9 h según el protocolo local;
# si no lo está, retírala de num antes del entrenamiento.
cat = ['Location','WindDir9am']
features = num+cat

def preprocess(num, cat):
    return ColumnTransformer([
        ('num', Pipeline([('imputer',SimpleImputer(strategy='median')),
                          ('scale',StandardScaler())]), num),
        ('cat', Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),
                          ('onehot',OneHotEncoder(handle_unknown='ignore'))]), cat)
    ])

def xy(part, cols, target):
    p = part.dropna(subset=[target])
    return p[cols], p[target]

Xtr,ytr = xy(train,features,'MaxTemp')
Xva,yva = xy(valid,features,'MaxTemp')
Xte,yte = xy(test,features,'MaxTemp')
models = {'baseline':DummyRegressor(strategy='mean'),
          'OLS':LinearRegression(), 'Ridge':Ridge(alpha=10),
          'Lasso':Lasso(alpha=.01,max_iter=10000)}
rows=[]; fitted={}
for name, model in models.items():
    pipe = Pipeline([('prep',preprocess(num,cat)),('model',model)])
    pipe.fit(Xtr,ytr)
    pred = pipe.predict(Xva)
    rows.append({'model':name,'MAE':metrics.mean_absolute_error(yva,pred),
                 'RMSE':np.sqrt(metrics.mean_squared_error(yva,pred)),
                 'R2':metrics.r2_score(yva,pred)})
    fitted[name]=pipe
scores=pd.DataFrame(rows).sort_values('RMSE')
print(scores)
chosen = fitted[scores.iloc[0]['model']]
pred = chosen.predict(Xte)
print('RMSE test:',np.sqrt(metrics.mean_squared_error(yte,pred)))
plt.scatter(pred,yte-pred,s=5,alpha=.15)
plt.axhline(0,color='black')
plt.xlabel('Predicción'); plt.ylabel('Residuo'); plt.show()
```

Las variables de la tarde, la propia máxima y la insolación diaria completa quedan excluidas para el objetivo de las 9 h. La comparación usa una misma partición y métricas. La selección por RMSE es una decisión didáctica; en una aplicación puede preferirse MAE. Como extensión, construir una referencia de persistencia con la máxima del día anterior cuando esté disponible.

### Diagnóstico inferencial con Statsmodels

```python
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
import statsmodels.api as sm
s = train.loc[train.Location.eq('Sydney'), ['Date','MaxTemp','Temp9am','Humidity9am']].dropna().sort_values('Date')
fit = smf.ols('MaxTemp ~ Temp9am + Humidity9am',data=s).fit(cov_type='HC3')
print(fit.summary())
print(het_breuschpagan(fit.resid,fit.model.exog))
sm.qqplot(fit.resid,line='s'); plt.show()
# HAC ilustrativo: los retardos son filas, no necesariamente días cuando hay huecos.
print(fit.get_robustcov_results(cov_type='HAC',maxlags=7).summary())
```

No interpretes estos p-valores como definitivos si hay estacionalidad, dependencia o selección de variables no considerada. Para HAC diario formal se debe verificar la continuidad del calendario y justificar los retardos. El modelo inferencial no es idéntico al pipeline predictivo anterior.

## 15. Laboratorio: regresión logística para lluvia mañana

```python
num_l = ['MinTemp','MaxTemp','Rainfall','Humidity3pm','Pressure3pm','WindGustSpeed','Temp3pm']
cat_l = ['Location','WindGustDir','RainToday']
cols = num_l+cat_l

def binary_xy(part):
    q=part.loc[part.RainTomorrow.isin(['Yes','No'])]
    return q[cols], q.RainTomorrow.map({'No':0,'Yes':1}).astype(int)

A, u = binary_xy(train)
B, v = binary_xy(valid)
C, w = binary_xy(test)
logit = Pipeline([('prep',preprocess(num_l,cat_l)),
                  ('model',LogisticRegression(max_iter=2000,C=1))])
logit.fit(A,u)
base=DummyClassifier(strategy='prior').fit(A,u)
pv=logit.predict_proba(B)[:,1]
print('AP valid:',metrics.average_precision_score(v,pv))
# Selección de umbral exclusivamente en validación
thresholds=np.linspace(.05,.95,91)
table=pd.DataFrame({'threshold':thresholds,'F1':[metrics.f1_score(v,pv>=t,zero_division=0) for t in thresholds]})
t=float(table.loc[table.F1.idxmax(),'threshold'])
pt=logit.predict_proba(C)[:,1]
pred=pt>=t
print('Umbral:',t)
print(metrics.classification_report(w,pred,zero_division=0))
print(metrics.confusion_matrix(w,pred,labels=[0,1]))
for name, prob in [('Logit',pt),('Baseline',base.predict_proba(C)[:,1])]:
    print(name, 'ROC-AUC', metrics.roc_auc_score(w,prob),
          'AP',metrics.average_precision_score(w,prob),
          'Brier',metrics.brier_score_loss(w,prob),
          'Log-loss',metrics.log_loss(w,prob))
```

Estas métricas requieren que los conjuntos de evaluación contengan ambas clases. No imputamos `RainTomorrow` ni la incluimos como predictor. Las mediciones diarias se utilizan solo bajo el supuesto de disponibilidad al final del día.

```python
from sklearn.calibration import CalibrationDisplay
metrics.RocCurveDisplay.from_predictions(w,pt); plt.show()
metrics.PrecisionRecallDisplay.from_predictions(w,pt); plt.show()
CalibrationDisplay.from_predictions(w,pt,n_bins=10,strategy='quantile'); plt.show()
```

## 16. Validación cruzada temporal y fuga de información

No usar `KFold(shuffle=True)` como evaluación principal cuando el objetivo es predecir el futuro. Tampoco ajustar imputadores, escaladores, PCA o selección de características sobre todos los datos antes de dividir.

Ejemplo de selección de C usando solo entrenamiento y pliegues por fechas, con embargo de un día:

```python
q=train.loc[train.RainTomorrow.isin(['Yes','No'])].reset_index(drop=True)
days=np.sort(q.Date.unique())
splits=[]
for i,j in TimeSeriesSplit(n_splits=4).split(days):
    stop=pd.Timestamp(days[j[0]])-pd.Timedelta(days=1)
    ii=np.flatnonzero(q.Date.isin(days[i]) & (q.Date<stop))
    jj=np.flatnonzero(q.Date.isin(days[j]))
    splits.append((ii,jj))
search=GridSearchCV(logit,{'model__C':[.01,.1,1,10]},cv=splits,
                    scoring='average_precision',n_jobs=2)
search.fit(q[cols],q.RainTomorrow.map({'No':0,'Yes':1}))
print(search.best_params_,search.best_score_)
```

Este bloque es una alternativa al ajuste fijo de la sección 15. Si se adopta, debe ejecutarse antes de abrir el test, recalcular el umbral en validación con `search.best_estimator_` y evaluar una única vez el modelo final. No se reportan los resultados de la búsqueda como desempeño independiente. Los cortes deben adaptarse si los pliegues no tienen ambas clases.

## 17. Análisis de sensibilidad local

Pregunta: ¿cómo cambia la salida de un modelo si modificamos una entrada y mantenemos las restantes constantes?

Para un modelo lineal sin interacciones, $\partial\hat y/\partial x_j=\beta_j$. Para logística:

$$\frac{\partial p}{\partial x_j}=\beta_j p(1-p).$$

El cambio depende del punto de evaluación; cerca de p=0.5 la derivada tiene mayor magnitud. Si las entradas están estandarizadas, los coeficientes corresponden a cambios por desviación estándar; para volver a unidades originales divide por la escala del predictor.

Una aproximación numérica central es

$$\frac{\partial f}{\partial x_j}\approx\frac{f(x+h e_j)-f(x-h e_j)}{2h}.$$

Ejemplo con p=0.5 y beta=0.06: derivada=0.015 por punto de humedad, es decir 1.5 puntos porcentuales de probabilidad por punto de humedad para cambios infinitesimales.

```python
# Escenario realista de referencia: una fila observada de validación.
row=B.dropna(subset=['Humidity3pm']).iloc[[0]].copy()
h0=float(row.Humidity3pm.iloc[0])
scenarios=pd.concat([row]*len(range(-10,11)),ignore_index=True)
scenarios['Humidity3pm']=np.clip(h0+np.arange(-10,11),0,100)
prob=logit.predict_proba(scenarios)[:,1]
plt.plot(scenarios.Humidity3pm,prob,marker='o')
plt.xlabel('Humedad (%)'); plt.ylabel('Probabilidad estimada'); plt.show()
```

Este escenario es sensibilidad del modelo, no efecto causal de modificar humedad. Cambiar solo una entrada puede crear combinaciones meteorológicas poco plausibles. En los límites físicos utiliza diferencias unilaterales o cambios de escenario permitidos.

## 18. Sensibilidad global, importancia y dependencia

La sensibilidad global estudia cómo varía la salida cuando las entradas cambian conjuntamente sobre una distribución especificada. No existe una importancia universal: depende del modelo, de la distribución de entrada y de la métrica.

### Importancia por permutación

```python
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
# Usar validación para exploración del modelo; evitar ajustar decisiones sobre test.
imp=permutation_importance(logit,B,v,scoring='average_precision',n_repeats=5,random_state=42,n_jobs=2)
print(pd.Series(imp.importances_mean,index=cols).sort_values(ascending=False))
PartialDependenceDisplay.from_estimator(logit,B,['Humidity3pm'],kind='both',subsample=50,random_state=42)
plt.show()
```

Permutar una columna rompe sus asociaciones con otras. Con variables redundantes puede subestimar importancia individual o generar escenarios irreales. Para series temporales conviene considerar permutaciones por bloques o grupos y para predictores correlacionados, alternativas condicionales. PDP promedia predicciones sustituyendo una entrada; ICE muestra curvas por individuo. Ambos pueden evaluar regiones de baja densidad.

### Monte Carlo y sensibilidad global

Para entradas independientes, los índices de Sobol de primer orden se definen como $S_j=\operatorname{Var}(E[Y\mid X_j])/\operatorname{Var}(Y)$, y los totales como $S_{T_j}=E[\operatorname{Var}(Y\mid X_{-j})]/\operatorname{Var}(Y)$. El total incluye interacciones. No aplicar sin más la descomposición clásica a temperatura y humedad correlacionadas.

Ejemplo exacto: X1 y X2 uniformes independientes en [0,1], Y=2X1+X2. Las varianzas de los términos son 4/12 y 1/12, por tanto S1=0.8 y S2=0.2. Como no hay interacciones, los índices totales coinciden.

```python
rng=np.random.default_rng(42)
a=rng.random((100000,2)); b=rng.random((100000,2))
f=lambda x: 2*x[:,0]+x[:,1]
ya,yb=f(a),f(b)
V=np.var(np.concatenate([ya,yb]),ddof=1)
for j in range(2):
    ab=a.copy(); ab[:,j]=b[:,j]
    yab=f(ab)
    first=np.mean(yb*(yab-ya))/V
    total=np.mean((ya-yab)**2)/(2*V)
    print(j,first,total)
```

Para el clima, otra alternativa es simular escenarios respetando correlaciones y restricciones físicas, comparando las distribuciones de probabilidades predichas entre escenarios. No confundir variabilidad de salida por entradas con incertidumbre de los parámetros del modelo.

## 19. Código reutilizable: `src/regression.py`

Copia el siguiente bloque completo. Las funciones educativas utilizan NumPy y SciPy y no imputan datos automáticamente.

```python
import numpy as np
from scipy.special import expit


def _design(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not len(y):
        raise ValueError('Dimensiones incompatibles')
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Se requieren datos finitos')
    return np.column_stack((np.ones(len(y)), X)), y


def ols_fit(X, y):
    A, y = _design(X, y)
    beta, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    if rank < A.shape[1]:
        raise ValueError('Diseño sin rango completo')
    return beta


def linear_gradient_descent(X, y, lr=0.01, steps=1000):
    A, y = _design(X, y)
    if not np.isfinite(lr) or lr <= 0 or not isinstance(steps, int) or steps < 1:
        raise ValueError('lr y steps deben ser positivos')
    L = np.linalg.norm(A, 2)**2 / len(y)
    if lr >= 2/L:
        raise ValueError('Tasa demasiado grande para esta función cuadrática')
    beta = np.zeros(A.shape[1])
    history = []
    for _ in range(steps):
        r = A @ beta - y
        history.append(float(np.mean(r**2)/2))
        beta -= lr * (A.T @ r / len(y))
    history.append(float(np.mean((A @ beta-y)**2)/2))
    return beta, np.array(history)


def logistic_probability(X, beta):
    X = np.asarray(X, dtype=float)
    beta = np.asarray(beta, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or beta.shape != (X.shape[1]+1,) or not np.isfinite(X).all() or not np.isfinite(beta).all():
        raise ValueError('Entradas incompatibles o no finitas')
    return expit(beta[0] + X @ beta[1:])


def logistic_loss(y, logits):
    y, z = np.asarray(y, float), np.asarray(logits, float)
    if y.shape != z.shape or not y.size or not np.isin(y, [0,1]).all() or not np.isfinite(z).all():
        raise ValueError('Etiquetas binarias y logits finitos requeridos')
    return float(np.mean(np.logaddexp(0, np.where(y == 1, -z, z))))


def local_sensitivity(predict, x, j, h=1e-3):
    x = np.asarray(x, float)
    if x.ndim != 1 or not np.isfinite(x).all() or not 0 <= j < len(x) or not np.isfinite(h) or h <= 0:
        raise ValueError('Entrada, índice o paso inválido')
    a, b = x.copy(), x.copy()
    a[j] += h
    b[j] -= h
    return float((predict(a)-predict(b))/(2*h))


def regression_metrics(y, pred):
    y, pred = np.asarray(y,float), np.asarray(pred,float)
    if y.ndim != 1 or y.shape != pred.shape or not y.size or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError('Vectores finitos compatibles requeridos')
    r = y-pred
    mse = np.mean(r*r)
    tss = np.sum((y-y.mean())**2)
    return {'mae': float(np.mean(abs(r))), 'mse': float(mse), 'rmse': float(np.sqrt(mse)), 'r2': float(1-np.sum(r*r)/tss) if tss > 0 else np.nan}
```

## 20. Pruebas unitarias: `tests/test_regression.py`

```python
import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import log_loss, r2_score
from src.regression import *


def test_ols():
    np.testing.assert_allclose(ols_fit([1,2,3], [3,5,7]), [1,2])

def test_ols_rank():
    with pytest.raises(ValueError): ols_fit([[1,2],[2,4],[3,6]], [1,2,3])

def test_gradient():
    b,h = linear_gradient_descent([-1,0,1],[1,3,5],lr=.1,steps=500)
    np.testing.assert_allclose(b,[3,2],atol=1e-8)
    assert np.all(np.diff(h)<=1e-12)

def test_gradient_lr():
    with pytest.raises(ValueError): linear_gradient_descent([1,2,3],[1,2,3],lr=10)

def test_logistic():
    np.testing.assert_allclose(logistic_probability([0,1],[0,2]), expit([0,2]))

def test_logloss():
    assert logistic_loss([0,1],[-1,2]) == pytest.approx(log_loss([0,1],expit([-1,2])))

def test_stable_loss():
    assert logistic_loss([0,1],[-1000,1000]) == pytest.approx(0)

def test_bad_labels():
    with pytest.raises(ValueError): logistic_loss([0,2],[1,2])

def test_sensitivity():
    assert local_sensitivity(lambda x: x[0]**2+x[1], [3,4],0) == pytest.approx(6)

def test_metrics():
    y,p=[1,2,3],[1,3,2]
    assert regression_metrics(y,p)['r2']==pytest.approx(r2_score(y,p))
    assert regression_metrics(y,p)['mse']==pytest.approx(2/3)

def test_constant():
    assert np.isnan(regression_metrics([2,2],[1,2])['r2'])

def test_nonfinite():
    with pytest.raises(ValueError): ols_fit([1,np.nan],[2,3])
```

Desde la raíz ejecuta `python -m pytest -q tests/test_regression.py`. Las doce pruebas del código reutilizable fueron ejecutadas sobre datos pequeños en un entorno temporal. El CSV meteorológico no está disponible aquí y el laboratorio completo no se ha ejecutado sobre él.

## 21. Ejercicios

1. Calcula manualmente intercepto y pendiente para x=(1,2,3), y=(3,5,7).
2. Calcula el primer paso de descenso del gradiente del ejemplo de la sección 5 con eta=0.2.
3. Explica por qué invertir AᵀA puede ser problemático.
4. Calcula MAE, MSE y RMSE para y=(1,2,3), pred=(2,2,1).
5. Calcula p para un logit de -2, 0 y 2.
6. Interpreta un coeficiente logístico de 0.04 por punto de humedad.
7. Con TN=90, FP=10, FN=15, TP=35, calcula precisión, recall y F1.
8. Explica cómo elegir un umbral si un falso negativo cuesta cinco veces un falso positivo.
9. Compara OLS, Ridge y Lasso en validación meteorológica. ¿Cambian las métricas y la estabilidad de los coeficientes?
10. Ajusta el modelo logístico mediante validación temporal. Compara AP y Brier con el modelo de prevalencia.
11. Calcula la derivada logística para beta=0.04, p=0.2 y p=0.5. Explica la diferencia.
12. Calcula índices de Sobol analíticos para Y=X1+3X2 con entradas uniformes independientes en [0,1]. Repite con simulación y discute qué cambiaría si las entradas fueran dependientes.

## 22. Soluciones orientativas

1. Pendiente 2, intercepto 1. El modelo reproduce los tres puntos.
2. Gradiente inicial (-3,-4/3), beta nuevo (0.6, 0.266667).
3. El número de condición de AᵀA es el cuadrado del de A (rango completo, norma 2); una inversión amplifica problemas numéricos. Usar QR/SVD mediante lstsq.
4. MAE=1, MSE=5/3, RMSE≈1.291.
5. `expit([-2,0,2])` da aproximadamente 0.1192, 0.5, 0.8808.
6. Los odds se multiplican por exp(0.04)≈1.0408 por punto, manteniendo el resto fijo. No es un aumento de cuatro puntos porcentuales en probabilidad.
7. Precision=35/45≈0.7778, recall=35/50=0.7, F1=70/95≈0.7368.
8. Con probabilidades calibradas y costos constantes, umbral=1/(1+5)=1/6. Verificar consecuencias con validación y revisar calibración.
9. Usar `scores` de la sección 14. Para estabilidad, comparar los coeficientes en pliegues temporales con la misma codificación y escala o expresarlos en unidades originales. No hay ganador garantizado.
10. Seguir secciones 15–16 sin tocar test durante selección. Mayor AP es mejor y menor Brier es mejor. Reportar prevalencia y fechas. Los valores dependen del CSV.
11. Derivadas 0.0064 y 0.01 respectivamente. La sigmoide es más sensible cerca de p=0.5.
12. Varianzas 1/12 y 9/12; índices 0.1 y 0.9, iguales a los totales. Cambiar `f` en sección 18 a `lambda x: x[:,0]+3*x[:,1]`. Con dependencia, los términos de varianza no se suman de esta forma y los índices clásicos requieren reformulación.

## 23. Entrega reproducible del laboratorio

Guarda las métricas de validación y test, la matriz de confusión y gráficos de diagnóstico en `results/`. Documenta las fechas de partición, momento de predicción, predictores disponibles, hiperparámetros, semillas y limitaciones. Distingue desempeño predictivo, significancia estadística y sensibilidad del modelo. No reportes resultados simulados como resultados reales.

```python
out=root/'results/tables'; out.mkdir(parents=True,exist_ok=True)
scores.to_csv(out/'12_regression_validation.csv',index=False)
table.to_csv(out/'12_threshold_validation.csv',index=False)
```

## 24. Bibliografía y recursos

- James et al., *An Introduction to Statistical Learning*: https://www.statlearning.com/
- Hastie, Tibshirani y Friedman, *The Elements of Statistical Learning*: https://hastie.su.domains/ElemStatLearn/
- Scikit-learn, guía de usuario: https://scikit-learn.org/stable/user_guide.html
- Statsmodels: https://www.statsmodels.org/stable/index.html
- SciPy: https://docs.scipy.org/doc/scipy/

**Siguiente módulo:** proyecto integrador reproducible: auditoría, EDA, inferencia, modelamiento, evaluación temporal, análisis de sensibilidad y comunicación de resultados.
