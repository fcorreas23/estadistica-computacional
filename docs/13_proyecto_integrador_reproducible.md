# Módulo 13 — Proyecto integrador reproducible

**Curso:** Estadística Computacional para Ciencia de Datos  
**Dataset:** [Weather in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), `weatherAUS.csv`  
**Requisitos:** módulos 1–12, Python, NumPy, Pandas, SciPy, Matplotlib, Statsmodels, Scikit-learn y pytest.

## 1. Objetivos y protocolo científico

**Título:** Análisis estadístico y predicción de precipitaciones en Australia.

**Pregunta:** ¿Qué condiciones meteorológicas están asociadas con la lluvia al día siguiente y qué capacidad de predicción tienen en fechas posteriores a las utilizadas para entrenar?

Objetivo secundario: estimar la temperatura máxima diaria a partir de mediciones disponibles a las 9 h. No necesariamente se trata de una máxima que aún no haya ocurrido.

Definir antes de analizar:

- Unidad: registro de una localidad y fecha. No asumir independencia entre registros de la misma estación o de estaciones cercanas.
- Población de referencia: registros de las estaciones y períodos observados; no todos los días de toda Australia.
- Predicción principal: al finalizar el día, con las mediciones ya disponibles, estimar `RainTomorrow`.
- Estimando descriptivo: proporción de registros válidos con lluvia mañana (ponderación por registro, no por superficie ni estación).
- Hipótesis de asociación: humedad de la tarde mayor antes de días lluviosos. Para inferencia, especificar una estación y ajustar dependencia temporal.
- Métrica primaria de clasificación: Brier score, menor es mejor. Secundarias: log-loss, ROC-AUC, average precision y F1. Para regresión: MAE, RMSE, R².
- Seleccionar modelos y umbral solo con entrenamiento y validación; reservar test para la evaluación final. El protocolo no permite volver a ajustar después de ver el test.

## 2. Repositorio y entorno

```text
estadistica-computacional/
├── data/raw/weatherAUS.csv
├── data/processed/
├── docs/                    # módulos 01–13
├── notebooks/13_proyecto_integrador.ipynb
├── src/
│   ├── __init__.py
│   └── project.py           # nuevo; conservar módulos previos
├── tests/test_project.py
├── results/
│   ├── figures/
│   └── tables/
├── requirements.txt
├── .gitignore
└── README.md
```

Desde la raíz del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scipy matplotlib seaborn statsmodels scikit-learn pytest jupyterlab
pip freeze > requirements.txt
mkdir -p data/raw data/processed docs notebooks src tests results/{figures,tables}
touch src/__init__.py
jupyter lab
```

Guardar el CSV original sin modificaciones. Descargarlo manualmente de Kaggle y registrar su versión y fecha de descarga. No publicar el CSV sin revisar las condiciones de redistribución de la fuente. `.gitignore` sugerido:

```gitignore
.venv/
__pycache__/
.pytest_cache/
.ipynb_checkpoints/
.env
data/raw/*
data/processed/*
```

Conservar los resultados pequeños, código y documentación. Registrar las versiones de Python y bibliotecas. El código de las siguientes secciones es para un Notebook cuya carpeta de trabajo es `notebooks/`.

## 3. Código reutilizable: `src/project.py`

Copiar este bloque al archivo indicado antes de iniciar el laboratorio. La separación trabaja con fechas completas, no con índices de filas; elimina del entrenamiento y validación los registros cuyo objetivo del día siguiente alcanza el inicio de la partición posterior.

```python
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


def sha256_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()  # Python >= 3.11


def temporal_split(df, train_fraction=.6, val_fraction=.2, horizon=1):
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1 - train_fraction):
        raise ValueError('Fracciones inválidas')
    if not isinstance(horizon, int) or horizon < 0:
        raise ValueError('Horizonte inválido')
    dates = pd.to_datetime(df['Date'], errors='raise').dt.normalize()
    if dates.isna().any():
        raise ValueError('Fechas faltantes')
    unique = pd.DatetimeIndex(dates.unique()).sort_values()
    a = int(len(unique) * train_fraction)
    b = int(len(unique) * (train_fraction + val_fraction))
    if not 0 < a < b < len(unique):
        raise ValueError('No hay suficientes fechas')
    gap = pd.Timedelta(days=horizon)
    d1, d2 = unique[a], unique[b]
    parts = (df.loc[dates + gap < d1].copy(),
             df.loc[(dates >= d1) & (dates + gap < d2)].copy(),
             df.loc[dates >= d2].copy())
    if any(p.empty for p in parts):
        raise ValueError('Partición vacía tras aplicar horizonte')
    return parts


def binary_target(series):
    invalid = series.notna() & ~series.isin(['Yes', 'No'])
    if invalid.any():
        raise ValueError('Etiquetas inesperadas')
    return series.map({'No': 0, 'Yes': 1}).astype('Int64')


def choose_threshold(y, p, cost_fp=1, cost_fn=3):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError('Dimensiones inválidas')
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Etiquetas o probabilidades inválidas')
    if not np.isfinite([cost_fp, cost_fn]).all() or min(cost_fp, cost_fn) <= 0:
        raise ValueError('Costos inválidos')
    grid = np.linspace(0, 1, 101)
    costs = np.array([cost_fp * np.sum((p >= t) & (y == 0)) +
                      cost_fn * np.sum((p < t) & (y == 1)) for t in grid])
    return float(grid[np.argmin(costs)])


def daily_block_ci(daily, block=14, B=2000, seed=42):
    """IC percentil para promedio ponderado por número de registros.

    daily contiene sum_loss y n por día calendario consecutivo, incluidos
    días sin registros (sum_loss=0, n=0). Remuestrea bloques de días completos.
    """
    if not isinstance(daily.index, pd.DatetimeIndex) or daily.empty:
        raise ValueError('Se requiere índice de fechas')
    expected = pd.date_range(daily.index[0], daily.index[-1], freq='D')
    if not daily.index.equals(expected):
        raise ValueError('Fechas no consecutivas')
    if not isinstance(block, int) or not 1 <= block <= len(daily) or B < 2:
        raise ValueError('Bloque o B inválidos')
    a = daily[['sum_loss', 'n']].to_numpy(float)
    if not np.isfinite(a).all() or (a[:, 1] < 0).any() or a[:, 1].sum() <= 0:
        raise ValueError('Datos diarios inválidos')
    rng = np.random.default_rng(seed)
    n = len(a)
    out = []
    for _ in range(B):
        starts = rng.integers(0, n-block+1, size=int(np.ceil(n/block)))
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        total = a[idx].sum(axis=0)
        if total[1] > 0:
            out.append(total[0]/total[1])
    if len(out) < .95 * B:
        raise ValueError('Demasiadas réplicas sin registros')
    return float(a[:, 0].sum()/a[:, 1].sum()), np.quantile(out, [.025, .975])
```

## 4. Auditoría y trazabilidad

```python
import sys
from pathlib import Path
import json
import platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import sklearn

ROOT = Path('..').resolve()
sys.path.insert(0, str(ROOT))
from src.project import sha256_file, temporal_split, binary_target, choose_threshold, daily_block_ci

SEED = 42
DATA = ROOT / 'data/raw/weatherAUS.csv'
TABLES = ROOT / 'results/tables'
FIGURES = ROOT / 'results/figures'
for folder in (TABLES, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(DATA)
metadata = {'sha256': sha256_file(DATA), 'rows': len(raw),
            'columns': list(raw.columns), 'seed': SEED,
            'python': platform.python_version(), 'pandas': pd.__version__,
            'numpy': np.__version__, 'sklearn': sklearn.__version__}
(TABLES / 'metadata.json').write_text(json.dumps(metadata, indent=2))
df = raw.copy()
df['Date'] = pd.to_datetime(df['Date'], format='%Y-%m-%d', errors='raise')
assert df[['Date', 'Location']].notna().all().all()
assert not df.duplicated(['Date', 'Location']).any(), 'Investigar duplicados antes de seguir'
for col in ['RainToday', 'RainTomorrow']:
    binary_target(df[col])  # comprobar etiquetas, no imputar la respuesta

invalid = pd.DataFrame({
    'temp_order': df['MinTemp'] > df['MaxTemp'],
    'negative_rain': df['Rainfall'] < 0,
    'humidity_9': ~df['Humidity9am'].between(0, 100) & df['Humidity9am'].notna(),
    'humidity_3': ~df['Humidity3pm'].between(0, 100) & df['Humidity3pm'].notna()
})
print(invalid.sum())
# Política explícita: convertir mediciones físicamente inconsistentes a faltantes.
# Investigar primero y conservar una bitácora de las filas afectadas.
df.loc[invalid['temp_order'], ['MinTemp', 'MaxTemp']] = np.nan
df.loc[invalid['negative_rain'], 'Rainfall'] = np.nan
df.loc[invalid['humidity_9'], 'Humidity9am'] = np.nan
df.loc[invalid['humidity_3'], 'Humidity3pm'] = np.nan
invalid.sum().to_csv(TABLES / 'quality_flags.csv')
df = df.sort_values(['Date', 'Location']).reset_index(drop=True)
df['Month'] = df['Date'].dt.month.astype(str)
train, val, test = temporal_split(df, horizon=1)
print([(len(p), p.Date.min(), p.Date.max()) for p in (train, val, test)])
```

La auditoría estructural puede cubrir todo el archivo; no usar distribuciones del test para elegir variables, reglas estadísticas, imputaciones ni modelos. No tratar la ausencia de lluvia como dato faltante, ni viceversa. Las etiquetas de lluvia se utilizan tal como se publicaron; no reconstruirlas a partir de días futuros.

## 5. Análisis exploratorio (solo entrenamiento)

```python
missing = train.isna().mean().mul(100).sort_values(ascending=False)
missing.to_csv(TABLES / 'missing_train.csv')
train.describe().T.to_csv(TABLES / 'descriptive_train.csv')
fig, ax = plt.subplots(figsize=(9, 7))
missing.plot.barh(ax=ax)
ax.set_xlabel('Datos faltantes (%)')
fig.tight_layout()
fig.savefig(FIGURES / 'missing_train.png', dpi=180)
plt.show()

fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(data=train, x='MaxTemp', bins='fd', ax=ax)
ax.set_xlabel('Temperatura máxima (°C)')
fig.tight_layout()
fig.savefig(FIGURES / 'temperature_hist.png', dpi=180)
plt.show()

station = train.groupby('Location')['MaxTemp'].agg(['count','mean','median','std'])
station.to_csv(TABLES / 'station_summary.csv')
print(station)
print(train.groupby('Location')['Sunshine'].apply(lambda s: s.isna().mean()))
```

Interpretar la asimetría, dispersión y diferencias entre localidades. Una distribución agregada puede mezclar climas y estaciones del año. Calcular IQR y MAD para precipitación positiva y temperatura; no usar CV para °C por carecer de cero absoluto.

## 6. Probabilidad y distribuciones

```python
paired = train.dropna(subset=['RainToday', 'RainTomorrow'])
conditional = pd.crosstab(paired.RainToday, paired.RainTomorrow, normalize='index')
print(conditional)
conditional.to_csv(TABLES / 'conditional_rain.csv')
rain = train.Rainfall.dropna()
positive = rain[rain > 0]
p0 = rain.eq(0).mean()
a, _, scale = stats.gamma.fit(positive, floc=0)
print({'p_zero': p0, 'shape': a, 'scale': scale})
```

Modelo mixto: $P(R=0)=p_0$ y, para $r>0$, $F(r)=p_0+(1-p_0)F_{Gamma}(r)$. La probabilidad de superar 20 mm es $(1-p_0)S_{Gamma}(20)$. Comparar con la frecuencia empírica en validación, sin asumir que el modelo sea verdadero:

```python
print((1-p0)*stats.gamma.sf(20, a, scale=scale))
print(val.Rainfall.dropna().gt(20).mean())
```

## 7. Muestreo y datos sintéticos

```python
rng = np.random.default_rng(SEED)
simple = train.sample(n=min(1000,len(train)), random_state=SEED)
stratified = train.groupby('Location', group_keys=False).sample(frac=.1, random_state=SEED)
print(pd.concat([train.Location.value_counts(normalize=True),
                 simple.Location.value_counts(normalize=True),
                 stratified.Location.value_counts(normalize=True)], axis=1))
synthetic_rain = np.where(rng.random(10000) < p0, 0, rng.gamma(a, scale, 10000))
print(stats.wasserstein_distance(rain, synthetic_rain))
```

El muestreo estratificado mostrado es aproximadamente proporcional; por redondeo puede excluir grupos pequeños. Los datos sintéticos no son nuevos registros reales. El generador marginal no conserva relaciones entre estaciones ni dependencia temporal. Extenderlo con el generador del módulo 7 y verificar restricciones físicas antes de cualquier uso.

## 8. Inferencia y pruebas de hipótesis

Para Sydney, evaluar si la humedad promedio de la tarde se asocia con lluvia mañana, ajustando estacionalidad mediante seno y coseno anual. Usaremos una regresión lineal descriptiva con errores HAC sobre un tramo consecutivo de días completos; no concatenar fechas separadas por faltantes.

```python
s = train.loc[train.Location.eq('Sydney'), ['Date','Humidity3pm','RainTomorrow']].copy()
s = s.dropna().sort_values('Date')
s['segment'] = s.Date.diff().ne(pd.Timedelta(days=1)).cumsum()
longest = s.groupby('segment').size().idxmax()
s = s[s.segment.eq(longest)].copy()
if len(s) < 30 or s.RainTomorrow.nunique() != 2:
    raise ValueError('Tramo insuficiente: revisar protocolo inferencial')
s['rain'] = binary_target(s.RainTomorrow).astype(float)
angle = 2*np.pi*s.Date.dt.dayofyear/365.25
s['sin_year'], s['cos_year'] = np.sin(angle), np.cos(angle)
A = sm.add_constant(s[['rain','sin_year','cos_year']])
fit = sm.OLS(s.Humidity3pm, A).fit(cov_type='HAC', cov_kwds={'maxlags':7})
print(fit.summary())
print(fit.conf_int().loc['rain'])
print('Efecto ajustado en puntos de humedad:', fit.params['rain'])
```

$H_0:\beta_{rain}=0$ frente a $H_1:\beta_{rain}\ne0$. Reportar diferencia ajustada, IC, valor p, fechas, n y sensibilidad a rezagos 3, 7 y 14. HAC es una aproximación asintótica, no corrige selección del tramo ni todos los sesgos; el resultado se limita al tramo seleccionado. No afirmar causalidad. Para comparaciones exploratorias adicionales, definir familia de hipótesis y aplicar Holm o FDR según objetivo. El contraste anterior es bilateral, aunque la expectativa científica sea positiva.

## 9. Correlación, VIF y PCA

```python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from statsmodels.stats.outliers_influence import variance_inflation_factor
cols = ['MinTemp','MaxTemp','Temp9am','Temp3pm','Humidity9am','Humidity3pm','Pressure9am','Pressure3pm']
X = train[cols].dropna()
corr = X.corr(method='spearman')
fig, ax = plt.subplots(figsize=(9,7))
sns.heatmap(corr, vmin=-1, vmax=1, center=0, annot=True, ax=ax)
fig.tight_layout()
fig.savefig(FIGURES / 'correlation.png', dpi=180)
plt.show()
Z = StandardScaler().fit_transform(X)
A = sm.add_constant(Z)
vif = pd.Series([variance_inflation_factor(A,i+1) for i in range(len(cols))],index=cols)
print(vif)
pca = PCA().fit(Z)
print(pca.explained_variance_ratio_.cumsum())
```

Usar casos completos hace comparables las correlaciones, pero puede introducir sesgo de selección. PCA aquí es exploratorio: si se usa para predicción, ajustar dentro del pipeline de entrenamiento. No eliminar variables mecánicamente por VIF. Un componente de gran varianza no necesariamente predice la respuesta.

## 10. Predicción de lluvia: baseline y pipelines

Para evitar fuga de información, usar una lista explícita de variables conocidas al finalizar el día. No usar RainTomorrow, RainTomorrow_binary ni variables derivadas del futuro como predictores. Ajustar imputación, escalado y codificación únicamente en entrenamiento.

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (brier_score_loss, log_loss, roc_auc_score,
    average_precision_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, r2_score, precision_score, recall_score)

num = ['MinTemp','MaxTemp','Rainfall','Humidity9am','Humidity3pm',
       'Pressure9am','Pressure3pm','WindGustSpeed','Temp9am','Temp3pm']
cat = ['Location','Month','WindGustDir','RainToday']
features = num + cat

def prep(numeric, categorical):
    return ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median')),
                          ('scale', StandardScaler())]), numeric),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                          ('encode', OneHotEncoder(handle_unknown='ignore'))]), categorical)
    ])

def classification_data(part):
    q = part.dropna(subset=['RainTomorrow']).copy()
    return q[features], binary_target(q.RainTomorrow).astype(int), q.Date

Xtr, ytr, dates_tr = classification_data(train)
Xv, yv, dates_v = classification_data(val)
Xt, yt, dates_t = classification_data(test)
models = {'baseline': DummyClassifier(strategy='prior')}
for c in [.01,.1,1,10]:
    models[f'logistic_C={c}'] = Pipeline([
        ('prep', prep(num, cat)),
        ('model', LogisticRegression(C=c, max_iter=2000))])
rows = []
for name, model in models.items():
    model.fit(Xtr,ytr)
    p = model.predict_proba(Xv)[:,1]
    rows.append({'model':name,'brier':brier_score_loss(yv,p),
                 'log_loss':log_loss(yv,p,labels=[0,1]),
                 'average_precision':average_precision_score(yv,p)})
validation = pd.DataFrame(rows).sort_values('brier')
validation.to_csv(TABLES / 'validation_models.csv',index=False)
print(validation)
selected = validation.iloc[0]['model']
model = models[selected]
pv = model.predict_proba(Xv)[:,1]
threshold = choose_threshold(yv,pv,cost_fp=1,cost_fn=3)
print(selected, threshold)
```

Los costos 1 y 3 son hipotéticos, no costos económicos reales. Con probabilidades perfectamente calibradas, el umbral óptimo teórico sería $c_{FP}/(c_{FP}+c_{FN})=0.25$. Aquí se selecciona empíricamente por validación. Conservamos el modelo entrenado solo en train para que el umbral elegido corresponda al mismo ajuste. No reajustar sobre validación sin un protocolo adicional de calibración.

## 11. Validación cruzada temporal opcional

La validación única anterior es suficiente para el ejercicio básico. Para una extensión, construir folds sobre fechas únicas de entrenamiento y aplicar embargo por horizonte; nunca dividir por filas cuando varias estaciones comparten fecha. Sustituir el protocolo anterior por este antes de mirar test si se desea usarlo para selección.

```python
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
unique_dates = pd.DatetimeIndex(dates_tr.unique()).sort_values()
folds = []
for a_idx,b_idx in TimeSeriesSplit(n_splits=4).split(unique_dates):
    cutoff = unique_dates[b_idx[0]]
    a = np.flatnonzero(dates_tr.isin(unique_dates[a_idx]) & (dates_tr + pd.Timedelta(days=1) < cutoff))
    b = np.flatnonzero(dates_tr.isin(unique_dates[b_idx]))
    folds.append((a,b))
search = GridSearchCV(Pipeline([('prep',prep(num,cat)),
    ('model',LogisticRegression(max_iter=2000))]),
    {'model__C':[.01,.1,1,10]},cv=folds,scoring='neg_brier_score',n_jobs=2)
search.fit(Xtr,ytr)
print(search.best_params_)
```

## 12. Evaluación final de clasificación

Ejecutar una vez con el modelo y umbral congelados. El test no debe convertirse en una nueva validación.

```python
from sklearn.calibration import calibration_curve
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
pt = model.predict_proba(Xt)[:,1]
pred = (pt >= threshold).astype(int)
pbase = models['baseline'].predict_proba(Xt)[:,1]
metrics = {'model': selected, 'threshold': threshold,
           'brier': brier_score_loss(yt,pt), 'baseline_brier': brier_score_loss(yt,pbase),
           'log_loss': log_loss(yt,pt,labels=[0,1]),
           'roc_auc': roc_auc_score(yt,pt), 'average_precision': average_precision_score(yt,pt),
           'f1': f1_score(yt,pred,zero_division=0),
           'precision': precision_score(yt,pred,zero_division=0),
           'recall': recall_score(yt,pred,zero_division=0)}
print(metrics)
print(confusion_matrix(yt,pred,labels=[0,1]))
(TABLES/'classification_metrics.json').write_text(json.dumps(metrics,indent=2))
fig, axes = plt.subplots(1,3,figsize=(15,4))
RocCurveDisplay.from_predictions(yt,pt,ax=axes[0])
PrecisionRecallDisplay.from_predictions(yt,pt,ax=axes[1])
obs, est = calibration_curve(yt,pt,n_bins=10,strategy='quantile')
axes[2].plot(est,obs,'o-'); axes[2].plot([0,1],[0,1],'--')
axes[2].set(xlabel='Probabilidad predicha',ylabel='Frecuencia observada',title='Calibración')
fig.tight_layout(); fig.savefig(FIGURES/'classification.png',dpi=180); plt.show()
```

Si test no contiene las dos clases, ROC-AUC no está definido: reportar esa limitación. Brier mide error cuadrático de probabilidades, no únicamente calibración. Comparar average precision con prevalencia de positivos. Reportar además resultados por localidad y mes, con tamaños muestrales; no seleccionar nuevos modelos usando estos resultados.

## 13. Regresión de temperatura máxima

Momento de predicción: 9 h. Excluir MaxTemp, Temp3pm, Humidity3pm, ráfagas máximas diarias y cualquier variable que no esté confirmada como disponible a esa hora.

```python
rnum = ['Temp9am','Humidity9am','Pressure9am','WindSpeed9am']
rcat = ['Location','Month','WindDir9am']
def reg_data(part):
    q = part.dropna(subset=['MaxTemp'])
    return q[rnum+rcat], q.MaxTemp
Ar,br = reg_data(train)
Av,bv = reg_data(val)
At,bt = reg_data(test)
rmodels = {'baseline':DummyRegressor(strategy='median'),
           'ols':Pipeline([('prep',prep(rnum,rcat)),('model',LinearRegression())]),
           'ridge':Pipeline([('prep',prep(rnum,rcat)),('model',Ridge(alpha=10))])}
for m in rmodels.values():
    m.fit(Ar,br)
chosen = min(rmodels,key=lambda name:mean_absolute_error(bv,rmodels[name].predict(Av)))
rpred = rmodels[chosen].predict(At)
report = {'model':chosen,'mae':mean_absolute_error(bt,rpred),
          'rmse':np.sqrt(mean_squared_error(bt,rpred)), 'r2':r2_score(bt,rpred),
          'baseline_mae':mean_absolute_error(bt,rmodels['baseline'].predict(At))}
print(report)
(TABLES/'regression_metrics.json').write_text(json.dumps(report,indent=2))
fig,ax = plt.subplots(); ax.scatter(rpred,bt-rpred,alpha=.15,s=5); ax.axhline(0)
ax.set(xlabel='Predicción (°C)',ylabel='Residuo (°C)')
fig.tight_layout(); fig.savefig(FIGURES/'residuals.png',dpi=180); plt.show()
```

Un patrón de abanico puede indicar heterocedasticidad; una curva, falta de linealidad. La predicción fuera de muestra no garantiza validez de los coeficientes inferenciales. El intercepto y coeficientes de variables escaladas no están directamente en unidades originales.

## 14. Bootstrap por bloques y comparación de modelos

Se estima la diferencia de Brier entre el modelo seleccionado y baseline, manteniendo las predicciones fijas. Un valor negativo favorece al modelo. Agrupar todas las estaciones por fecha mantiene su dependencia contemporánea en el remuestreo; no captura todas las formas de dependencia espacial ni la incertidumbre del entrenamiento.

```python
loss_diff = (pt-yt.to_numpy())**2 - (pbase-yt.to_numpy())**2
daily = pd.DataFrame({'Date':dates_t.to_numpy(),'loss':loss_diff}).groupby('Date').loss.agg(sum_loss='sum',n='size')
daily = daily.reindex(pd.date_range(daily.index.min(),daily.index.max(),freq='D'),fill_value=0)
for block in [7,14,30]:
    if block <= len(daily):
        estimate, ci = daily_block_ci(daily,block=block,B=2000,seed=SEED)
        print(block,estimate,ci)
```

El intervalo percentil depende de la elección de bloques, estacionariedad aproximada y número suficiente de bloques efectivos. Los días sin observaciones se conservan como denominador cero, no como días sin lluvia. Si la estacionalidad es fuerte, evaluar remuestreo por temporadas o años completos si hay suficientes años. No presentar este intervalo como incertidumbre de un modelo reentrenado ni cobertura garantizada.

## 15. Sensibilidad local y global

Realizar análisis exploratorio de sensibilidad sobre validación (no ajustar el modelo con sus resultados una vez cerrado el protocolo). El escenario aumenta la humedad en 5 puntos porcentuales solo donde el valor observado permite hacerlo físicamente. No modificar otras variables.

```python
from sklearn.inspection import permutation_importance
mask = Xv.Humidity3pm.notna() & Xv.Humidity3pm.le(95)
scenario = Xv.loc[mask].copy()
if not scenario.empty:
    base = model.predict_proba(scenario)[:,1]
    scenario['Humidity3pm'] += 5
    changed = model.predict_proba(scenario)[:,1]
    print('Cambio medio de probabilidad (pp):',100*np.mean(changed-base))
importance = permutation_importance(model,Xv,yv,scoring='neg_brier_score',n_repeats=5,random_state=SEED,n_jobs=2)
importance_table = pd.DataFrame({'variable':features,'mean':importance.importances_mean,'sd':importance.importances_std}).sort_values('mean',ascending=False)
importance_table.to_csv(TABLES/'permutation_importance.csv',index=False)
```

La permutación rompe relaciones entre predictores y puede producir combinaciones meteorológicas poco realistas. El escenario no es intervención causal. La desviación de la importancia entre permutaciones no es un IC poblacional. Sobol convencional supone entradas independientes: no aplicarlo sin justificar esa condición. Como extensión, comparar sensibilidad por estación, o perturbar grupos de predictores correlacionados.

## 16. Monte Carlo: incertidumbre en mediciones

Ejemplo de propagación de incertidumbre hipotética en humedad y presión. No representa precisión instrumental documentada. Se perturba una observación válida, no se generan nuevos datos reales.

```python
valid = Xv.dropna(subset=['Humidity3pm','Pressure3pm'])
if not valid.empty:
    row = valid.iloc[[0]]
    scenario = pd.concat([row]*2000,ignore_index=True)
    rng = np.random.default_rng(SEED)
    scenario['Humidity3pm'] = np.clip(scenario.Humidity3pm+rng.normal(0,2,len(scenario)),0,100)
    scenario['Pressure3pm'] += rng.normal(0,1,len(scenario))
    simulated_p = model.predict_proba(scenario)[:,1]
    print(np.quantile(simulated_p,[.025,.5,.975]))
```

Los cuantiles describen sensibilidad a un modelo de error supuesto, no un intervalo de confianza de la probabilidad verdadera. La independencia de las perturbaciones es una simplificación explícita.

## 17. Pruebas unitarias: `tests/test_project.py`

```python
import numpy as np
import pandas as pd
import pytest
from src.project import temporal_split, binary_target, choose_threshold, daily_block_ci, sha256_file


def fixture():
    return pd.DataFrame({'Date':np.repeat(pd.date_range('2020-01-01',periods=30),2),
                         'Location':['A','B']*30})


def test_split_order():
    a,b,c = temporal_split(fixture())
    assert a.Date.max()+pd.Timedelta(days=1) < b.Date.min()
    assert b.Date.max()+pd.Timedelta(days=1) < c.Date.min()


def test_split_dates():
    a,b,c = temporal_split(fixture())
    assert all((q.groupby('Date').size()==2).all() for q in (a,b,c))


def test_invalid_split():
    with pytest.raises(ValueError): temporal_split(fixture(),train_fraction=.9,val_fraction=.2)


def test_target():
    y = binary_target(pd.Series(['Yes','No',None]))
    assert list(y.iloc[:2]) == [1,0] and pd.isna(y.iloc[2])


def test_invalid_target():
    with pytest.raises(ValueError): binary_target(pd.Series(['Maybe']))


def test_threshold():
    t = choose_threshold([0,1],[.1,.9])
    assert .1 < t <= .9


def test_invalid_probability():
    with pytest.raises(ValueError): choose_threshold([0,1],[.1,1.2])


def test_block_constant():
    d = pd.DataFrame({'sum_loss':[2.]*20,'n':[4]*20},index=pd.date_range('2020-01-01',periods=20))
    estimate,ci = daily_block_ci(d,block=4,B=100)
    assert estimate == .5 and np.allclose(ci,.5)


def test_block_seed():
    d = pd.DataFrame({'sum_loss':np.arange(20),'n':1},index=pd.date_range('2020-01-01',periods=20))
    assert np.allclose(daily_block_ci(d,4,100)[1],daily_block_ci(d,4,100)[1])


def test_block_gap():
    d = pd.DataFrame({'sum_loss':[1,2],'n':[1,1]},index=pd.to_datetime(['2020-01-01','2020-01-03']))
    with pytest.raises(ValueError): daily_block_ci(d,1,100)


def test_hash(tmp_path):
    p = tmp_path/'x.txt'; p.write_bytes(b'abc')
    assert sha256_file(p)=='ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
```

Desde la raíz, ejecutar `python -m pytest tests/test_project.py -q`. Las pruebas verifican propiedades del código, no la validez científica de los resultados.

## 18. Informe científico y portafolio

Crear `results/report.md` con esta estructura:

1. Resumen: objetivo, método, principales resultados y limitación clave (150–250 palabras).
2. Introducción: contexto, pregunta, hipótesis y trabajos relacionados.
3. Materiales y métodos: procedencia, fechas, unidades, limpieza, estimandos, diseño temporal, modelos, métricas, semillas y supuestos.
4. Resultados: tabla de calidad; distribución y correlaciones; efecto ajustado con IC; comparación de modelos y baseline; calibración; incertidumbre y sensibilidad.
5. Discusión: interpretar magnitudes, no solamente valores p. Contrastar con conocimiento meteorológico y discutir sesgo, estacionalidad, representatividad y generalización a estaciones nuevas.
6. Conclusiones: responder la pregunta sin extrapolar más allá de la evidencia.
7. Disponibilidad: enlace al dataset, commit, entorno y comandos de reproducción.

Plantilla de tabla de resultados (completar tras ejecutar):

| Resultado | Estimación | Incertidumbre / referencia |
|---|---|---|
| Proporción de lluvia mañana en train | pendiente | n válido |
| Diferencia ajustada de humedad | pendiente | IC HAC, p y tramo |
| Brier en test | pendiente | baseline |
| Diferencia Brier | pendiente | IC por bloques |
| MAE temperatura | pendiente | baseline |
| Cambio medio de probabilidad con +5 pp de humedad | pendiente | n elegible y escenario |

No inventar resultados ni describir como significativas diferencias aún no calculadas.

### README sugerido

```markdown
# Predicción de lluvia en Australia
Proyecto de Estadística Computacional. Objetivo: estimar lluvia al día siguiente
con validación temporal y cuantificar incertidumbre.

## Reproducir
1. Usar Python 3.11 o superior y crear el entorno virtual.
2. Instalar `pip install -r requirements.txt`.
3. Descargar weatherAUS.csv desde Kaggle a data/raw/.
4. Ejecutar `python -m pytest tests/test_project.py -q`.
5. Abrir notebooks/13_proyecto_integrador.ipynb y ejecutar todas las celdas.
6. Consultar results/ y docs/13_proyecto_integrador_reproducible.md.

## Limitaciones
Dependencia temporal y espacial, faltantes y generalización limitada.
```

```bash
git status
git add docs/13_proyecto_integrador_reproducible.md src/project.py tests/test_project.py README.md requirements.txt .gitignore notebooks/13_proyecto_integrador.ipynb
git diff --cached
git commit -m "Add reproducible weather analysis capstone"
```

Antes de publicar comprobar licencia del dataset y ausencia de secretos. No subir `.env` ni credenciales. Reiniciar el kernel y ejecutar todo desde cero; verificar que el notebook no dependa de variables creadas en otro orden.

## 19. Actividades y soluciones orientativas

| Nº | Actividad | Solución o criterio de verificación |
|---|---|---|
| 1 | Definir unidad y población | Localidad-fecha; estaciones y período observados, no toda Australia |
| 2 | Verificar separación temporal | `train.Date.max()+pd.Timedelta(days=1) < val.Date.min()` y equivalente para test |
| 3 | Comparar faltantes por localidad | `train.groupby('Location').Rainfall.apply(lambda x:x.isna().mean())` |
| 4 | Calcular probabilidad condicional | `pd.crosstab(paired.RainToday,paired.RainTomorrow,normalize='index')` |
| 5 | Comparar media y mediana de lluvia | Calcular sobre valores válidos y luego positivos; explicar ceros y asimetría |
| 6 | Estimar asociación ajustada | Reportar `fit.params['rain']`, IC y sensibilidad HAC |
| 7 | Investigar multicolinealidad | Agregar amplitud térmica a MinTemp y MaxTemp: dependencia exacta |
| 8 | Evaluar baseline | Comparar Brier y MAE con referencias de entrenamiento |
| 9 | Cambiar costos FN/FP | Repetir selección de umbral solo en validación, antes de abrir test |
| 10 | Estudiar bloques | Comparar IC con 7, 14 y 30 días; justificar longitud |
| 11 | Evaluar escenarios | Comparar +2 y +5 pp de humedad dentro de soporte físico; no inferir causalidad |
| 12 | Reproducibilidad | Ejecutar desde kernel limpio, verificar hash, pruebas y versiones |

## 20. Rúbrica de autoevaluación (100 puntos)

| Dimensión | Puntos | Evidencia |
|---|---:|---|
| Pregunta, hipótesis y estimandos | 10 | Protocolo explícito |
| Calidad de datos y trazabilidad | 15 | Auditoría, hash, bitácora |
| EDA y fundamentos estadísticos | 15 | Tablas, figuras e interpretación |
| Inferencia y supuestos | 15 | Efecto, IC y dependencia |
| Modelamiento y validación | 20 | Baseline, particiones, métricas sin fuga |
| Incertidumbre y sensibilidad | 15 | Bootstrap, escenarios y limitaciones |
| Reproducibilidad y comunicación | 10 | Código modular, tests, README e informe |

## 21. Bibliografía y documentación

- [Dataset Weather in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package).
- [An Introduction to Statistical Learning](https://www.statlearning.com/).
- [OpenIntro Statistics](https://www.openintro.org/book/os/).
- [Python for Data Analysis](https://wesmckinney.com/book/).
- [Pandas](https://pandas.pydata.org/docs/), [SciPy](https://docs.scipy.org/doc/scipy/), [Statsmodels](https://www.statsmodels.org/), [Scikit-learn](https://scikit-learn.org/stable/).
- Efron, B. y Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*.
- Lahiri, S. N. (2003). *Resampling Methods for Dependent Data*.

**Limitaciones de esta guía:** no se dispone del CSV original en la conversación; no se reportan métricas reales. El código usa Python 3.11+ y el esquema esperado del dataset. Las decisiones de partición 60/20/20 por fechas, estación Sydney, costos hipotéticos y longitudes de bloque son propuestas pedagógicas, no resultados de optimización científica. Revisarlas antes de aplicar a una investigación definitiva.
