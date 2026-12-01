# Estadística computacional para ciencia de datos

## Módulo 5 — Fundamentos de probabilidad

**Nivel:** universitario / magíster  
**Dataset:** [Rain in Australia — Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), `weatherAUS.csv`  
**Requisitos:** módulos 1–4, Python, Pandas, NumPy, Matplotlib y nociones de álgebra.

> Objetivo: construir el lenguaje matemático de la incertidumbre, calcular probabilidades mediante razonamiento y datos, implementar simulaciones reproducibles y comprender el teorema de Bayes antes de estudiar distribuciones e inferencia.

## 1. De la estadística descriptiva a la probabilidad

La estadística descriptiva resume observaciones disponibles. La probabilidad parte de un modelo de incertidumbre y estudia qué resultados podrían ocurrir. La inferencia estadística, que estudiaremos posteriormente, utiliza observaciones para aprender sobre un fenómeno o modelo desconocido.

| Disciplina | Pregunta meteorológica |
|---|---|
| Descriptiva | ¿Qué proporción de registros históricos presenta lluvia? |
| Probabilidad | Según un modelo, ¿qué posibilidad existe de lluvia mañana? |
| Inferencia | ¿Con qué incertidumbre estimamos esa posibilidad? |

Una frecuencia histórica no es automáticamente una probabilidad de pronóstico: depende de la población de referencia, las condiciones actuales y la estabilidad del fenómeno.

## 2. Experimentos aleatorios y espacios muestrales

Un experimento aleatorio es un procedimiento cuyo resultado no se conoce de antemano bajo el modelo considerado. Un resultado elemental se denota por $\omega$; el conjunto de resultados posibles es el espacio muestral $\Omega$. Un evento es un subconjunto de ese espacio (formalmente, un conjunto medible).

Ejemplo: registrar si llueve durante dos días consecutivos. Usaremos S para sí y N para no.

$$\Omega=\{SS,SN,NS,NN\}$$

- $A=\{SS,SN\}$: llueve el primer día.
- $B=\{SS,NS\}$: llueve el segundo día.
- $A\cap B=\{SS\}$: llueve ambos días.
- $A\cup B=\{SS,SN,NS\}$: llueve al menos un día.
- $A^c=\{NS,NN\}$: no llueve el primer día.

Estos cuatro resultados no tienen por qué ser equiprobables. En meteorología, además, los días pueden presentar dependencia temporal.

### 2.1. Operaciones entre eventos

| Operación | Notación | Interpretación |
|---|---|---|
| Unión | $A\cup B$ | Ocurre A o B, o ambos |
| Intersección | $A\cap B$ | Ocurren ambos |
| Complemento | $A^c$ | No ocurre A |
| Diferencia | $A\setminus B$ | Ocurre A pero no B |
| Disjuntos | $A\cap B=\varnothing$ | No pueden ocurrir juntos |

Las leyes de De Morgan establecen:

$$ (A\cup B)^c=A^c\cap B^c,\qquad (A\cap B)^c=A^c\cup B^c. $$

En Python, los conjuntos permiten representar espacios finitos.

```python
omega = {"SS", "SN", "NS", "NN"}
A = {"SS", "SN"}
B = {"SS", "NS"}
print(A | B)      # unión
print(A & B)      # intersección
print(omega - A)  # complemento
assert omega - (A | B) == (omega - A) & (omega - B)
```

## 3. Interpretaciones y axiomas de probabilidad

La interpretación clásica utiliza casos equiprobables; la frecuentista relaciona la probabilidad con frecuencias relativas en repeticiones; la bayesiana expresa incertidumbre mediante probabilidades coherentes, actualizadas con evidencia. Todas emplean las reglas matemáticas de probabilidad.

Formalmente, un espacio de probabilidad es $(\Omega,\mathcal F,P)$, donde $\mathcal F$ contiene los eventos admisibles y es cerrado bajo complementos y uniones numerables. Los axiomas de Kolmogórov son:

1. No negatividad: $P(A)\geq0$.
2. Normalización: $P(\Omega)=1$.
3. Aditividad numerable: para eventos mutuamente disjuntos $A_i$, $P(\bigcup_i A_i)=\sum_i P(A_i)$.

### 3.1. Consecuencias y demostraciones

Como $A\cup A^c=\Omega$ y son disjuntos:

$$1=P(A)+P(A^c)\Rightarrow P(A^c)=1-P(A).$$

Por tanto $P(\varnothing)=0$ y $0\leq P(A)\leq1$.

Descomponiendo $A\cup B$ en $A$ y $B\setminus A$ (disjuntos):

$$P(A\cup B)=P(A)+P(B)-P(A\cap B).$$

Si $A\subseteq B$, entonces $P(B)=P(A)+P(B\setminus A)\geq P(A)$.

La cota de unión $P(A\cup B)\leq P(A)+P(B)$ se deduce de la no negatividad de la intersección.

### 3.2. Ejemplo manual

Supongamos $P(A)=0.30$, $P(B)=0.40$ y $P(A\cap B)=0.18$.

- Solo A: $0.30-0.18=0.12$.
- Solo B: $0.40-0.18=0.22$.
- Al menos uno: $0.30+0.40-0.18=0.52$.
- Ninguno: $1-0.52=0.48$.

Las cuatro regiones disjuntas suman $0.12+0.18+0.22+0.48=1$.

## 4. Conteo y combinatoria

Cuando los resultados son equiprobables, $P(A)=|A|/|\Omega|$. Primero debemos contar correctamente los resultados.

| Situación | Fórmula |
|---|---|
| Ordenar n elementos distintos | $n!$ |
| Elegir k de n, con orden, sin reemplazo | $n!/(n-k)!$ |
| Elegir k de n, sin orden, sin reemplazo | $\binom nk=n!/[k!(n-k)!]$ |
| k elecciones ordenadas con n opciones por elección | $n^k$ |

Ejemplo: elegir dos de cinco estaciones sin distinguir el orden produce $\binom52=10$ pares. Si dos estaciones son costeras, la probabilidad de elegir ambas bajo muestreo uniforme sin reemplazo es $1/10$.

```python
from math import factorial, comb, perm
from itertools import combinations

print(factorial(5))  # 120
print(perm(5, 2))   # 20
print(comb(5, 2))   # 10
print(list(combinations(range(5), 2)))
```

Si la selección no es uniforme, la regla clásica no puede aplicarse sin conocer los pesos de selección.

## 5. Probabilidad conjunta, marginal y condicional

Trabajaremos con una tabla **simulada** de 1000 observaciones completas. A significa lluvia hoy; B, lluvia mañana.

| Hoy / mañana | B: Sí | B complementario: No | Total |
|---|---:|---:|---:|
| A: Sí | 120 | 80 | 200 |
| A complementario: No | 80 | 720 | 800 |
| Total | 200 | 800 | 1000 |

### 5.1. Conjunta y marginal

$P(A\cap B)=120/1000=0.12$ utiliza la celda de intersección. $P(A)=200/1000=0.20$ utiliza el total de fila. $P(B)=200/1000=0.20$ utiliza el total de columna. Las marginales se obtienen sumando probabilidades conjuntas sobre las categorías restantes.

### 5.2. Condicional

Si $P(B)>0$:

$$P(A\mid B)=\frac{P(A\cap B)}{P(B)}.$$

El símbolo vertical se lee «dado que». Restringimos nuestro universo a los casos que cumplen B. Para la pregunta ¿lloverá mañana dado que llueve hoy?, el evento condicionado es A:

$$P(B\mid A)=\frac{120}{200}=0.60.$$

En cambio:

$$P(B\mid A^c)=\frac{80}{800}=0.10.$$

La probabilidad condicional no equivale a la conjunta: 60% frente a 12%. Tampoco se puede intercambiar en general $P(A\mid B)$ por $P(B\mid A)$.

### 5.3. Regla del producto y cadena

Despejando la definición:

$$P(A\cap B)=P(B\mid A)P(A).$$

Para tres eventos (cuando los denominadores son positivos):

$$P(A\cap B\cap C)=P(A)P(B\mid A)P(C\mid A\cap B).$$

Esto permite construir árboles de probabilidad. En el ejemplo:

```text
Hoy
├── Sí (0.20)
│   ├── Mañana sí (0.60) → 0.12
│   └── Mañana no (0.40) → 0.08
└── No (0.80)
    ├── Mañana sí (0.10) → 0.08
    └── Mañana no (0.90) → 0.72
```

Las probabilidades de cada rama completa se multiplican; las ramas disjuntas se suman.

## 6. Independencia y dependencia

Dos eventos son independientes si:

$$P(A\cap B)=P(A)P(B).$$

Si $P(A)>0$, esto equivale a $P(B\mid A)=P(B)$. En el ejemplo anterior, $0.12\neq0.20\times0.20=0.04$; existe dependencia en la tabla simulada.

Independencia no significa que dos eventos sean disjuntos. Si A y B son disjuntos y ambos tienen probabilidad positiva, necesariamente son dependientes: conocer A descarta B.

### 6.1. Independencia mutua

Para tres eventos se requiere independencia por pares y, además, $P(A\cap B\cap C)=P(A)P(B)P(C)$. La independencia por pares no basta. Ejemplo: dos monedas justas independientes; A = primera cara, B = segunda cara, C = ambas iguales. Cada par es independiente, pero la triple intersección vale $1/4$, no $1/8$.

### 6.2. Asociación no implica causalidad

La persistencia de sistemas meteorológicos puede producir dependencia entre días consecutivos. Una asociación observada entre lluvia hoy y mañana no prueba que la primera cause la segunda. Tampoco una tabla empírica con pequeñas diferencias demuestra dependencia poblacional sin considerar incertidumbre y diseño de muestreo.

## 7. Ley de probabilidad total

Si $B_1,\ldots,B_k$ forman una partición del espacio muestral (disjuntos, exhaustivos y con probabilidad positiva), entonces:

$$P(A)=\sum_{j=1}^{k} P(A\mid B_j)P(B_j).$$

Demostración: $A=\bigcup_j(A\cap B_j)$ es una unión disjunta; aplicamos aditividad y luego la regla del producto.

Ejemplo: usando la lluvia de hoy como partición,

$$P(B)=0.60(0.20)+0.10(0.80)=0.20.$$

Es un promedio ponderado, no un promedio simple de 60% y 10%. Las proporciones de cada grupo importan.

```python
import numpy as np
weights = np.array([0.20, 0.80])
conditional = np.array([0.60, 0.10])
print(np.dot(weights, conditional))  # 0.20
```

## 8. Teorema de Bayes

Bayes permite invertir el condicionamiento. Partimos de dos maneras de expresar la misma intersección:

$$P(A\cap B)=P(B\mid A)P(A)=P(A\mid B)P(B).$$

Por tanto, si $P(B)>0$:

$$P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)}.$$

Para una partición de hipótesis $H_j$ y evidencia E:

$$P(H_i\mid E)=\frac{P(E\mid H_i)P(H_i)}{\sum_jP(E\mid H_j)P(H_j)}.$$

| Componente | Significado |
|---|---|
| $P(H)$ | Probabilidad previa (prior) |
| $P(E\mid H)$ | Probabilidad de la evidencia bajo la hipótesis (verosimilitud para H fijo) |
| $P(E)$ | Probabilidad marginal de la evidencia |
| $P(H\mid E)$ | Probabilidad posterior |

### 8.1. Ejemplo meteorológico simulado

H = llueve mañana; E = humedad a las 15 h de al menos 80%. Supongamos $P(H)=0.20$, $P(E\mid H)=0.70$ y $P(E\mid H^c)=0.15$.

$$P(E)=0.70(0.20)+0.15(0.80)=0.26.$$

$$P(H\mid E)=\frac{0.70(0.20)}{0.26}=0.53846.$$

Interpretación: la evidencia aumenta la probabilidad de 20% a aproximadamente 53.85%, bajo los supuestos del ejemplo. No significa que 70% de los días húmedos sean lluviosos: esa cifra corresponde a la condicional inversa.

En 1000 casos hipotéticos: 200 corresponden a lluvia, 140 de ellos tienen humedad alta; de los 800 sin lluvia, 120 tienen humedad alta. Entre los 260 casos húmedos, 140 presentan lluvia posterior.

### 8.2. Odds y razón de verosimilitudes

Para $0<p<1$, las odds son $p/(1-p)$ y su inversa es $p=o/(1+o)$. En el caso binario:

$$\frac{P(H\mid E)}{P(H^c\mid E)}=\frac{P(H)}{P(H^c)}\frac{P(E\mid H)}{P(E\mid H^c)}.$$

Odds previas = 0.25; razón de verosimilitudes = 0.70/0.15; odds posteriores = 1.1667. Convertimos a probabilidad: 1.1667/2.1667 = 0.53846. Esta representación será útil al estudiar regresión logística.

### 8.3. Sensibilidad a la tasa base

```python
import matplotlib.pyplot as plt
prior = np.linspace(0, 1, 201)
posterior = 0.70 * prior / (0.70 * prior + 0.15 * (1-prior))
plt.plot(prior, posterior, label="Posterior")
plt.plot(prior, prior, "--", label="Sin actualización")
plt.xlabel("Probabilidad previa")
plt.ylabel("Probabilidad posterior")
plt.legend()
plt.show()
```

Con una previa del 1%, la posterior sería aproximadamente 4.5%; la misma evidencia no produce la misma conclusión en poblaciones con tasas base diferentes.

## 9. Probabilidad empírica, variables aleatorias y esperanza

Para una muestra de n registros válidos, la probabilidad empírica de un evento A es:

$$\hat p_A=\frac1n\sum_{i=1}^n I(A_i).$$

Una variable aleatoria es una función que asigna un número a cada resultado del espacio muestral. Por ejemplo, $X=I(A)$ vale 1 si llueve y 0 en caso contrario. La esperanza de una variable discreta es $E[X]=\sum_x xP(X=x)$. Para el indicador, $E[X]=p$ y $Var(X)=p(1-p)$, puesto que $X^2=X$.

La media de indicadores estima la probabilidad de ocurrencia. En el próximo módulo formalizaremos la distribución Bernoulli, binomial y otras distribuciones.

### 9.1. Ley de los grandes números (LGN)

Para indicadores independientes e idénticamente distribuidos, con probabilidad p, la media muestral converge en probabilidad a p:

$$P(|\hat p_n-p|\geq\epsilon)\leq\frac{p(1-p)}{n\epsilon^2}\longrightarrow0.$$

Esta desigualdad surge de Chebyshev y de $Var(\hat p_n)=p(1-p)/n$. No afirma que cada paso se acerque más al valor verdadero; la trayectoria puede fluctuar. Tampoco implica que una racha de sequía obligue a que mañana llueva.

## 10. Simulaciones computacionales reproducibles

### 10.1. Frecuencia acumulada

```python
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng(42)
p = 0.20
n = 10000
rain = rng.random(n) < p
running = rain.cumsum() / np.arange(1, n+1)
plt.plot(np.arange(1, n+1), running, label="Frecuencia acumulada")
plt.axhline(p, linestyle="--", label="Probabilidad teórica")
plt.xscale("log")
plt.xlabel("Número de simulaciones")
plt.ylabel("Frecuencia relativa")
plt.legend()
plt.show()
print(running[-1])
```

`rng.random` genera valores uniformes en [0,1). Compararlos con p produce indicadores de eventos con probabilidad p. La semilla permite reproducir el experimento dentro del mismo entorno de software.

### 10.2. Simular Bayes

```python
rng = np.random.default_rng(2026)
n = 100_000
rain_tomorrow = rng.random(n) < 0.20
prob_evidence = np.where(rain_tomorrow, 0.70, 0.15)
high_humidity = rng.random(n) < prob_evidence
posterior_sim = rain_tomorrow[high_humidity].mean()
print("Simulación:", posterior_sim)
print("Teoría:", 0.14 / 0.26)
```

La simulación aproxima la teoría con error Monte Carlo. No es evidencia sobre la meteorología real, porque los parámetros fueron definidos por nosotros.

### 10.3. Simulación de dependencia temporal

```python
rng = np.random.default_rng(42)
x = np.zeros(10000, dtype=int)
x[0] = int(rng.random() < 0.20)
for i in range(1, len(x)):
    p_next = 0.60 if x[i-1] else 0.10
    x[i] = rng.random() < p_next
print("Marginal:", x.mean())
print("Condicional lluvia previa:", x[1:][x[:-1] == 1].mean())
print("Condicional sin lluvia previa:", x[1:][x[:-1] == 0].mean())
```

Este modelo de Markov de primer orden tiene probabilidad estacionaria $\pi$ que satisface $\pi=0.60\pi+0.10(1-\pi)$, de donde $\pi=0.20$. Dos procesos pueden tener la misma tasa marginal y muy distinta dependencia temporal. No podemos aplicar automáticamente las fórmulas de variabilidad para observaciones independientes.

## 11. Laboratorio con weatherAUS.csv

### 11.1. Preparación

Desde la raíz del repositorio, con el entorno virtual activo:

```bash
mkdir -p notebooks src tests results/figures results/tables
pip install numpy pandas matplotlib seaborn pytest jupyterlab
jupyter lab
```

Crea `notebooks/05_fundamentos_probabilidad.ipynb`. Ejecuta las celdas en orden.

```python
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
ROOT = Path.cwd()
if not (ROOT / "data" / "raw").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
df = pd.read_csv(ROOT / "data/raw/weatherAUS.csv", parse_dates=["Date"])
assert {"RainToday", "RainTomorrow", "Humidity3pm", "Location", "Date"} <= set(df.columns)
for col in ["RainToday", "RainTomorrow"]:
    invalid = set(df[col].dropna().unique()) - {"Yes", "No"}
    if invalid:
        raise ValueError(f"Categorías inesperadas en {col}: {invalid}")
print(df.shape)
```

### 11.2. Probabilidad marginal y datos faltantes

```python
valid = df["RainTomorrow"].dropna()
p_rain = valid.eq("Yes").mean()
print("Casos válidos:", len(valid))
print("Casos excluidos:", df["RainTomorrow"].isna().sum())
print("P(lluvia mañana):", p_rain)
```

No use `df['RainTomorrow'].eq('Yes').mean()` sin tratar los ausentes: según el tipo de dato, pueden contarse como falsos. La proporción obtenida corresponde a registros con respuesta observada, no necesariamente a todos los días de Australia.

### 11.3. Tabla conjunta y condicional sobre la misma muestra

```python
pairs = df.dropna(subset=["RainToday", "RainTomorrow"]).copy()
counts = pd.crosstab(pairs["RainToday"], pairs["RainTomorrow"]).reindex(
    index=["No", "Yes"], columns=["No", "Yes"], fill_value=0
)
joint = counts / counts.to_numpy().sum()
conditional = counts.div(counts.sum(axis=1), axis=0)
reverse = counts.div(counts.sum(axis=0), axis=1)
print(counts)
print(joint)
print(conditional)
print(reverse)
```

`conditional.loc['Yes','Yes']` es P(lluvia mañana | lluvia hoy). `reverse.loc['Yes','Yes']` es P(lluvia hoy | lluvia mañana). La matriz conjunta suma uno; cada fila de la condicional y cada columna de la inversa suman uno si poseen observaciones.

```python
p_a = joint.loc["Yes"].sum()
p_b = joint["Yes"].sum()
p_ab = joint.loc["Yes", "Yes"]
print("P(A y B):", p_ab)
print("P(A)P(B):", p_a*p_b)
print("Diferencia:", p_ab-p_a*p_b)
sns.heatmap(conditional, annot=True, fmt=".1%", vmin=0, vmax=1)
plt.title("Probabilidad de lluvia mañana dado el estado de hoy")
plt.show()
```

### 11.4. Verificar probabilidad total

```python
weights = joint.sum(axis=1)
p_total = (weights * conditional["Yes"]).sum()
assert np.isclose(p_total, p_b)
```

Utilizamos la misma muestra de casos completos para todos los términos. Combinar probabilidades calculadas sobre denominadores distintos puede romper la identidad.

### 11.5. Bayes con humedad real

```python
subset = df.dropna(subset=["RainTomorrow", "Humidity3pm"]).copy()
subset = subset[subset["Humidity3pm"].between(0, 100)]
H = subset["RainTomorrow"].eq("Yes")
E = subset["Humidity3pm"].ge(80)
prior = H.mean()
likelihood = E[H].mean()
false_evidence = E[~H].mean()
evidence = E.mean()
posterior_direct = H[E].mean()
posterior_bayes = likelihood * prior / evidence
assert np.isclose(posterior_direct, posterior_bayes)
print({"prior": prior, "P(E|H)": likelihood,
       "P(E|no H)": false_evidence, "P(E)": evidence,
       "posterior": posterior_bayes})
```

Estas cantidades requieren grupos no vacíos; si no existen casos de evidencia o de alguna hipótesis, la condicional correspondiente no puede estimarse. El umbral 80% es didáctico y no un criterio de pronóstico validado.

### 11.6. Evaluar diferentes umbrales

```python
rows = []
for threshold in range(40, 101, 5):
    mask = subset["Humidity3pm"].ge(threshold)
    rows.append({"threshold": threshold, "n": int(mask.sum()),
                 "probability": H[mask].mean()})
thresholds = pd.DataFrame(rows)
print(thresholds)
fig, ax = plt.subplots()
ax.plot(thresholds["threshold"], thresholds["probability"], marker="o")
ax.set(xlabel="Umbral de humedad (%)", ylabel="P(lluvia mañana | humedad >= umbral)", ylim=(0, 1))
plt.show()
```

Interpreta simultáneamente n y probabilidad. Los umbrales extremos pueden dejar muy pocos registros. Elegir el umbral por el mejor resultado histórico y evaluarlo sobre los mismos datos produce optimismo.

### 11.7. Estratificar por localidad y mes

```python
sub = subset.dropna(subset=["Location", "Date"]).copy()
sub["Month"] = sub["Date"].dt.month
sub["rain"] = sub["RainTomorrow"].eq("Yes").astype(int)
sub["high_humidity"] = sub["Humidity3pm"].ge(80)
summary = sub.groupby(["Location", "high_humidity"], observed=True)["rain"].agg(n="size", probability="mean")
print(summary)
monthly = sub.groupby("Month")["rain"].agg(n="size", probability="mean")
monthly["probability"].plot(marker="o", ylim=(0, 1))
plt.ylabel("Frecuencia de lluvia mañana")
plt.show()
```

La tasa base puede cambiar según estación, época del año y cobertura de los registros. Una media global pondera más las localidades con mayor número de filas. Verifica los tamaños de los grupos antes de comparar.

### 11.8. Dependencia temporal sin confundir fechas

```python
station = df.loc[df["Location"].eq("Sydney"), ["Date", "RainToday"]].dropna(subset=["Date"]).sort_values("Date").copy()
if station["Date"].duplicated().any():
    raise ValueError("Revisar fechas duplicadas antes de calcular transiciones")
station["previous"] = station["RainToday"].shift(1)
consecutive = station["Date"].diff().eq(pd.Timedelta(days=1))
transitions = station.loc[consecutive].dropna(subset=["previous", "RainToday"])
print(pd.crosstab(transitions["previous"], transitions["RainToday"], normalize="index"))
```

No se deben tratar filas consecutivas como días consecutivos si hay fechas ausentes; tampoco se debe desplazar una serie a través de diferentes localidades sin agrupar. Este cálculo utiliza RainToday de dos días contiguos y no requiere que RainTomorrow esté disponible.

### 11.9. Exportar resultados

```python
out = ROOT / "results/tables"
out.mkdir(parents=True, exist_ok=True)
counts.to_csv(out / "05_rain_joint_counts.csv")
conditional.to_csv(out / "05_rain_conditional.csv")
thresholds.to_csv(out / "05_humidity_thresholds.csv", index=False)
```

Redacta un informe que incluya la definición de los eventos, filtros, denominadores, estimaciones, gráficos y limitaciones. No uses RainTomorrow como predictor: es la respuesta que se desea anticipar.

## 12. Código reutilizable: src/probability.py

Guarda el siguiente código en `src/probability.py`. Las funciones empíricas requieren indicadores booleanos o 0/1, y excluyen ausentes explícitamente. La función condicional utiliza pares completos.

```python
import math
import numpy as np
import pandas as pd


def _prob(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("La probabilidad debe estar entre 0 y 1")
    return value


def _indicators(values):
    s = pd.Series(values).reset_index(drop=True)
    if not s.dropna().isin([0, 1]).all():
        raise ValueError("Se requieren indicadores booleanos o 0/1")
    return s.astype("Float64")


def empirical_probability(values):
    x = _indicators(values).dropna()
    if x.empty:
        raise ValueError("No existen observaciones válidas")
    return float(x.mean())


def conditional_probability(event, given):
    a, b = _indicators(event), _indicators(given)
    if len(a) != len(b):
        raise ValueError("Los indicadores deben tener la misma longitud")
    pairs = pd.DataFrame({"event": a, "given": b}).dropna()
    selected = pairs.loc[pairs["given"].eq(1), "event"]
    if selected.empty:
        raise ValueError("No existen casos válidos del evento condicionante")
    return float(selected.mean())


def union_probability(p_a, p_b, p_ab):
    a, b, ab = map(_prob, (p_a, p_b, p_ab))
    if ab < max(0, a+b-1)-1e-12 or ab > min(a,b)+1e-12:
        raise ValueError("Intersección incompatible con las marginales")
    return min(1.0, max(0.0, a+b-ab))


def total_probability(weights, conditionals):
    w = np.asarray([_prob(v) for v in weights])
    c = np.asarray([_prob(v) for v in conditionals])
    if not len(w) or w.shape != c.shape or not np.isclose(w.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("Pesos y condicionales compatibles; pesos deben sumar 1")
    return float(np.dot(w, c))


def bayes_binary(prior, likelihood, false_evidence):
    p, l, f = map(_prob, (prior, likelihood, false_evidence))
    marginal = p*l + (1-p)*f
    if marginal == 0:
        raise ValueError("La evidencia tiene probabilidad cero")
    return p*l / marginal


def simulate_bernoulli(p, n, seed=42):
    p = _prob(p)
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n debe ser un entero positivo")
    return np.random.default_rng(seed).random(n) < p
```

Nota: `conditional_probability` empareja por posición, no por índice de Pandas. Ordena y alinea las observaciones antes de llamar a la función. No convierte cadenas Yes/No automáticamente, para evitar interpretaciones silenciosas.

Ejemplo desde el notebook:

```python
from src.probability import bayes_binary, conditional_probability
print(bayes_binary(0.20, 0.70, 0.15))
print(conditional_probability(pairs["RainTomorrow"].eq("Yes"), pairs["RainToday"].eq("Yes")))
```

## 13. Pruebas unitarias: tests/test_probability.py

```python
import numpy as np
import pytest
from src.probability import (
    empirical_probability, conditional_probability, union_probability,
    total_probability, bayes_binary, simulate_bernoulli,
)


def test_empirical():
    assert empirical_probability([1, 0, 1, None]) == pytest.approx(2/3)


def test_conditional():
    assert conditional_probability([1, 0, 1, None], [1, 1, 0, 1]) == 0.5


def test_conditional_empty():
    with pytest.raises(ValueError):
        conditional_probability([1, 0], [0, 0])


def test_invalid_indicators():
    with pytest.raises(ValueError):
        empirical_probability([0, 2])


def test_union():
    assert union_probability(0.3, 0.4, 0.18) == pytest.approx(0.52)


def test_impossible_intersection():
    with pytest.raises(ValueError):
        union_probability(0.1, 0.2, 0.3)


def test_total():
    assert total_probability([0.2, 0.8], [0.6, 0.1]) == pytest.approx(0.2)


def test_total_invalid_weights():
    with pytest.raises(ValueError):
        total_probability([0.2, 0.5], [0.6, 0.1])


def test_bayes():
    assert bayes_binary(0.2, 0.7, 0.15) == pytest.approx(0.14/0.26)


def test_impossible_evidence():
    with pytest.raises(ValueError):
        bayes_binary(0.2, 0, 0)


def test_simulation_reproducible():
    assert np.array_equal(simulate_bernoulli(0.3, 100), simulate_bernoulli(0.3, 100))


def test_simulation_boundaries():
    assert not simulate_bernoulli(0, 100).any()
    assert simulate_bernoulli(1, 100).all()
```

Desde la raíz, ejecuta `python -m pytest tests/test_probability.py -q`. Conserva los tests anteriores.

## 14. Ejercicios prácticos (sin consultar las soluciones)

1. Enumera los resultados de lluvia/no lluvia durante tres días y el evento de exactamente dos días lluviosos. ¿Cuál es su probabilidad si todos son equiprobables?
2. Si P(A)=0.45, P(B)=0.35 y P(A y B)=0.20, calcula la unión, el complemento de la unión y solo A.
3. De ocho estaciones, tres costeras, selecciona dos al azar sin reemplazo. Calcula la probabilidad de que ambas sean costeras.
4. En 500 casos, llueve hoy en 100, mañana en 150 y ambos días en 60. Calcula las dos condicionales e independencia.
5. Si 30% de registros son de una región húmeda con probabilidad de lluvia 0.6, y el resto de una seca con probabilidad 0.1, calcula la marginal.
6. En el ejercicio 5, dado que llueve, ¿qué probabilidad hay de pertenecer a la región húmeda?
7. Con evidencia de sensibilidad 0.8 y tasa de falsa evidencia 0.2, calcula la posterior para previas 0.1 y 0.5. Explica la diferencia.
8. Simula 100, 1000 y 10000 indicadores con p=0.3. Grafica el error absoluto de frecuencia y explica por qué no es necesariamente decreciente en cada realización.
9. Calcula P(RainToday=Yes) y P(RainTomorrow=Yes) sobre casos completos de ambas columnas. Compara con las marginales usando cada columna por separado.
10. Calcula P(lluvia mañana | humedad de 15 h >= 90%) y reporta el denominador válido.
11. Verifica la ley total usando localidades como partición y casos con localidad y RainTomorrow conocidos.
12. Compara P(lluvia mañana | lluvia hoy) por localidad y estima la misma cantidad global. Explica por qué no deberías promediar tasas locales sin considerar sus tamaños.

## 15. Soluciones

### 1–7. Resolución manual

1. $\Omega=\{SSS,SSN,SNS,SNN,NSS,NSN,NNS,NNN\}$. Exactamente dos: SSN, SNS, NSS. Probabilidad 3/8=0.375 solo bajo equiprobabilidad.
2. Unión=0.45+0.35-0.20=0.60; ninguno=0.40; solo A=0.25.
3. $\binom32/\binom82=3/28\approx0.1071$.
4. P(mañana|hoy)=60/100=0.60; P(hoy|mañana)=60/150=0.40. La conjunta es 0.12 y el producto marginal 0.20×0.30=0.06; no son independientes en la distribución empírica.
5. $0.30(0.60)+0.70(0.10)=0.25$.
6. $0.18/0.25=0.72$.
7. Previa 0.1: $0.08/(0.08+0.18)=0.3077$. Previa 0.5: $0.40/(0.40+0.10)=0.80$. La tasa base afecta la posterior aunque la evidencia tenga las mismas propiedades.

### 8. Simulación

```python
from src.probability import simulate_bernoulli
sizes = [100, 1000, 10000]
x = simulate_bernoulli(0.3, max(sizes))
errors = [abs(x[:n].mean()-0.3) for n in sizes]
plt.plot(sizes, errors, marker="o")
plt.xscale("log")
plt.ylabel("Error absoluto")
plt.show()
```

La convergencia describe el comportamiento asintótico, no una disminución monótona del error.

### 9. Marginales

```python
cols = ["RainToday", "RainTomorrow"]
complete = df[cols].dropna()
print(complete.eq("Yes").mean())
print(df[cols].apply(lambda s: s.dropna().eq("Yes").mean()))
```

Las muestras pueden tener diferente composición debido a ausencias.

### 10. Humedad extrema

```python
mask = subset["Humidity3pm"].ge(90)
print("n:", mask.sum(), "p:", subset.loc[mask, "RainTomorrow"].eq("Yes").mean())
```

### 11. Probabilidad total por localidad

```python
loc = df.dropna(subset=["Location", "RainTomorrow"]).copy()
loc["rain"] = loc["RainTomorrow"].eq("Yes")
g = loc.groupby("Location", observed=True)["rain"].agg(n="size", p="mean")
weights = g["n"] / g["n"].sum()
assert np.isclose((weights*g["p"]).sum(), loc["rain"].mean())
```

### 12. Condicional por localidad

```python
wet = df.dropna(subset=["Location", "RainToday", "RainTomorrow"])
wet = wet.loc[wet["RainToday"].eq("Yes")].copy()
wet["rain"] = wet["RainTomorrow"].eq("Yes")
g = wet.groupby("Location", observed=True)["rain"].agg(n="size", p="mean")
print(g.sort_values("p", ascending=False))
print("Global:", wet["rain"].mean())
print("Ponderada:", np.average(g["p"], weights=g["n"]))
```

Un promedio simple asigna el mismo peso a cada localidad; una tasa global asigna el mismo peso a cada observación válida. Ambas cantidades responden preguntas distintas.

## 16. Errores frecuentes y lista de verificación

- Confundir P(A|B) con P(B|A).
- Sumar marginales sin restar la intersección.
- Suponer equiprobabilidad sin justificarla.
- Confundir eventos mutuamente excluyentes con independientes.
- Interpretar datos ausentes como ausencia de lluvia.
- Mezclar denominadores entre diferentes subconjuntos.
- Confundir frecuencia histórica con pronóstico calibrado.
- Aplicar independencia temporal a registros meteorológicos sin comprobarla.
- Confundir el azar de una simulación con evidencia empírica real.
- Ajustar umbrales y evaluar su rendimiento en los mismos datos.

## 17. Estructura y cierre

```text
estadistica-computacional/
├── docs/05_fundamentos_probabilidad.md
├── notebooks/05_fundamentos_probabilidad.ipynb
├── src/probability.py
├── tests/test_probability.py
├── data/raw/weatherAUS.csv
└── results/tables/
```

Este módulo añade los archivos anteriores sin reemplazar los de módulos 1–4. Las cifras del laboratorio deben calcularse en el CSV; las tablas manuales son simuladas. Los ejemplos de probabilidad describen asociaciones, no modelos de predicción validados.

### Lecturas complementarias

- [OpenIntro Statistics](https://www.openintro.org/book/os/), capítulos de probabilidad.
- [Introduction to Probability — MIT OpenCourseWare](https://ocw.mit.edu/courses/6-041sc-probabilistic-systems-analysis-and-applied-probability-fall-2013/).
- [Khan Academy: estadística y probabilidad](https://es.khanacademy.org/math/statistics-probability).
- [NumPy: generación de números aleatorios](https://numpy.org/doc/stable/reference/random/index.html).
- [Pandas: tablas de contingencia](https://pandas.pydata.org/docs/reference/api/pandas.crosstab.html).

**Siguiente módulo:** distribuciones de probabilidad discretas y continuas, funciones de masa y densidad, función acumulada, esperanza y varianza, Bernoulli, binomial, Poisson, normal, exponencial y gamma, con simulación y evaluación de supuestos.
