# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "plotly",
# ]
# ///
# MAGIC %md
# MAGIC # Basic statistics - MLOps in Databricks
# MAGIC **Alumna:** Ximena Yamile Serna Angulo (A00842088) · TI2006B Gpo 303
# MAGIC
# MAGIC **Pregunta:** ¿Cómo varían los montos de transacción entre canales (Online vs Store)?
# MAGIC
# MAGIC **Fuente de datos:** dataset sintético generado en el notebook con `numpy` (semilla 42). 200 filas, 100 por canal, montos con distribución lognormal(3.5, 0.6). No hay datos privados ni sensibles.
# MAGIC
# MAGIC **Unidades:** "unidades sintéticas" (no representan moneda real).
# MAGIC
# MAGIC **Nota:** esta línea la edité desde GitHub para probar el pull en Databricks.
# MAGIC
# MAGIC **Política de valores faltantes:** se eliminan las filas con `amount` o `channel` vacíos antes de calcular estadísticas y gráficas. Se reporta cuántas se excluyeron.

# COMMAND ----------

# MAGIC %pip install plotly

# COMMAND ----------

import numpy as np
import pandas as pd
import plotly
import plotly.express as px

rng = np.random.default_rng(42)
df = pd.DataFrame({
    "channel": ["Online"] * 100 + ["Store"] * 100,
    "amount": np.round(rng.lognormal(3.5, 0.6, 200), 2),
})
df.loc[0, "amount"] = np.nan

print("Versions:", np.__version__, pd.__version__, plotly.__version__)
print("Rows:", len(df))
print("Missing values:", df[["amount", "channel"]].isna().sum())

# COMMAND ----------

clean = df.dropna(subset=["amount", "channel"]).copy()
if len(clean) < 2 or not np.isfinite(clean["amount"]).all():
    raise ValueError("Need at least two finite amounts")

print("Analyzed rows:", len(clean), "| Excluded rows:", len(df) - len(clean))
print(clean["amount"].describe().round(2))
print("Median:", round(clean["amount"].median(), 2))

grouped = clean.groupby("channel")["amount"].agg(
    ["count", "mean", "median", "std", "min", "max"]
).round(2)
print(grouped)

# Reconciliación de conteos: la suma por grupo debe ser igual a las filas analizadas
assert grouped["count"].sum() == len(clean), "Group counts do not match analyzed rows"
print("Count check OK:", grouped["count"].sum(), "=", len(clean))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gráficas interactivas (Plotly)

# COMMAND ----------

histogram = px.histogram(
    clean, x="amount", nbins=20, title="Transaction amount distribution",
    labels={"amount": "Amount (synthetic units)"},
)
box = px.box(
    clean, x="channel", y="amount", title="Amounts by channel",
    labels={"amount": "Amount (synthetic units)", "channel": "Channel"},
)
histogram.show()
box.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conclusiones
# MAGIC
# MAGIC De 200 filas se excluyó 1 por monto faltante (canal Online), así que se analizaron 199 (Online 99, Store 100). Los grupos quedan casi del mismo tamaño, por lo que quitar esa fila no sesga mucho la comparación.
# MAGIC
# MAGIC **Observación con estadísticas:** la media (37.61) es mayor que la mediana (32.06), lo que indica que unos pocos montos altos jalan el promedio hacia arriba. Por eso la mediana describe mejor el monto "típico".
# MAGIC
# MAGIC **Observación con gráficas:** el histograma tiene sesgo a la derecha, con la mayoría de montos entre 10 y 60 y una cola larga hasta 190. En el box plot, Store tiene más dispersión y valores atípicos más extremos (máximo 190.25 contra 119.70 de Online), aunque las medianas de ambos canales son parecidas (30.64 vs 32.78).
# MAGIC
# MAGIC **Limitación:** los datos son sintéticos y ambos canales salen de la misma distribución, así que cualquier diferencia entre Online y Store es ruido aleatorio y no un efecto real del canal. Con 100 filas por grupo un solo valor extremo cambia bastante la media y la desviación estándar.
