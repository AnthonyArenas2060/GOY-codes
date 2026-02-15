import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import numpy as np

file_path = "Data GOY.xlsx"

with pd.ExcelFile(file_path) as xls:
    ventas = pd.read_excel(xls, "Ventas")
    atl_btl = pd.read_excel(xls, "ATL-BTL")
    dist = pd.read_excel(xls, "DISTRIBUCIONES", header=1)
    precios = pd.read_excel(xls, "PRECIOS")

ventas_td = ventas.pivot(index='FECHAID', columns='marca', values='VENTAS GOY').reset_index()
ventas_td.columns = ['FECHAID', 'VENTAS_COMP_A', 'VENTAS_COMP_B', 'VENTAS_COMP_C', 'VENTAS_GOY']

precios_td = precios.pivot(index='FECHAID', columns='MARCA', values='PRECIO GOY').reset_index()
precios_td.columns = ['FECHAID', 'PRECIO_COMP_A', 'PRECIO_COMP_B', 'PRECIO_COMP_C', 'PRECIO_GOY']

atl_btl.columns = ['FECHAID', 'INV_MEDIOS_GOY', 'INV_BTL_GOY', 
                      'INV_MEDIOS_COMP_A', 'INV_MEDIOS_COMP_B', 'INV_MEDIOS_COMP_C']

dist.columns = ['FECHAID', 
                   'DIST_MANEJANTES_GOY', 'DIST_MANEJANTES_COMP_A', 'DIST_MANEJANTES_COMP_B', 'DIST_MANEJANTES_COMP_C',
                   'DIST_OFERTAS_GOY', 'DIST_OFERTAS_COMP_A', 'DIST_OFERTAS_COMP_B', 'DIST_OFERTAS_COMP_C']

base = ventas_td.merge(atl_btl, on='FECHAID', how='outer')
base = base.merge(dist, on='FECHAID', how='outer')
base = base.merge(precios_td, on='FECHAID', how='outer')

base['FECHAID'] = pd.to_datetime(base['FECHAID'])
base = base.sort_values('FECHAID')

features = [
    'PRECIO_GOY', 
    'DIST_MANEJANTES_GOY', 
    'INV_BTL_GOY', 
    'PRECIO_COMP_B'
]
target = 'VENTAS_GOY'

data_model = base[[target] + features].copy()

data_model['LAG_VENTAS'] = data_model[target].shift(1)

data_model = data_model.dropna()

data_log = np.log(data_model)

y = data_log[target]

X = data_log[features + ['LAG_VENTAS']]


model = sm.OLS(y, X).fit()

print("-"*100)
print("Answer to Question 3:")
print("-"*100)

print(model.summary())

data_log["ventas_pred"] = model.predict(X)

plt.figure(figsize=(9, 6))

plt.scatter(
    data_log["VENTAS_GOY"],
    data_log["ventas_pred"],
    alpha=0.6,
    s=60
)

min_val = min(data_log["VENTAS_GOY"].min(), data_log["ventas_pred"].min())
max_val = max(data_log["VENTAS_GOY"].max(), data_log["ventas_pred"].max())

plt.plot([min_val, max_val],
         [min_val, max_val],
         linestyle="--",
         linewidth=2, color="red")

plt.title("Actual vs Predicted Sales (Log Scale)", fontsize=15, weight="bold")
plt.xlabel("Actual Sales (log)", fontsize=12)
plt.ylabel("Predicted Sales (log)", fontsize=12)

sns.despine()
plt.tight_layout()
plt.grid(False)
plt.show()
