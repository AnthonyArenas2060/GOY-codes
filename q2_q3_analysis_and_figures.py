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
print("-"*100)
print("Answer to Question 2:")
print("-"*100)
print(base)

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


colors = {
    'VENTAS_GOY': '#ff9999',     
    'VENTAS_COMP_A': '#66b3ff',  
    'VENTAS_COMP_B': '#99ff99', 
    'VENTAS_COMP_C': '#ffcc99' 
}


cols_ventas = ['VENTAS_GOY', 'VENTAS_COMP_A', 
               'VENTAS_COMP_B', 'VENTAS_COMP_C']

base['TOTAL_CATEGORIA'] = base[cols_ventas].sum(axis=1)

share_total = base[cols_ventas].sum() / base['TOTAL_CATEGORIA'].sum()

plt.figure(figsize=(7, 7))
plt.pie(share_total, labels=['GOY', 'Comp A', 'Comp B', 'Comp C'], 
        autopct='%1.1f%%', colors=[colors[col] for col in cols_ventas])
plt.show()

sns.set_style("whitegrid")

plt.figure(figsize=(8, 4))

for i, col in enumerate(cols_ventas):
    plt.plot(
        base['FECHAID'],
        base[col],
        label=col.replace('_', ' '),
        color=colors[col],
        linewidth=3 if 'GOY' in col else 1.8,
        alpha=0.95 if 'GOY' in col else 0.8
    )

plt.title('Monthly Sales Trend', fontsize=16, weight='bold')
plt.ylabel('Sales (Millions)', fontsize=12)
plt.xlabel('')
plt.xticks(rotation=45)

plt.legend(
    loc='center left',
    bbox_to_anchor=(1.02, 0.5),
    frameon=False
)

plt.tight_layout()
plt.show()

vars_goy = [
    'VENTAS_GOY',
    'PRECIO_GOY',
    'INV_MEDIOS_GOY',
    'INV_BTL_GOY',
    'DIST_MANEJANTES_GOY',
    'DIST_OFERTAS_GOY'
]

labels = {
    'VENTAS_GOY': 'GOY Sales',
    'PRECIO_GOY': 'GOY Price',
    'INV_MEDIOS_GOY': 'Media Investment',
    'INV_BTL_GOY': 'BTL Investment',
    'DIST_MANEJANTES_GOY': 'Weighted Distribution',
    'DIST_OFERTAS_GOY': 'Promotional Distribution'
}


corr_matrix = base[vars_goy].corr()
corr_matrix.rename(index=labels, columns=labels, inplace=True)

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()

plt.show()

plt.figure(figsize=(8, 6))
sns.regplot(x='DIST_MANEJANTES_GOY', y='VENTAS_GOY', data=base, 
            line_kws={'color':'green'}, scatter_kws={'alpha':0.6})

plt.xlabel('Distribution (Manejantes) %')
plt.ylabel('GOY Sales')
plt.grid(False)
plt.show()

vars_comp = [
    'VENTAS_GOY',
    'PRECIO_COMP_A',
    'PRECIO_COMP_B',
    'PRECIO_COMP_C'
]


dt_comp = base[vars_comp].rename(columns={
    'VENTAS_GOY': 'GOY Sales',
    'PRECIO_COMP_A': 'Competitor A Price',
    'PRECIO_COMP_B': 'Competitor B Price',
    'PRECIO_COMP_C': 'Competitor C Price'
})

corr_matrix2 = dt_comp.corr()

plt.figure(figsize=(8, 6))

sns.heatmap(corr_matrix2,
            annot=True,
            cmap='coolwarm',
            vmin=-1, vmax=1,
            fmt=".2f",
            linewidths=0.5)

plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()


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

residual = model.resid

plt.figure(figsize=(8, 5))

plt.scatter(
    base['FECHAID'][1:],
    residual,
    alpha=0.6,
    s=60
)

plt.axhline(
    0,
    linestyle='--',
    linewidth=2
)

plt.xlabel("Date", fontsize=12)
plt.ylabel("Residuals", fontsize=12)

plt.ylim(-0.1, 0.1)

sns.despine()
plt.tight_layout()
plt.grid(False)
plt.show()
