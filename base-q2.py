import pandas as pd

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