import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans

# Cargar datos
data = pd.read_csv("datos_transporte_no_supervisado.csv")

# Convertir texto a números
le = LabelEncoder()
for col in ['origen','destino','trafico','clima']:
    data[col] = le.fit_transform(data[col])

# Seleccionar variables
X = data[['origen','destino','distancia_km','trafico','clima','tiempo_estimado']]

# Crear modelo KMeans
modelo = KMeans(n_clusters=3, random_state=0)
modelo.fit(X)

# Mostrar resultados
data['grupo'] = modelo.labels_

print(data)