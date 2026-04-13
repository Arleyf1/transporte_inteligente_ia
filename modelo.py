import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Cargar datos
data = pd.read_csv("datos_transporte.csv")

# Convertir texto a números
le = LabelEncoder()
for col in ['origen','destino','trafico','clima','ruta_optima']:
    data[col] = le.fit_transform(data[col])

# Variables
X = data[['origen','destino','distancia_km','trafico','clima','tiempo_estimado']]
y = data['ruta_optima']

# Dividir datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Crear modelo
modelo = DecisionTreeClassifier()
modelo.fit(X_train, y_train)

# Probar modelo
y_pred = modelo.predict(X_test)

print("Precisión:", accuracy_score(y_test, y_pred))