import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
import joblib

# ---------------------------
# 1. GENERACIÓN Y ETIQUETADO DE DATOS
# ---------------------------

np.random.seed(42)
N = 1000
df = pd.DataFrame({
    'Temperatura': np.random.uniform(15, 35, N),
    'Humedad': np.random.uniform(40, 95, N),
    'Presion': np.random.uniform(980, 1030, N),
})

# Etiquetado automático: variable objetivo "Lluvia"
df['Lluvia'] = ((np.random.rand(N) * 0.3) + 
               (df['Humedad'] * 0.015) +    
               (df['Presion'] * -0.008) +   
               7.0).round().astype(int)
df['Lluvia'] = np.clip(df['Lluvia'], 0, 1)

print("Dataset base generado:")
print(df.head())

# ---------------------------
# 2. AUMENTO DE DATOS (DATA AUGMENTACIÓN)
# ---------------------------

# Duplicar con pequeñas variaciones controladas (ruido gaussiano)
df_aug = df.copy()
df_aug['Temperatura'] += np.random.normal(0, 0.5, len(df))
df_aug['Humedad'] += np.random.normal(0, 1.0, len(df))
df_aug['Presion'] += np.random.normal(0, 0.8, len(df))
df = pd.concat([df, df_aug], ignore_index=True)

print(f"\nAumento de datos realizado. Nuevo tamaño del dataset: {df.shape[0]} muestras")

# ---------------------------
# 3. DIVISIÓN DE DATOS Y ESCALADO
# ---------------------------

X = df[['Temperatura', 'Humedad', 'Presion']]
y = df['Lluvia']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------
# 4. ENTRENAMIENTO DEL MODELO
# ---------------------------

model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

print("\n EVALUACIÓN DE LA SOLUCIÓN (Aprendizaje Supervisado)")
print(f"Exactitud (Accuracy): {accuracy_score(y_test, y_pred):.4f}\n")
print(classification_report(y_test, y_pred, target_names=['No Lluvia (0)', 'Lluvia (1)']))

# ---------------------------
# 5. GRÁFICOS DE RESULTADOS
# ---------------------------

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Lluvia', 'Lluvia'])
disp.plot(cmap='Blues')
plt.title("Matriz de Confusión - Modelo de Predicción de Lluvia")
plt.show()

# Distribución de variables
df[['Temperatura', 'Humedad', 'Presion']].hist(bins=15, figsize=(10,4))
plt.suptitle("Distribución de Variables del Dataset")
plt.show()

# ---------------------------
# 6. VALIDACIÓN CRUZADA
# ---------------------------

model_cv = LogisticRegression(random_state=42)
scores = cross_val_score(model_cv, X_train_scaled, y_train, cv=5, scoring='f1')

print(f"\nResultados del F1-Score en 5 Folds:")
print(f"Scores por Fold: {np.round(scores, 4)}")
print(f"F1-Score Promedio (Validación Cruzada): {np.mean(scores):.4f}")
print(f"Desviación Estándar (Variabilidad): {np.std(scores):.4f}")

if np.std(scores) < 0.02:
    print("\n La variabilidad es baja, el modelo es robusto.")
else:
    print("\n La variabilidad es alta, podría ser menos robusto.")

# ---------------------------
# 7. GUARDADO Y CARGA DE MODELO
# ---------------------------

joblib.dump(model, 'rain_predictor_model.joblib')
joblib.dump(scaler, 'scaler.joblib')
print("\n Archivos .joblib guardados exitosamente.")

try:
    loaded_model = joblib.load('rain_predictor_model.joblib')
    loaded_scaler = joblib.load('scaler.joblib')
    print("Modelos cargados correctamente (simulación de servidor Flask).")
except FileNotFoundError:
    print("Error: archivos .joblib no encontrados.")
    loaded_model = None
    loaded_scaler = None

# ---------------------------
# 8. FUNCIÓN DE PREDICCIÓN (API SIMULADA)
# ---------------------------

FEATURE_NAMES = ['Temperatura', 'Humedad', 'Presion']

def flask_predict_function(Temperatura, Humedad, Presion):
    if loaded_model is None or loaded_scaler is None:
        return {"error": "Modelo no disponible."}, 500

    input_data = pd.DataFrame([[Temperatura, Humedad, Presion]], columns=FEATURE_NAMES)
    scaled_data = loaded_scaler.transform(input_data)
    prediction_class = loaded_model.predict(scaled_data)[0]
    prediction_proba = loaded_model.predict_proba(scaled_data)[0]

    if prediction_class == 1:
        resultado = "Lluvia (1)"
        probabilidad = f"{prediction_proba[1]*100:.2f}%"
    else:
        resultado = "No Lluvia (0)"
        probabilidad = f"{prediction_proba[0]*100:.2f}%"

    return {"prediccion": resultado, "probabilidad_maxima": probabilidad, "status": "OK"}, 200

print("\n Función de predicción API definida correctamente.")

# ---------------------------
# 9. PRUEBAS EXTREMAS
# ---------------------------

pruebas = [
    {"Temperatura": 20.0, "Humedad": 95.0, "Presion": 980.0, "label": "Condiciones Extremas de Lluvia"},
    {"Temperatura": 30.0, "Humedad": 45.0, "Presion": 1025.0, "label": "Condiciones Extremas de Buen Tiempo"},
    {"Temperatura": 25.0, "Humedad": 75.0, "Presion": 1005.0, "label": "Condiciones Mixtas"}
]

print("\n RESULTADOS DE PRUEBAS EXTREMAS:")
for test in pruebas:
    resultado, status = flask_predict_function(test["Temperatura"], test["Humedad"], test["Presion"])
    print(f"\n {test['label']}")
    print(f"Entrada: {test}")
    print(f"Predicción: {resultado['prediccion']}")
    print(f"Confianza: {resultado['probabilidad_maxima']} (Status {status})")