import os
import numpy as np
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


print("Iniciando fase de Entrenamiento del Clasificador")

# Configuración de Rutas
features_dir = 'data/features'
models_dir = 'models'

# Creamos el directorio de modelos si no existe
os.makedirs(models_dir, exist_ok=True)

# Carga de Datos
print("Cargando características (X) y etiquetas (y) pre-calculadas.")
X_path = os.path.join(features_dir, 'X.npy')
y_path = os.path.join(features_dir, 'y.npy')

if not os.path.exists(X_path) or not os.path.exists(y_path):
    print("Error: No se encontraron los archivos .npy en data/features/. Ejecuta la extracción primero.")
    exit()

X = np.load(X_path)
y_text = np.load(y_path)

print(f"Datos cargados exitosamente: {X.shape[0]} muestras de {X.shape[1]} dimensiones.")

# Codificación de Etiquetas
print("Codificando etiquetas categóricas (One-Hot Encoding)")
label_encoder = LabelEncoder()
y_integers = label_encoder.fit_transform(y_text)

# Convertimos los números a formato One-Hot necesario para Softmax
num_classes = len(label_encoder.classes_)
y_categorical = tf.keras.utils.to_categorical(y_integers, num_classes=num_classes)

print(f"Categorías detectadas ({num_classes}): {label_encoder.classes_}")

# División de Datos
print("Dividiendo datos: 80% Entrenamiento / 20% Prueba (Test)")
X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.20, random_state=42)

# Arquitectura del Modelo
print("Construyendo la arquitectura de la red (Keras Sequential).")
model = Sequential([
    Input(shape=(1024,)),                  
    Dense(512, activation='relu'),         
    Dropout(0.4),                          
    Dense(256, activation='relu'),         
    Dropout(0.3),                     
    Dense(num_classes, activation='softmax')
])

model.summary()

# Compilación del Modelo
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Entrenamiento
print("\nComenzando el entrenamiento")

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    verbose=1
)

history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=64,
    validation_data=(X_test, y_test),
    callbacks=[early_stopping, reduce_lr]
)

# Evaluación Final
print("\nEvaluando modelo final en el conjunto de prueba oculto.")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"-> Precisión (Accuracy) Global en Prueba: {test_acc*100:.2f}%")

# Almacenamiento del Modelo Compilado
model_save_path = os.path.join(models_dir, 'genre_classifier.keras')
model.save(model_save_path)
print(f"Modelo final guardado exitosamente en: {model_save_path}")

# Guardamos el mapeo de clases para predicciones futuras
np.save(os.path.join(models_dir, 'classes.npy'), label_encoder.classes_)

# Generación de Gráficas de Rendimiento
print("Generando la gráfica de curvas de aprendizaje (Learning Curves)...")
plt.figure(figsize=(12, 5))

# Sub-gráfico de Precisión
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Entrenamiento', color='blue')
plt.plot(history.history['val_accuracy'], label='Validación', color='orange')
plt.title('Precisión (Accuracy)')
plt.xlabel('Época')
plt.ylabel('Precisión')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# Sub-gráfico de Pérdida
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Entrenamiento', color='blue')
plt.plot(history.history['val_loss'], label='Validación', color='orange')
plt.title('Pérdida (Loss / Cross-Entropy)')
plt.xlabel('Época')
plt.ylabel('Pérdida')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()

# Guardar la gráfica
plot_path = os.path.join(models_dir, 'learning_curves.png')
plt.savefig(plot_path, dpi=300)
print(f"Curva de aprendizaje guardada en: {plot_path}")

# Matriz de Confusión
print("Generando matriz de confusión.")
y_pred_probs = model.predict(X_test)
y_pred_classes = np.argmax(y_pred_probs, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

cm = confusion_matrix(y_true_classes, y_pred_classes, normalize='true')

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='.2%', cmap='Reds', 
            xticklabels=label_encoder.classes_, 
            yticklabels=label_encoder.classes_)
plt.title('Matriz de Confusión del Modelo')
plt.xlabel('Predicción')
plt.ylabel('Valor Real')
plt.tight_layout()

cm_path = os.path.join(models_dir, 'confusion_matrix.png')
plt.savefig(cm_path, dpi=300)
print(f"Matriz de confusión guardada en: {cm_path}")
