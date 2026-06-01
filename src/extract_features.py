import os
import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub

print("Iniciando Extracción de Caracteristicas")

# Configuración de Rutas
processed_dir = 'data/processed'
features_dir = 'data/features'

# Aseguramos la existencia de la carpeta de salida para los features
os.makedirs(features_dir, exist_ok=True)

# Cargar el modelo YAMNet desde TensorFlow Hub
print("Descargando/Cargando el modelo YAMNet desde TF Hub...")
yamnet_model_handle = 'https://tfhub.dev/google/yamnet/1'
yamnet_model = hub.load(yamnet_model_handle)
print("Modelo YAMNet cargado exitosamente.")

# Listas para almacenar nuestras características y etiquetas iterativamente
X_data = []
y_labels = []

# Verificamos existencia de audios procesados
if not os.path.exists(processed_dir):
    print(f"Error: No se encontró la carpeta de audios procesados '{processed_dir}'.")
else:
    all_files = [f for f in os.listdir(processed_dir) if f.endswith('.wav')]
    total_files = len(all_files)
    
    print(f"Se encontraron {total_files} archivos para procesar en total.")
    
    # Procesamiento de los archivos
    for idx, filename in enumerate(all_files, 1):
        if idx % 500 == 0 or idx == 1 or idx == total_files:
            print(f"Procesando archivo {idx}/{total_files}...")
            
        file_path = os.path.join(processed_dir, filename)
        
        try:
            # Extraer etiqueta del género desde el nombre del archivo
            label = filename.split('.')[0]
            
            # Cargar el audio.
            wav_data, _ = librosa.load(file_path, sr=16000, mono=True)
            
            # Convertir array de NumPy a tensor unidimensional de TensorFlow
            waveform = tf.convert_to_tensor(wav_data, dtype=tf.float32)
            
            # Extracción con YAMNet
            # El modelo retorna 3 outputs (scores, embeddings, spectrogram)
            scores, embeddings, spectrogram = yamnet_model(waveform)
            
            # Promedio Temporal
            # El embedding tiene forma [N_frames, 1024]. Promediamos en el eje temporal (axis=0)
            # para condensar la información de todo el chunk de 3s en un único vector de 1024.
            embedding_mean = np.mean(embeddings.numpy(), axis=0)
            
            # Agregar a nuestras listas
            X_data.append(embedding_mean)
            y_labels.append(label)
            
        except Exception as e:
            print(f"Error al procesar el archivo {filename}: {str(e)}")

    print("\nExtraccion completada. Guardando los tensores en disco.")

    X_array = np.array(X_data)
    y_array = np.array(y_labels)
    
    print(f"  Forma de matriz de caracteristicas (X): {X_array.shape}")
    print(f"  Forma de vector de etiquetas (y): {y_array.shape}")
    
    x_path = os.path.join(features_dir, 'X.npy')
    y_path = os.path.join(features_dir, 'y.npy')
    
    np.save(x_path, X_array)
    np.save(y_path, y_array)
    
    print(f"Archivos guardados exitosamente como {x_path} y {y_path}.")