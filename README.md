# Clasificador Automatizado de Géneros Musicales

Este proyecto es un sistema End-to-End de clasificación de géneros musicales utilizando Transfer Learning (YAMNet) y Procesamiento de Señales Digitales, construido con Keras y TensorFlow.

Cuenta con una Interfaz Gráfica de Usuario (GUI) interactiva desarrollada en `CustomTkinter` que permite analizar audio desde tres fuentes diferentes en tiempo cuasi-real.

## Estructura de Directorios

- `data/raw/`: Directorio principal de la base de datos cruda. Debe contener las subcarpetas de los géneros musicales extraídas (ej. `blues/`, `classical/`, etc.), cada una con sus respectivos archivos de audio originales.
- `data/processed/`: Directorio autogenerado durante el preprocesamiento. Almacena los audios fragmentados en chunks de 3 segundos limpios y con inyección de ruido blanco (Data Augmentation).
- `models/`: Directorio autogenerado que almacena los tensores binarios extraídos (`X.npy`, `y.npy`), el archivo del modelo entrenado de Keras (`genre_classifier.keras`), el mapeo de etiquetas de las clases (`classes.npy`), y gráficas de resultados como la Matriz de Confusión.
- `src/`: Contiene todo el código fuente del proyecto (`preprocess.py`, `extract_features.py`, `train_model.py`, `gui.py`).

## Preparación de los Datos (GTZAN Dataset)

Antes de ejecutar los scripts de procesamiento, es estrictamente necesario descargar y extraer el Dataset GTZAN (o cualquier otro dataset estructurado de forma similar).
La base de datos original debe colocarse descomprimida dentro de la ruta `data/raw/`. 

La estructura interna obligatoria debe verse así:
```text
data/raw/
  ├── blues/
  │   ├── blues.00000.wav
  │   └── ...
  ├── classical/
  │   ├── classical.00000.wav
  │   └── ...
  └── [otros generos]/
```

## Características Principales

1. **Preprocesamiento y Data Augmentation**: Conversión estandarizada a Mono/16kHz. Inyección de ruido blanco gaussiano (SNR 15 dB) para duplicar la base de datos acústica y evitar el sobreajuste.
2. **Transfer Learning**: Uso de la red YAMNet (MobileNetV1) para extraer embeddings (1024D) de los fragmentos de audio, optimizando drásticamente la carga sobre el hardware durante el entrenamiento.
3. **Clasificador Robusto**: Red Neuronal Densa implementada en Keras con estrategias agresivas de regularización (Dropout al 40% y 30%) y una estrategia de inferencia por Soft Voting (Votación Suave).
4. **GUI Interactiva (Multi-fuente)**:
   - Archivos Locales: Selección nativa de formatos de audio tradicionales.
   - Grabación en Vivo: Captura dinámica desde el micrófono del sistema por 15s con pase directo a memoria RAM (evitando pesadas operaciones I/O en disco).
   - YouTube: Integración autónoma con `yt-dlp` para descargas temporales seguras de streams de audio puro, eludiendo listas de reproducción y previniendo errores de colisión.

## Requisitos e Instalación

El proyecto requiere Python 3.8+ y las siguientes librerías:

```bash
pip install numpy librosa tensorflow tensorflow-hub customtkinter yt-dlp sounddevice scipy
```

Nota: Se requiere tener instalado `ffmpeg` a nivel de sistema operativo (reconocido en las variables de entorno) para que `yt-dlp` y `librosa` puedan procesar eficientemente las conversiones de audio.

## Ejecución del Sistema

El proyecto está diseñado para ejecutarse de manera modular y secuencial. Desde la raíz del proyecto, ejecuta los scripts estrictamente en este orden:

1. **Preparación de Datos y Aumento de Ruido:** 
   ```bash
   python src/preprocess.py
   ```
2. **Extracción de Características (Transfer Learning):** 
   ```bash
   python src/extract_features.py
   ```
3. **Entrenamiento de la Red Neuronal:** 
   ```bash
   python src/train_model.py
   ```
   *(Este script generará tu modelo final `.keras` y una Matriz de Confusión en la carpeta `/models`)*
4. **Despliegue de la Aplicación Gráfica:** 
   ```bash
   python src/gui.py
   ```
