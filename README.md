# Clasificador Automatizado de Géneros Musicales 🎵🤖

Este proyecto es un sistema *End-to-End* de clasificación de géneros musicales utilizando **Transfer Learning (YAMNet)** y Procesamiento de Señales Digitales, construido con Keras y TensorFlow.

Cuenta con una **Interfaz Gráfica de Usuario (GUI)** interactiva desarrollada en `CustomTkinter` que permite analizar audio desde tres fuentes diferentes en tiempo cuasi-real.

## Características Principales 🚀

1. **Preprocesamiento y Data Augmentation**: Conversión estandarizada a Mono/16kHz. Inyección de ruido blanco gaussiano (SNR 15 dB) para duplicar la base de datos acústica y evitar el sobreajuste.
2. **Transfer Learning**: Uso de la red **YAMNet** (MobileNetV1) para extraer *embeddings* (1024D) de los fragmentos de audio, optimizando drásticamente la carga sobre el hardware durante el entrenamiento.
3. **Clasificador Robusto**: Red Neuronal Densa implementada en Keras con estrategias agresivas de regularización (Dropout al 40% y 30%) y una estrategia de inferencia por *Soft Voting* (Votación Suave).
4. **GUI Interactiva (Multi-fuente)**:
   - 📂 **Archivos Locales**: Selección nativa de formatos de audio tradicionales.
   - 🔴 **Grabación en Vivo**: Captura dinámica desde el micrófono del sistema por 15s con pase directo a RAM (evitando pesadas operaciones I/O en disco).
   - 🌐 **YouTube**: Integración autónoma con `yt-dlp` para descargas seguras, eludiendo listas de reproducción de manera nativa.

## Requisitos e Instalación ⚙️

El proyecto requiere **Python 3.8+** y las siguientes librerías:

```bash
pip install numpy librosa tensorflow tensorflow-hub customtkinter yt-dlp sounddevice scipy
```

> **Nota:** Se requiere tener instalado `ffmpeg` a nivel de sistema (variables de entorno) para que `yt-dlp` y `librosa` puedan procesar eficientemente los formatos de audio pesados.

## Módulos y Uso 💻

El proyecto está diseñado para ejecutarse de manera modular y secuencial. Desde la raíz del proyecto, ejecuta:

1. **Preparación de Datos:** 
   ```bash
   python src/preprocess.py
   ```
2. **Extracción de Embeddings:** 
   ```bash
   python src/extract_features.py
   ```
3. **Entrenamiento de la Red:** 
   ```bash
   python src/train_model.py
   ```
   *(Este script generará tu modelo final `.keras` y una Matriz de Confusión en la carpeta `/models`)*
4. **Despliegue de la Aplicación:** 
   ```bash
   python src/gui.py
   ```
