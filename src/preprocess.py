import os
import librosa
import numpy as np
import soundfile as sf

def add_white_noise(signal, snr_db=15):
    """
    1. Calculamos la potencia de la señal (P_signal) como la media de sus valores al cuadrado.
    2. Dado un SNR objetivo en decibelios (dB), derivamos la potencia del ruido (P_noise):
       SNR_dB = 10 * log10(P_signal / P_noise)  =>  P_noise = P_signal / (10 ** (SNR_dB / 10))
    3. Muestreamos el ruido de una distribución Gaussiana N(0, sqrt(P_noise)).
    4. Sumamos este ruido aditivo a la señal original.
    """
    p_signal = np.mean(signal ** 2)
    
    if p_signal == 0:
        return signal

    p_noise = p_signal / (10 ** (snr_db / 10.0))
    noise = np.random.normal(0, np.sqrt(p_noise), len(signal))
    noisy_signal = signal + noise
    
    return noisy_signal

def process_audio_file(file_path, output_dir, target_sr=16000, chunk_length_s=3):
    """
    Convierte a mono, remuestrea, divide en chunks y aplica inyeccion de ruido.
    """
    try:
        # Cargamos audio (librosa promedia a mono y remuestrea a 16kHz en la carga)
        signal, sr = librosa.load(file_path, sr=target_sr, mono=True)
        
        samples_per_chunk = int(target_sr * chunk_length_s)
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        
        os.makedirs(output_dir, exist_ok=True)
        
        total_samples = len(signal)
        num_chunks = total_samples // samples_per_chunk
        
        for i in range(num_chunks):
            start_idx = i * samples_per_chunk
            end_idx = start_idx + samples_per_chunk
            
            # Cortamos el chunk exacto
            chunk = signal[start_idx:end_idx]
            
            # Aplicamos data augmentation
            noisy_chunk = add_white_noise(chunk, snr_db=15)
            
            # Nombres para los archivos resultantes
            clean_filename = f"{base_name}_chunk{i}_clean.wav"
            noisy_filename = f"{base_name}_chunk{i}_noisy.wav"
            
            clean_path = os.path.join(output_dir, clean_filename)
            noisy_path = os.path.join(output_dir, noisy_filename)
            
            # Guardamos los archivos
            sf.write(clean_path, chunk, target_sr)
            sf.write(noisy_path, noisy_chunk, target_sr)
            
        print(f"Exito: {base_name}.wav -> {num_chunks} chunks generados.")
        
    except Exception as e:
        print(f"Error procesando {file_path}: {str(e)}")


print("Iniciando procesamiento por lotes del dataset GTZAN")

raw_dir = 'data/raw'
processed_dir = 'data/processed'

# Verificamos que la carpeta origen exista
if not os.path.exists(raw_dir):
    print(f"Error: No se encontró el directorio {raw_dir}.")
else:
    # Iteramos sobre cada subcarpeta de género (blues, classical, etc.)
    for genre_folder in os.listdir(raw_dir):
        genre_path = os.path.join(raw_dir, genre_folder)
        
        # Ignorar si por alguna razón no es una carpeta
        if not os.path.isdir(genre_path):
            continue
            
        print(f"\n--- Procesando género: {genre_folder} ---")
        
        # Iteramos sobre los archivos .wav dentro de la carpeta del género
        for filename in os.listdir(genre_path):
            if filename.endswith('.wav'):
                file_path = os.path.join(genre_path, filename)
                
                # Procesamos y guardamos todo en data/processed/
                process_audio_file(file_path, processed_dir)

print("\nProcesamiento por lotes completado")
