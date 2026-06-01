import os
import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub
import customtkinter as ctk
from tkinter import filedialog, messagebox
import time


import yt_dlp
import sounddevice as sd
import scipy


print("Inicializando aplicación y cargando modelos")

models_dir = 'models'
model_path = os.path.join(models_dir, 'genre_classifier.keras')
classes_path = os.path.join(models_dir, 'classes.npy')

if not os.path.exists(model_path) or not os.path.exists(classes_path):
    print(f"No se encontraron los modelos en '{models_dir}/'.")
    print("Asegúrate de haber ejecutado src/train_model.py primero.")
    exit(1)

print("1/3 Descargando/Cargando YAMNet desde TensorFlow Hub.")
yamnet_model_handle = 'https://tfhub.dev/google/yamnet/1'
yamnet_model = hub.load(yamnet_model_handle)

print("2/3 Cargando modelo clasificador Keras local.")
genre_classifier = tf.keras.models.load_model(model_path)

print("3/3 Cargando mapeo de etiquetas de géneros.")
genre_classes = np.load(classes_path)

print("\nIniciando la Interfaz Gráfica.")


# DISEÑO Y LÓGICA DE LA INTERFAZ GRÁFICA

class MusicClassifierApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Configuración principal
        self.title("Clasificador de Géneros Musicales")
        self.geometry("650x750")
        self.resizable(False, False)
        
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.selected_file_path = None

        # --- TÍTULO ---
        self.title_label = ctk.CTkLabel(
            self, text="Clasificador de Géneros Musicales", font=ctk.CTkFont(size=28, weight="bold")
        )
        self.title_label.pack(pady=(20, 10))

        # --- BLOQUE 1: ARCHIVO LOCAL ---
        self.select_btn = ctk.CTkButton(
            self, text="Seleccionar Archivo Local", command=self.select_file,
            font=ctk.CTkFont(size=14), height=40, width=250
        )
        self.select_btn.pack(pady=5)

        # --- BLOQUE 2: YOUTUBE ---
        self.yt_separator = ctk.CTkLabel(
            self, text="──────── O ingresa un enlace de YouTube: ────────", text_color="gray", font=ctk.CTkFont(size=12)
        )
        self.yt_separator.pack(pady=(10, 5))

        self.yt_entry = ctk.CTkEntry(
            self, placeholder_text="https://www.youtube.com/watch?v=...", width=450, height=35
        )
        self.yt_entry.pack(pady=5)

        self.yt_btn = ctk.CTkButton(
            self, text="Analizar desde YouTube", command=self.analyze_youtube,
            font=ctk.CTkFont(size=16, weight="bold"), fg_color="#C4302B", hover_color="#A32420", height=45, width=250
        )
        self.yt_btn.pack(pady=5)

        # --- BLOQUE 3: MICRÓFONO ---
        self.mic_separator = ctk.CTkLabel(
            self, text="──────── O graba directamente desde tu entorno: ────────", text_color="gray", font=ctk.CTkFont(size=12)
        )
        self.mic_separator.pack(pady=(10, 5))

        self.mic_btn = ctk.CTkButton(
            self, text="Grabar desde Micrófono (15s)", command=self.record_microphone,
            font=ctk.CTkFont(size=16, weight="bold"), fg_color="#F28C28", hover_color="#D17319", height=45, width=250
        )
        self.mic_btn.pack(pady=5)

        # --- BLOQUE 4: ESTADO Y ANALIZAR ---
        self.audio_status_label = ctk.CTkLabel(
            self, text="Esperando origen de audio...", text_color="gray", font=ctk.CTkFont(size=14, slant="italic"), wraplength=550
        )
        self.audio_status_label.pack(pady=(20, 5))

        self.analyze_btn = ctk.CTkButton(
            self, text="Analizar", command=self.analyze_audio,
            font=ctk.CTkFont(size=18, weight="bold"), fg_color="#1f6aa5", hover_color="#144870", height=50, width=300, state="disabled"
        )
        self.analyze_btn.pack(pady=5)

        # --- BLOQUE 5: RESULTADOS ---
        self.results_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.results_frame.pack(pady=10, fill="x")
        
        self.result_label_1 = ctk.CTkLabel(
            self.results_frame, text="", font=ctk.CTkFont(size=36, weight="bold"), text_color="#00FFCC"
        )
        self.result_label_1.pack(pady=(5, 2))
        
        self.result_label_2 = ctk.CTkLabel(
            self.results_frame, text="", font=ctk.CTkFont(size=24), text_color="lightgray"
        )
        self.result_label_2.pack(pady=2)
        
        self.result_label_3 = ctk.CTkLabel(
            self.results_frame, text="", font=ctk.CTkFont(size=20), text_color="gray"
        )
        self.result_label_3.pack(pady=2)

    def select_file(self):
        """Bloque 1: Carga desde archivo local."""
        filepath = filedialog.askopenfilename(
            title="Selecciona una pista musical",
            filetypes=[("Archivos de Audio", "*.wav *.mp3 *.m4a"), ("Todos los archivos", "*.*")]
        )
        
        if filepath:
            self.selected_file_path = filepath
            filename = os.path.basename(filepath)
            self.audio_status_label.configure(text=f"Origen: {filename}", text_color="white")
            self.analyze_btn.configure(state="normal", fg_color="#2FA572", hover_color="#1E7A52")
            self._clear_results()

    def analyze_youtube(self):
        """Bloque 2: Descarga de YouTube e Inferencia automática."""
        url = self.yt_entry.get().strip()
        if not url:
            messagebox.showwarning("Falta Enlace", "Por favor, pega un enlace válido de YouTube primero.")
            return

        print(f"DEBUG: URL recibida del entry: {url}")

        self._clear_results()
        self.audio_status_label.configure(text="Descargando audio de YouTube...", text_color="yellow")
        self.update() 
        temp_audio_file = 'temp_youtube'
        final_file = f"{temp_audio_file}.wav"
        
        for ext in ['.wav', '.m4a', '.webm', '.mp4', '.part', '.ytdl']:
            if os.path.exists(temp_audio_file + ext):
                try:
                    os.remove(temp_audio_file + ext)
                except:
                    pass
        
        # Limpieza de URL
        if '&' in url:
            url = url.split('&')[0]

        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': temp_audio_file,
            'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'wav'}],
            'quiet': True,
            'noprogress': True,
            'noplaylist': True,
            'no_warnings': True,
            'overwrites': True
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info_dict = ydl.extract_info(url, download=True)
                video_title = info_dict.get('title', 'Audio de YouTube')

            self.yt_entry.delete(0, 'end')
            
            if os.path.exists(final_file):
                self.selected_file_path = final_file
                # Actualizar el Label central con el nombre extraído
                self.audio_status_label.configure(text=f"Origen: {video_title}", text_color="white")
                
                # Inferencia
                self.analyze_audio()
            else:
                raise FileNotFoundError("No se encontró el archivo descargado.")

        except Exception as e:
            self.audio_status_label.configure(text="Error en descarga de YouTube", text_color="red")
            messagebox.showerror("Error de YouTube", f"No se pudo descargar el audio:\n\n{str(e)}")

    def record_microphone(self):
        """Bloque 3: Grabación ambiental en vivo (15s) e Inferencia automática."""
        self._clear_results()
        
        # UI: Modo grabación
        self.audio_status_label.configure(text="🔴 Grabando entorno... Reproduzca música ahora (15 segundos)", text_color="#FF4C4C")
        self.analyze_btn.configure(state="disabled")
        self.update()
        
        try:
            fs = 16000  # Frecuencia de muestreo requerida por YAMNet
            duration = 15  # Segundos
            
            # Iniciar captura de audio en segundo plano (1 canal, flotante 32bits)
            recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
            
            # Cuenta regresiva dinámica en la UI
            for remaining in range(duration, 0, -1):
                self.audio_status_label.configure(
                    text=f"🔴 Grabando entorno... {remaining}s restantes", 
                    text_color="#FF4C4C"
                )
                self.update()
                time.sleep(1)
                
            sd.wait() # Asegurar sincronización final de la tarjeta de sonido
            
            # Aplanar de matriz (N, 1) a vector (N,) que es lo que espera Keras/librosa
            audio_flat = recording.flatten()
            
            self.audio_status_label.configure(text="Origen: Grabación de Micrófono (15s)", text_color="white")
            self.update()
            
            # Pasar directamente a inferencia sin escribir en disco
            self.analyze_audio(audio_data=audio_flat)
            
        except Exception as e:
            self.audio_status_label.configure(text="Error de Micrófono", text_color="red")
            messagebox.showerror("Fallo de Hardware", f"Verifica que tengas un micrófono conectado y accesible.\n\nDetalle: {str(e)}")

    def analyze_audio(self, audio_data=None):
        """
        Inferencia.
        Si 'audio_data' es proporcionado (como en la grabación de micrófono),
        se usa directamente ese array. De lo contrario, lee del disco local.
        """
        if audio_data is None and not self.selected_file_path:
            return
            
        self._clear_results()
        self.result_label_1.configure(text="Procesando...", text_color="yellow", font=ctk.CTkFont(size=24, slant="italic"))
        self.update() 
        
        try:
            # Cargar datos
            if audio_data is not None:
                wav_data = audio_data
            else:
                wav_data, sr = librosa.load(self.selected_file_path, sr=16000, mono=True)
            
            # Configuración de Marcos (Chunks)
            samples_per_chunk = 16000 * 3 # 3 segundos exactos
            total_samples = len(wav_data)
            num_chunks = total_samples // samples_per_chunk
            
            if num_chunks == 0:
                raise ValueError("El audio capturado es demasiado corto. Requiere al menos 3 segundos ininterrumpidos.")
                
            chunk_probabilities = []
            
            # Extraer embeddings por fragmento
            for i in range(num_chunks):
                start_idx = i * samples_per_chunk
                end_idx = start_idx + samples_per_chunk
                chunk = wav_data[start_idx:end_idx]
                
                waveform = tf.convert_to_tensor(chunk, dtype=tf.float32)
                _, embeddings, _ = yamnet_model(waveform)
                
                embedding_mean = np.mean(embeddings.numpy(), axis=0)
                embedding_batch = np.expand_dims(embedding_mean, axis=0)
                
                prediction_probs = genre_classifier.predict(embedding_batch, verbose=0)
                chunk_probabilities.append(prediction_probs[0])
                
            # Decisión Final por Votación Suave (Soft Voting)
            avg_probabilities = np.mean(chunk_probabilities, axis=0)
            
            # Podio Top 3
            top_3_indices = np.argsort(avg_probabilities)[::-1][:3]
            top_genres = [genre_classes[i].upper() for i in top_3_indices]
            top_probs = [avg_probabilities[i] * 100 for i in top_3_indices]
            
            self.result_label_1.configure(text=f"1. {top_genres[0]} ({top_probs[0]:.1f}%)", text_color="#00FFCC", font=ctk.CTkFont(size=36, weight="bold"))
            self.result_label_2.configure(text=f"2. {top_genres[1]} ({top_probs[1]:.1f}%)", text_color="lightgray", font=ctk.CTkFont(size=24, slant="roman"))
            self.result_label_3.configure(text=f"3. {top_genres[2]} ({top_probs[2]:.1f}%)", text_color="gray", font=ctk.CTkFont(size=20, slant="roman"))
            
        except Exception as e:
            self.result_label_1.configure(text="Error de Procesamiento", text_color="red", font=ctk.CTkFont(size=24))
            self.result_label_2.configure(text="")
            self.result_label_3.configure(text="")
            messagebox.showerror("Error Critico", f"Ocurrió un fallo en la inferencia:\n\n{str(e)}")
            
    def _clear_results(self):
        """Limpia los textos de resultados."""
        self.result_label_1.configure(text="")
        self.result_label_2.configure(text="")
        self.result_label_3.configure(text="")

if __name__ == "__main__":
    app = MusicClassifierApp()
    app.mainloop()
