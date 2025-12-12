import ttkbootstrap as ttk
from tkinter import filedialog, messagebox, constants
import joblib
import numpy as np
import os
import sys

# Import the core feature extraction function
from extract_features import extract_features 

# Attempt to import TensorFlow/Keras only once for efficiency
try:
    from tensorflow import keras
except ImportError:
    messagebox.showerror("Dependency Error", "TensorFlow/Keras is required but not installed.")
    sys.exit(1)

# Configuration - ensure these file names match what was saved
MODEL_PATH = 'genre_classifier_model.h5'
SCALER_PATH = 'scaler.pkl'
ENCODER_PATH = 'encoder.pkl'

# Global variables to store the loaded AI components
model, scaler, encoder = None, None, None

def load_artifacts():
    """Loads the trained model, scaler, and encoder globally."""
    global model, scaler, encoder
    try:
        # Suppress Keras loading warnings for a cleaner GUI startup
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
        model = keras.models.load_model(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        encoder = joblib.load(ENCODER_PATH)
        return True
    except FileNotFoundError as e:
        messagebox.showerror("Initialization Error", 
                             f"Required file not found: {os.path.basename(e.filename)}\n"
                             f"Please ensure you ran 'train_model.py' successfully.")
        return False
    except Exception as e:
        messagebox.showerror("Loading Error", f"An unexpected error occurred: {e}")
        return False

def get_prediction_details(file_path):
    """Predicts the genre of a single audio file and returns a tuple (main_genre, detail_string)."""
    try:
        # 1. Feature Extraction & Scaling
        features = extract_features(file_path).reshape(1, -1)
        scaled_features = scaler.transform(features)

        # 2. Model Prediction
        probabilities = model.predict(scaled_features, verbose=0)[0]
        
        # 3. Decode and Format
        top_indices = np.argsort(probabilities)[::-1]
        top_genres = encoder.inverse_transform(top_indices)
        
        # Get the highest prediction
        predicted_genre = top_genres[0].upper()
        
        detail_str = "Top Predictions:\n"
        
        # List top 3 predictions
        for i in range(min(3, len(top_genres))):
            genre = top_genres[i]
            confidence = probabilities[top_indices[i]] * 100
            detail_str += f"  {i+1}. {genre.capitalize()}: {confidence:.2f}%\n"
            
        return predicted_genre, detail_str
        
    except Exception as e:
        return "ERROR", f"Prediction Error: Could not process file.\nDetails: {e}"


def open_file_dialog():
    """Opens a file dialog, gets the audio path, and triggers prediction."""
    if not all([model, scaler, encoder]):
        messagebox.showwarning("Warning", "Model components are not loaded. Please restart the app.")
        return

    file_path = filedialog.askopenfilename(
        title="Select Audio File for Classification",
        filetypes=[("Audio Files", "*.wav"), ("All Files", "*.*")]
    )
    
    if file_path:
        # Update path display
        path_label.config(text=f"Selected File: {os.path.basename(file_path)}")
        
        # Perform prediction and update result display
        main_genre, detail_str = get_prediction_details(file_path)
        
        # Update Main Prediction Label with bright color
        main_prediction_label.config(text=main_genre, bootstyle="danger") # Use 'danger' (red) or 'success' (green)
        
        # Update detailed confidence scores
        detail_text.config(text=detail_str)


# --- TKINTER GUI SETUP (Using ttkbootstrap) ---
root = ttk.Window(title="Music Genre Classifier", themename="darkly")
root.geometry("600x480") # Increased height slightly
root.resizable(False, False)

# Main container frame
main_frame = ttk.Frame(root, padding=20)
main_frame.pack(fill=constants.BOTH, expand=True)

# 1. Title Label 
title_label = ttk.Label(main_frame, 
                       text="AI Music Genre Classifier", 
                       font=("Helvetica", 18, "bold"),
                       bootstyle="primary")
title_label.pack(pady=(10, 25))

# 2. Select File Button 
select_button = ttk.Button(main_frame, 
                         text="Select Audio File (.wav)", 
                         command=open_file_dialog, 
                         bootstyle="success-outline",
                         width=25)
select_button.pack(pady=10)

# 3. File Path Display
path_label = ttk.Label(main_frame, text="Selected File: None", bootstyle="info")
path_label.pack(pady=(5, 20))

# 4. Prediction Result Display (Using a Labelframe for grouping)
result_frame = ttk.Labelframe(main_frame, text="Prediction Results", padding=15)
result_frame.pack(pady=10, fill=constants.X, expand=True)

# --- Sub-components for prediction highlighting ---

# A. Prediction Title
ttk.Label(result_frame, text="PREDICTED GENRE:", font=("Helvetica", 12)).pack(anchor='w', padx=5, pady=(0, 5))

# B. Main Predicted Genre (BIG and BRIGHT)
main_prediction_label = ttk.Label(result_frame, 
                                 text="[SELECT FILE]", 
                                 font=("Helvetica", 28, "bold"), 
                                 bootstyle="danger") # Bright red color!
main_prediction_label.pack(anchor='center', fill=constants.X, pady=(0, 15))


# C. Detailed Confidence Scores
detail_text = ttk.Label(result_frame, 
                       text="Confidence scores will appear here...", 
                       font=("Consolas", 11), 
                       justify="left", 
                       anchor="w",
                       bootstyle="secondary")
detail_text.pack(fill=constants.BOTH, expand=True, padx=5)


# Initialize components and start GUI loop
if load_artifacts():
    root.mainloop()