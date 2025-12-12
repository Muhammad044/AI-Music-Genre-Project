import os
import sys
import argparse
import joblib
import numpy as np
# Import the feature extraction function you already defined
from extract_features import extract_features 

# Ensure these file names match what was saved by train_model.py
MODEL_PATH = 'genre_classifier_model.h5'
SCALER_PATH = 'scaler.pkl'
ENCODER_PATH = 'encoder.pkl'

def load_artifacts():
    """Loads the trained model, scaler, and encoder."""
    # We must load Keras/TensorFlow inside the function to ensure the environment is ready
    try:
        from tensorflow import keras
    except ImportError:
        print("Error: TensorFlow/Keras not installed. Please install it to proceed.")
        sys.exit(1)

    try:
        model = keras.models.load_model(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        encoder = joblib.load(ENCODER_PATH)
        return model, scaler, encoder
    except FileNotFoundError as e:
        print(f"Error: Required file not found: {os.path.basename(e.filename)}")
        print("Please ensure you have successfully run 'train_model.py' to generate these files.")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred during artifact loading: {e}")
        sys.exit(1)


def predict_genre(file_path, model, scaler, encoder):
    """Predicts the genre of a given audio file."""
    
    if not os.path.exists(file_path):
        print(f"Error: Audio file not found at path: {file_path}")
        return

    print(f"\n--- Processing Audio File: {os.path.basename(file_path)} ---")
    
    # 1. Feature Extraction
    try:
        features = extract_features(file_path)
    except Exception as e:
        print(f"Error during feature extraction for {file_path}. Is the file format correct? Error: {e}")
        return

    # 2. Reshape and Scale Features
    # The scaler expects a 2D array, even for a single sample
    features = features.reshape(1, -1)
    scaled_features = scaler.transform(features)
    print("Features extracted and scaled.")

    # 3. Model Prediction
    # Suppress verbose output from Keras prediction
    probabilities = model.predict(scaled_features, verbose=0)[0]
    
    # Get the index of the highest probability
    predicted_index = np.argmax(probabilities)
    
    # 4. Decode Prediction
    predicted_genre = encoder.inverse_transform([predicted_index])[0]
    
    # 5. Output Results (Simple UI via CLI)
    print("\n--- Prediction Result ---")
    print(f"Predicted Genre: \033[1m{predicted_genre.upper()}\033[0m")
    
    # Also show top 3 results for better insight
    print("Confidence (Top 3):")
    top_indices = np.argsort(probabilities)[::-1][:3]
    
    for i, index in enumerate(top_indices):
        genre = encoder.inverse_transform([index])[0]
        confidence = probabilities[index] * 100
        print(f"  {i+1}. {genre.capitalize()}: {confidence:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict the music genre of a WAV audio file.",
        epilog="Example: python predict_genre.py data/genres/rock/rock.00001.wav"
    )
    parser.add_argument("audio_file", type=str, help="Path to the audio file you want to classify (e.g., a .wav file).")
    args = parser.parse_args()

    # Load artifacts once
    model, scaler, encoder = load_artifacts()

    # Run prediction
    predict_genre(args.audio_file, model, scaler, encoder)