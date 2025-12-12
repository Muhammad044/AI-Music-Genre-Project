import librosa
import numpy as np

def extract_features(file_path, duration=30, sr=22050, n_mfcc=13):
    # Load audio file
    y, sr = librosa.load(file_path, sr=sr, duration=duration, mono=True)
    
    # Compute features
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr).T, axis=0)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    spec_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    
    # Combine all features into one vector
    features = np.hstack((mfcc, chroma, zcr, spec_centroid))
    return features
