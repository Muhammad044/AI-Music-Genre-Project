import os
import pandas as pd
from extract_features import extract_features
from tqdm import tqdm

def build_dataset(data_folder='data/genres', output_csv='music_features.csv'):
    genres = [g for g in os.listdir(data_folder) if os.path.isdir(os.path.join(data_folder, g))]
    rows = []
    for genre in genres:
        folder = os.path.join(data_folder, genre)
        files = [f for f in os.listdir(folder) if f.endswith('.wav')]
        for file in tqdm(files, desc=f"Processing {genre}"):
            try:
                feats = extract_features(os.path.join(folder, file))
                rows.append(list(feats) + [genre])
            except Exception as e:
                print(f"Error with {file}: {e}")
    cols = [f"mfcc_{i}" for i in range(13)] + [f"chroma_{i}" for i in range(12)] + ["zcr", "spec_centroid", "genre"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(output_csv, index=False)
    print("Dataset saved to", output_csv)

if __name__ == "__main__":
    build_dataset()
