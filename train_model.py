import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import joblib
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def train_and_evaluate_model(csv_path='music_features.csv', model_filename='genre_classifier_model.h5', scaler_filename='scaler.pkl', encoder_filename='encoder.pkl'):
    """
    Loads features, preprocesses data, trains a neural network, performs deep evaluation, and saves the model.
    """
    
    print("--- Starting Model Training Pipeline ---")
    
    # 1. Load Data
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: The dataset file '{csv_path}' was not found.")
        print("Please run 'build_dataset.py' first.")
        return
        
    print(f"Dataset loaded with {len(df)} samples.")

    # Separate features (X) and label (y)
    X = df.drop('genre', axis=1).values
    y = df['genre'].values

    # 2. Preprocessing
    
    # Normalize features using StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, scaler_filename) # Save the scaler
    print(f"Features normalized and StandardScaler saved as '{scaler_filename}'.")

    # Encode genre labels (Rock -> 0, Pop -> 1, etc.)
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    joblib.dump(encoder, encoder_filename) # Save the encoder
    print(f"Labels encoded and LabelEncoder saved as '{encoder_filename}'.")

    # One-hot encode for the neural network output layer
    num_genres = len(np.unique(y))
    # We use y_encoded to ensure the splitting is stratified by genre index
    y_one_hot = pd.get_dummies(y_encoded).values 

    # Split data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_one_hot, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"Training data size: {len(X_train)} | Test data size: {len(X_test)}")
    
    # 3. Build Neural Network Model
    
    input_shape = X_train.shape[1]
    
    model = Sequential([
        Dense(512, activation='relu', input_shape=(input_shape,)),
        Dropout(0.3),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.3),
        # Output layer with 'softmax' activation for multi-class classification
        Dense(num_genres, activation='softmax')
    ])
    
    # Compile the model
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()
    
    # 4. Train the Model
    
    history = model.fit(X_train, y_train, 
                        epochs=50, 
                        batch_size=32, 
                        validation_data=(X_test, y_test), 
                        verbose=1)

    # 5. Evaluate the Model (Basic Metrics)
    
    print("\n--- Model Evaluation ---")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy*100:.2f}%")
    
    
    # -------------------------------------------------------------
    # DEEPER EVALUATION CODE (The 100% Finalization Step)
    # -------------------------------------------------------------

    # 1. Predict labels for the test set
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1) # Convert probabilities to class indices

    # 2. Convert true labels back from one-hot encoding to class indices
    y_true_indices = np.argmax(y_test, axis=1)

    # 3. Decode class indices back to original genre names for reporting
    class_names = encoder.classes_
    y_pred_labels = encoder.inverse_transform(y_pred)
    y_true_labels = encoder.inverse_transform(y_true_indices)

    print("\n\n--- Classification Report (Per-Genre Performance) ---")
    print(classification_report(y_true_labels, y_pred_labels, target_names=class_names, zero_division=0))

    # 4. Generate and Plot Confusion Matrix
    cm = confusion_matrix(y_true_labels, y_pred_labels)

    # Create the plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    # Save the plot
    plt.savefig('confusion_matrix.png')
    print("\nConfusion Matrix plot saved as 'confusion_matrix.png'")
    
    # -------------------------------------------------------------
    # END DEEPER EVALUATION CODE
    # -------------------------------------------------------------

    # 6. Save the Trained Model
    model.save(model_filename)
    print(f"\nTrained model saved as '{model_filename}'.")
    
    # FINAL SUCCESS MESSAGE
    print("\n--- 100% Project Completion Achieved! ---")


if __name__ == "__main__":
    train_and_evaluate_model()