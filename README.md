# 🎵 AI Music Genre Classification

An AI-powered music genre classification system that analyzes audio signals and predicts the musical genre of a given audio file using machine learning and deep learning.

This project extracts meaningful audio features using **Librosa**, processes them using **Scikit-learn**, and employs a **TensorFlow/Keras neural network** to classify music into different genres. It includes both a command-line prediction interface and a desktop GUI for easy interaction.

---

## ✨ Features

- **Automated Audio Feature Extraction:** Extracts Mel-Frequency Cepstral Coefficients (MFCCs), Chroma features, Zero-Crossing Rate, and Spectral Centroid from audio files.
- **Neural Network Classification:** Uses a fully connected deep neural network to identify music genres.
- **Data Preprocessing:** Applies feature standardization and label encoding before model training.
- **Model Evaluation:** Generates classification reports and confusion matrices to evaluate predictive performance.
- **Command-Line Interface:** Classifies audio files directly through the terminal.
- **Desktop GUI:** Provides a graphical interface for selecting audio files and viewing genre predictions.
- **Prediction Confidence:** Displays the top three predicted genres with their corresponding confidence scores.
- **Saved Model Artifacts:** Stores the trained neural network, feature scaler, and label encoder for reuse without retraining.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Neural network development and training |
| Librosa | Audio processing and feature extraction |
| NumPy | Numerical computations |
| Pandas | Dataset organization and processing |
| Scikit-learn | Feature scaling, label encoding, and evaluation |
| Matplotlib & Seaborn | Confusion matrix visualization |
| Joblib | Saving and loading preprocessing artifacts |
| Tkinter / ttkbootstrap | Desktop graphical interface |
| tqdm | Progress tracking during dataset processing |

## 🧠 How It Works

The system follows a multi-stage machine learning pipeline:

### 1. Audio Feature Extraction

Raw audio files are processed using Librosa. Each audio file is loaded as a mono signal with a sampling rate of 22,050 Hz, using up to 30 seconds of audio.

The system extracts four categories of audio features:

| Feature | Description | Dimensions |
|---|---|---:|
| MFCCs | Capture important characteristics of the audio's spectral envelope | 13 |
| Chroma | Represents the distribution of musical pitch classes | 12 |
| Zero-Crossing Rate | Measures how frequently the audio signal changes sign | 1 |
| Spectral Centroid | Represents the spectral center of mass of the audio | 1 |

The mean of each feature across audio frames is calculated, producing a **27-dimensional feature vector** for each audio file.

### 2. Dataset Preparation

The extracted features are organized into a structured CSV dataset using Pandas.

Each audio sample is represented by its 27 extracted features and its corresponding genre label.

The dataset is organized by genre folders, allowing the script to automatically identify genre categories.

### 3. Data Preprocessing

Before training, the extracted features undergo preprocessing:

- **StandardScaler:** Normalizes numerical features to improve model training.
- **LabelEncoder:** Converts genre labels into numerical representations.
- **One-Hot Encoding:** Converts encoded genre labels into a format suitable for multiclass classification.
- **Train-Test Split:** Divides the dataset into 80% training and 20% testing data using stratified sampling.

### 4. Neural Network Architecture

The classification model is built using TensorFlow/Keras and consists of fully connected dense layers.

| Layer | Configuration |
|---|---|
| Input | 27 audio features |
| Dense Layer 1 | 512 neurons, ReLU |
| Dropout | 30% |
| Dense Layer 2 | 256 neurons, ReLU |
| Dropout | 30% |
| Dense Layer 3 | 128 neurons, ReLU |
| Dropout | 30% |
| Output Layer | Number of genre classes, Softmax |

**Training configuration:**

- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: Categorical Crossentropy
- Evaluation Metric: Accuracy
- Epochs: 50
- Batch Size: 32

### 5. Model Evaluation

After training, the model is evaluated using the test dataset.

The project generates:

- Test loss and accuracy.
- Classification report with precision, recall, and F1-score.
- Confusion matrix to visualize correct and incorrect genre predictions.

The confusion matrix is saved as `confusion_matrix.png`.

### 6. Genre Prediction

Once trained, the model can classify new audio files without repeating the training process.

The prediction pipeline:

1. Loads the saved neural network, scaler, and label encoder.
2. Extracts the same 27 audio features from the input file.
3. Applies the previously fitted feature scaler.
4. Generates genre probabilities through the neural network.
5. Identifies the highest-probability genre.
6. Displays the top three predictions with confidence scores.

---

## 📂 Project Structure

```text
AI-Music-Genre-Project/
│
├── build_dataset.py
│   └── Builds the feature dataset from audio files
│
├── extract_features.py
│   └── Extracts audio features using Librosa
│
├── train_model.py
│   └── Trains and evaluates the neural network
│
├── predict_genre.py
│   └── Performs genre prediction through the CLI
│
├── gui_classifier.py
│   └── Provides the desktop graphical interface
│
├── genre_classifier_model.h5
│   └── Saved trained neural network
│
├── scaler.pkl
│   └── Saved feature scaler
│
├── encoder.pkl
│   └── Saved genre label encoder
│
├── confusion_matrix.png
│   └── Model evaluation visualization
│
├── requirements.txt
│   └── Python dependencies
│
└── .gitignore
    └── Excludes datasets and generated files
```

## 🚀 Getting Started

### Prerequisites

- Python installed on your system.
- pip package manager.
- WAV audio files for classification.
- Git (optional, for cloning the repository).

### 1. Clone the Repository

```bash
git clone https://github.com/Muhammad044/AI-Music-Genre-Project.git
```

Navigate into the project directory:

```bash
cd AI-Music-Genre-Project
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

For the desktop GUI, install its additional dependency:

```bash
pip install ttkbootstrap
```

## 📊 Dataset Preparation

The project expects audio files organized into separate folders according to their genres.

For example:

```text
data/
└── genres/
    ├── blues/
    │   ├── blues.00000.wav
    │   └── blues.00001.wav
    │
    ├── classical/
    │   ├── classical.00000.wav
    │   └── classical.00001.wav
    │
    ├── country/
    ├── disco/
    ├── hiphop/
    ├── jazz/
    ├── metal/
    ├── pop/
    ├── reggae/
    └── rock/
```

Place your genre-organized WAV dataset inside `data/genres/`.

The raw dataset is not included in this repository.

### Build the Feature Dataset

Run:

```bash
python build_dataset.py
```

This script processes the audio files, extracts their features, and generates:

```text
music_features.csv
```

## 🏋️ Training the Model

After generating the feature dataset, run:

```bash
python train_model.py
```

The training script will:

1. Load the extracted feature dataset.
2. Preprocess and normalize the features.
3. Encode genre labels.
4. Split the dataset into training and testing sets.
5. Build and train the neural network.
6. Evaluate the model.
7. Generate a classification report and confusion matrix.
8. Save the trained model and preprocessing artifacts.

The generated artifacts are:

```text
genre_classifier_model.h5
scaler.pkl
encoder.pkl
confusion_matrix.png
```

**Note:** The repository already contains trained model artifacts, so you can use the existing model for predictions without training it again.

## 🎧 Making Predictions

### Option 1: Command-Line Interface

To classify a WAV audio file, execute:

```bash
python predict_genre.py path/to/your/audio.wav
```

For example:

```bash
python predict_genre.py data/genres/rock/rock.00001.wav
```

The system displays the predicted genre and the top three genre predictions with their confidence scores.

### Option 2: Graphical User Interface

Launch the desktop application:

```bash
python gui_classifier.py
```

The application provides an interactive interface where you can:

1. Select a WAV audio file from your computer.
2. Process the selected audio.
3. View the predicted music genre.
4. See the top three genre predictions and their confidence scores.

---

## 📈 Model Evaluation

The project generates a confusion matrix to visualize the classification performance across different genres.

![Music Genre Classification Confusion Matrix](confusion_matrix.png)

The confusion matrix helps identify which genres the model distinguishes effectively and which genres may share similar audio characteristics.

For numerical performance results, run the training script and refer to the generated classification report and test accuracy.

## 📋 Requirements

The project's dependencies are listed in `requirements.txt`:

```text
numpy
pandas
librosa
scikit-learn
tensorflow
joblib
tqdm
soundfile
matplotlib
```

Seaborn is also used for confusion matrix visualization and should be installed:

```bash
pip install seaborn
```

For the desktop interface:

```bash
pip install ttkbootstrap
```

## ⚠️ Notes and Limitations

- The current implementation accepts WAV audio files through its CLI and GUI interfaces.
- Audio feature extraction uses up to 30 seconds of mono audio sampled at 22,050 Hz.
- The model's classification performance depends on the quality, diversity, and balance of the training dataset.
- Confidence scores represent the neural network's predicted class probabilities and should not automatically be interpreted as calibrated probabilities.
- The raw audio dataset is excluded from the repository and must be provided separately.
- TensorFlow/Keras version compatibility may affect loading previously saved model artifacts.

## 🔮 Future Improvements

Potential extensions include:

- Supporting additional audio formats such as MP3 and FLAC.
- Experimenting with CNN-based audio classification architectures.
- Exploring spectrogram-based deep learning approaches.
- Improving model performance through hyperparameter tuning.
- Adding interactive audio playback and visualization.
- Developing a web-based interface for music classification.
- Improving generalization across diverse music datasets.

## 👨‍💻 Author

**Muhammad Bin Javaid**

Computer Science Student | AI & Machine Learning Enthusiast

GitHub: [@Muhammad044](https://github.com/Muhammad044)

Project Repository: [AI Music Genre Classification](https://github.com/Muhammad044/AI-Music-Genre-Project)

---

*Built as an exploration of audio signal processing, machine learning, and deep learning for automated music genre classification.*
