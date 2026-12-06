# 🎵 AI Music Generator Using Deep Learning

## 📌 Project Overview

AI Music Generator is a Python-based deep learning project that uses an LSTM (Long Short-Term Memory) neural network to learn musical patterns from MIDI datasets and generate new music sequences.

The generated musical sequences are converted into MIDI and WAV audio formats.

## 🎯 Objectives

- Collect classical MIDI music datasets.
- Extract musical notes using Python.
- Build an LSTM-based deep learning model.
- Train the model to learn musical patterns.
- Generate new musical sequences.
- Convert generated music into playable audio.

## 🛠️ Technologies Used

- Python
- PyTorch
- LSTM Neural Networks
- PrettyMIDI
- Music21
- NumPy
- SciPy

## 📂 Project Structure

```text
AI_Music_Generator/
│
├── dataset/
├── generated_music/
│   ├── AI_Composed_Music.mid
│   └── AI_Composed_Music.wav
│
├── model.pth
├── data_preprocessing.py
├── train_model.py
├── generate_music.py
├── play_music.py
├── processed_notes.json
├── requirements.txt
└── README.md
```

## 📊 Dataset

MAESTRO MIDI Dataset – Classical Piano Performances.

## 🧠 Model Architecture

The project uses an LSTM neural network consisting of:

1. Embedding Layer
2. LSTM Layer
3. Fully Connected Layer
4. Softmax-based prediction during music generation

## ⚙️ Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Execution

Step 1: Preprocess MIDI files

```bash
python data_preprocessing.py
```

Step 2: Train the LSTM model

```bash
python train_model.py
```

Step 3: Generate new music

```bash
python generate_music.py
```

Step 4: Convert MIDI into WAV

```bash
python play_music.py
```

## 🎧 Output

The generated music is saved in:

`generated_music/`

- AI_Composed_Music.mid
- AI_Composed_Music.wav

## 🚀 Live Demo

Try the deployed AI Music Generation application here:

🔗 **[Click Here to Open AI Music Generator](https://codealphamusicgeneration-dfgtangmlfquuqthpucqmm.streamlit.app/)**

Experience AI-powered music generation directly through the web application!
## 👩‍💻 Developer

Veeralakshmi Prabhakaran

B.Sc Computer Science (Artificial Intelligence)

## 📌 Internship Task

CodeAlpha – Task 3: Music Generation with AI
