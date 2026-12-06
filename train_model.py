import os
import numpy as np
import pretty_midi
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Configuration
DATASET_PATH = "dataset/maestro-v3.0.0"
SEQUENCE_LENGTH = 50
MAX_FILES = 100
MAX_NOTES = 30000
EPOCHS = 10
BATCH_SIZE = 64

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# Collect MIDI files
midi_files = []

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.lower().endswith(".midi"):
            midi_files.append(os.path.join(root, file))

midi_files = sorted(midi_files)[:MAX_FILES]

print("Selected MIDI files:", len(midi_files))

# Extract pitch sequences
all_pitches = []

for index, file_path in enumerate(midi_files, 1):

    try:
        midi = pretty_midi.PrettyMIDI(file_path)

        notes = []

        for instrument in midi.instruments:
            for note in instrument.notes:
                notes.append((note.start, note.pitch))

        notes.sort(key=lambda x: x[0])

        for _, pitch in notes:
            all_pitches.append(pitch)

            if len(all_pitches) >= MAX_NOTES:
                break

    except Exception as error:
        print("Error:", error)

    if index % 10 == 0:
        print(f"Processed {index} MIDI files")

    if len(all_pitches) >= MAX_NOTES:
        break

print("Total pitches collected:", len(all_pitches))

# Create training sequences
X = []
y = []

for i in range(
    0,
    len(all_pitches) - SEQUENCE_LENGTH,
    5
):
    X.append(all_pitches[i:i + SEQUENCE_LENGTH])
    y.append(all_pitches[i + SEQUENCE_LENGTH])

X = torch.tensor(X, dtype=torch.long)
y = torch.tensor(y, dtype=torch.long)

print("Training samples:", len(X))

dataset = TensorDataset(X, y)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# LSTM Model
class MusicLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(128, 64)

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=128,
            batch_first=True
        )

        self.fc = nn.Linear(128, 128)

    def forward(self, x):

        x = self.embedding(x)

        output, _ = self.lstm(x)

        output = output[:, -1, :]

        return self.fc(output)


model = MusicLSTM().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Training
print("\nStarting LSTM training...")

for epoch in range(EPOCHS):

    total_loss = 0

    model.train()

    for inputs, targets in loader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, targets)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {avg_loss:.4f}"
    )

# Save model
torch.save(model.state_dict(), "model.pth")

print("\nTraining completed!")
print("Model saved as model.pth")