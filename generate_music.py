import os
import torch
import torch.nn as nn
import pretty_midi
import random

# Configuration
SEQUENCE_LENGTH = 50
GENERATE_NOTES = 200

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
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


# Load trained model
model = MusicLSTM().to(device)

model.load_state_dict(
    torch.load("model.pth", map_location=device)
)

model.eval()

print("AI Music Model Loaded Successfully!")

# Create initial seed sequence
seed = [
    random.randint(48, 84)
    for _ in range(SEQUENCE_LENGTH)
]

generated_notes = seed.copy()

# Generate new notes
print("Generating music...")

with torch.no_grad():

    for _ in range(GENERATE_NOTES):

        input_sequence = torch.tensor(
            [generated_notes[-SEQUENCE_LENGTH:]],
            dtype=torch.long
        ).to(device)

        prediction = model(input_sequence)

        probabilities = torch.softmax(
            prediction[0] / 1.0,
            dim=0
        )

        next_note = torch.multinomial(
            probabilities,
            num_samples=1
        ).item()

        generated_notes.append(next_note)


# Convert notes into MIDI
midi = pretty_midi.PrettyMIDI()

instrument = pretty_midi.Instrument(
    program=pretty_midi.instrument_name_to_program(
        "Acoustic Grand Piano"
    )
)

current_time = 0.0

for pitch in generated_notes:

    duration = 0.4

    note = pretty_midi.Note(
        velocity=90,
        pitch=int(pitch),
        start=current_time,
        end=current_time + duration
    )

    instrument.notes.append(note)

    current_time += duration

midi.instruments.append(instrument)

# Save generated music
os.makedirs("generated_music", exist_ok=True)

output_file = "generated_music/AI_Composed_Music.mid"

midi.write(output_file)

print("\nMusic generated successfully!")
print("Saved at:", output_file)