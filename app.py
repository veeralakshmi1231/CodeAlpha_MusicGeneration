import streamlit as st
import os
import torch
import torch.nn as nn
import pretty_midi

st.set_page_config(
    page_title="AI Music Generator",
    page_icon="🎵",
    layout="centered"
)

st.title("🎵 AI Music Generator")
st.subheader("Create Music Using Artificial Intelligence")

st.write(
    "Generate original musical sequences using "
    "a Deep Learning LSTM model."
)

class MusicLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(128, 64)
        self.lstm = nn.LSTM(64, 128, batch_first=True)
        self.fc = nn.Linear(128, 128)

    def forward(self, x):
        x = self.embedding(x)
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


if st.button("🎹 Generate Music"):

    if not os.path.exists("model.pth"):
        st.error("Trained model not found!")
    else:
        device = torch.device("cpu")

        model = MusicLSTM().to(device)

        model.load_state_dict(
            torch.load(
                "model.pth",
                map_location=device,
                weights_only=True
            )
        )

        model.eval()

        seed = [60] * 50
        generated = seed.copy()

        with torch.no_grad():
            for _ in range(200):
                x = torch.tensor(
                    [generated[-50:]],
                    dtype=torch.long
                )

                prediction = model(x)
                probabilities = torch.softmax(
                    prediction[0], dim=0
                )

                note = torch.multinomial(
                    probabilities, 1
                ).item()

                generated.append(note)

        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0)

        current_time = 0

        for pitch in generated:
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=90,
                    pitch=int(pitch),
                    start=current_time,
                    end=current_time + 0.4
                )
            )
            current_time += 0.4

        midi.instruments.append(instrument)

        os.makedirs("generated_music", exist_ok=True)

        output = "generated_music/AI_Music.mid"
        midi.write(output)

        st.success("Music generated successfully!")

        with open(output, "rb") as file:
            st.download_button(
                "⬇️ Download Generated MIDI",
                file,
                file_name="AI_Music.mid"
            )