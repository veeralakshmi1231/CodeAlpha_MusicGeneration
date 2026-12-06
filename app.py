import streamlit as st
import torch
import torch.nn as nn
import pretty_midi
import numpy as np
import io
import wave
import random

st.set_page_config(
    page_title="AI Music Generator",
    page_icon="🎵",
    layout="centered"
)

st.title("🎵 AI Music Generator")
st.subheader("Create Music Using Artificial Intelligence")

st.write(
    "Generate original musical sequences "
    "using a Deep Learning LSTM model."
)

# LSTM Model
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


@st.cache_resource
def load_model():

    device = torch.device("cpu")

    model = MusicLSTM()

    model.load_state_dict(
        torch.load(
            "model.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return model


def generate_music():

    model = load_model()

    seed = [
        random.randint(48, 84)
        for _ in range(50)
    ]

    generated = seed.copy()

    with torch.no_grad():

        for _ in range(200):

            inputs = torch.tensor(
                [generated[-50:]],
                dtype=torch.long
            )

            prediction = model(inputs)[0]

            # Temperature sampling
            temperature = 1.3
            prediction = prediction / temperature

            # Avoid recently repeated notes
            for note in set(generated[-5:]):
                prediction[note] -= 1.5

            # Top-K sampling
            top_k = 12

            values, indices = torch.topk(
                prediction, top_k
            )

            probabilities = torch.softmax(
                values, dim=0
            )

            selected = torch.multinomial(
                probabilities, 1
            )

            next_note = indices[selected].item()

            generated.append(next_note)

    return generated


def create_midi(notes):

    midi = pretty_midi.PrettyMIDI()

    instrument = pretty_midi.Instrument(program=0)

    current_time = 0.0

    for pitch in notes:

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

    midi_buffer = io.BytesIO()
    midi.write(midi_buffer)

    return midi_buffer.getvalue()


def create_wav(notes):

    midi = pretty_midi.PrettyMIDI()

    instrument = pretty_midi.Instrument(program=0)

    current_time = 0.0

    for pitch in notes:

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

    audio = midi.synthesize(fs=22050)

    audio = audio / (np.max(np.abs(audio)) + 1e-8)

    audio = (audio * 32767).astype(np.int16)

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as wav_file:

        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)

        wav_file.writeframes(audio.tobytes())

    return buffer.getvalue()


# Music Generation Interface

if st.button("🎹 Generate Music"):

    with st.spinner("AI is composing your music..."):

        try:

            notes = generate_music()

            midi_data = create_midi(notes)
            wav_data = create_wav(notes)

            st.session_state["midi"] = midi_data
            st.session_state["wav"] = wav_data

            st.success("Your AI music is ready!")

        except Exception as error:

            st.error(f"Music generation failed: {error}")


# Playback and Download

if "wav" in st.session_state:

    st.subheader("🎧 Your Generated Music")

    st.audio(
        st.session_state["wav"],
        format="audio/wav"
    )

    st.download_button(
        "⬇️ Download MIDI",
        data=st.session_state["midi"],
        file_name="AI_Composed_Music.mid",
        mime="audio/midi"
    )

    st.download_button(
        "⬇️ Download WAV",
        data=st.session_state["wav"],
        file_name="AI_Composed_Music.wav",
        mime="audio/wav"
    )

st.divider()

st.caption(
    "Developed by Veeralakshmi Prabhakaran | "
    "CodeAlpha Internship - Task 3"
)