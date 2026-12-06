import pretty_midi
from scipy.io.wavfile import write
import numpy as np
import os

# Load generated MIDI
midi_file = "generated_music/AI_Composed_Music.mid"

print("Loading AI generated music...")

if not os.path.exists(midi_file):
    print("MIDI file not found! Generate music first.")
    exit()

midi = pretty_midi.PrettyMIDI(midi_file)

# Convert MIDI into audio
print("Converting MIDI to audio...")

audio = midi.synthesize(fs=22050)

# Normalize audio
audio = audio / (np.max(np.abs(audio)) + 1e-8)

audio = (audio * 32767).astype(np.int16)

# Save WAV file
os.makedirs("generated_music", exist_ok=True)

output_file = "generated_music/AI_Composed_Music.wav"

write(output_file, 22050, audio)

print("\nAudio generated successfully!")
print("Saved at:", output_file)
print("Open the WAV file to listen to your AI music!")
