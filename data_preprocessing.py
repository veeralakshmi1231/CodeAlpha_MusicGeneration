import os
import pretty_midi
import json

DATASET_PATH = "dataset/maestro-v3.0.0"
OUTPUT_PATH = "processed_notes.json"

all_notes = []

# Collect MIDI files
midi_files = []

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.lower().endswith(".midi"):
            midi_files.append(os.path.join(root, file))

print("Total MIDI files found:", len(midi_files))

# Process MIDI files
for index, file_path in enumerate(midi_files, start=1):

    try:
        midi_data = pretty_midi.PrettyMIDI(file_path)

        for instrument in midi_data.instruments:
            for note in instrument.notes:

                all_notes.append({
                    "pitch": note.pitch,
                    "velocity": note.velocity,
                    "duration": round(note.end - note.start, 3)
                })

        print(
            f"Processed {index}/{len(midi_files)} files",
            flush=True
        )

    except Exception as e:
        print(f"Skipped: {file_path} - {e}")

# Save extracted notes
with open(OUTPUT_PATH, "w") as f:
    json.dump(all_notes, f)

print("\nPreprocessing completed!")
print("Total notes extracted:", len(all_notes))
print("Saved to:", OUTPUT_PATH)
