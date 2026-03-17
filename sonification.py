import numpy as np
import pandas as pd
import soundfile as sf
import argparse


def normalize(x):
    return x / (np.max(np.abs(x)) + 1e-9)


def apply_envelope(signal, sr):
    fade_len = int(0.01 * sr)
    env = np.ones(len(signal))
    env[:fade_len] = np.linspace(0, 1, fade_len)
    env[-fade_len:] = np.linspace(1, 0, fade_len)
    return signal * env


SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10]
}

def midi_to_freq(midi):
    return 440 * (2 ** ((midi - 69) / 12))


def map_to_scale(val, scale, base_midi=60, octaves=2):
    total_notes = len(scale) * octaves
    idx = int(val * (total_notes - 1))

    octave = idx // len(scale)
    note = scale[idx % len(scale)]

    midi = base_midi + note + (12 * octave)
    return midi_to_freq(midi)



def synth(freq, duration, sr):
    t = np.linspace(0, duration, int(sr * duration), False)

    signal = (
        0.6 * np.sin(2 * np.pi * freq * t) +
        0.3 * np.sin(2 * np.pi * freq * 2 * t) +
        0.1 * np.sin(2 * np.pi * freq * 3 * t)
    )

    return apply_envelope(signal, sr)



def create_drone(num_samples, sr, base_freq):
    t = np.linspace(0, num_samples / sr, num_samples, False)

    drone = (
        0.3 * np.sin(2 * np.pi * base_freq * t) +
        0.2 * np.sin(2 * np.pi * base_freq * 1.5 * t)
    )

    return drone


def sonify_music(data, sr, scale_name="minor", tempo=120):
    scale = SCALES[scale_name]

    data = np.array(data, dtype=float)
    data = np.log1p(data)

    norm = (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-9)

    beat_duration = 60 / tempo

    audio = []

    for val in norm:
        freq = map_to_scale(val, scale)
        note = synth(freq, beat_duration, sr)
        audio.append(note)

    melody = np.concatenate(audio)

    drone = create_drone(len(melody), sr, 110)

    mix = melody + (drone * 0.4)

    return normalize(mix)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--file", required=True)
    parser.add_argument("--column", required=True)

    parser.add_argument("--scale", default="minor")
    parser.add_argument("--tempo", type=int, default=120)

    parser.add_argument("--output", default="music.wav")

    args = parser.parse_args()

    df = pd.read_csv(args.file)

    if args.column not in df.columns:
        raise ValueError(f"Column '{args.column}' not found! Available: {list(df.columns)}")

    data = df[args.column].dropna().values

    sr = 44100

    audio = sonify_music(
        data,
        sr=sr,
        scale_name=args.scale,
        tempo=args.tempo
    )

    sf.write(args.output, audio, sr)

    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
