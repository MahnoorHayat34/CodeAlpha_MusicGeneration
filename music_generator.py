"""
CodeAlpha - Artificial Intelligence Internship
Task 3: Music Generation with AI

This app trains a small LSTM language model over musical note/chord
sequences (extracted from MIDI files with music21) and then samples from
that model to generate new, original melodies which are exported as a
downloadable MIDI file.

Unique additions on top of the base requirement:
    - A built-in demo corpus is generated procedurally so the app works
      immediately without requiring the user to source a MIDI dataset,
      while still allowing the user to upload their own MIDI files to
      train on a real dataset instead.
    - A temperature control lets the user trade off predictability versus
      creativity in the generated melody.
    - The generated sequence is visualised as a simple piano-roll chart
      before it is exported, so the user can inspect the result.

Run with:
    streamlit run app.py

Note: training a deep model on real MIDI corpora can take a long time on
a CPU. This app deliberately keeps the model small and epoch counts low
by default so a full train-and-generate cycle finishes in a reasonable
time for a demo; increase the settings for higher quality output.
"""

import glob
import io
import os
import random
import tempfile

import numpy as np
import streamlit as st
from music21 import chord, converter, instrument, note, stream

st.set_page_config(page_title="Music Generation with AI", page_icon=None, layout="wide")

st.markdown(
    """
    <style>
    .block-container { max-width: 1000px; padding-top: 2rem; }
    h1 { font-weight: 600; color: #1a1a2e; }
    .subtitle { color: #555; font-size: 0.95rem; margin-bottom: 1.4rem; }
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Music Generation with AI")
st.markdown(
    '<div class="subtitle">Train a small LSTM model on note sequences and '
    "generate a new original melody, downloadable as a MIDI file.</div>",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# Step 1: Build a training corpus of note/chord tokens
# ----------------------------------------------------------------------
def generate_demo_corpus(num_phrases: int = 40, phrase_len: int = 32) -> list:
    """
    Procedurally generates a set of short melodic phrases so the app has
    something to train on even without a user-supplied MIDI dataset.
    Notes are drawn from a small set of scales to keep the demo corpus
    musically coherent rather than random noise.
    """
    scales = {
        "C_major": ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"],
        "A_minor": ["A3", "B3", "C4", "D4", "E4", "F4", "G4", "A4"],
        "G_major": ["G3", "A3", "B3", "C4", "D4", "E4", "F#4", "G4"],
    }
    durations = ["0.25", "0.5", "1.0"]
    corpus_tokens = []
    rng = random.Random(42)
    for _ in range(num_phrases):
        scale = rng.choice(list(scales.values()))
        phrase = []
        for _ in range(phrase_len):
            if rng.random() < 0.18:
                # occasional chord for harmonic interest
                triad = rng.sample(scale, k=3)
                token = "chord:" + ".".join(sorted(triad)) + ":" + rng.choice(durations)
            else:
                token = "note:" + rng.choice(scale) + ":" + rng.choice(durations)
            phrase.append(token)
        corpus_tokens.extend(phrase)
    return corpus_tokens


def extract_tokens_from_midi(file_path: str) -> list:
    """Extracts note/chord/duration tokens from a MIDI file using music21."""
    midi = converter.parse(file_path)
    parts = instrument.partitionByInstrument(midi)
    notes_stream = parts.parts[0].recurse() if parts else midi.flat.notes

    tokens = []
    for element in notes_stream:
        if isinstance(element, note.Note):
            tokens.append(f"note:{element.pitch}:{element.quarterLength}")
        elif isinstance(element, chord.Chord):
            pitches = ".".join(str(p) for p in element.pitches)
            tokens.append(f"chord:{pitches}:{element.quarterLength}")
    return tokens


# ----------------------------------------------------------------------
# Step 2: Sequence preparation
# ----------------------------------------------------------------------
def build_sequences(tokens: list, seq_length: int):
    vocab = sorted(set(tokens))
    token_to_idx = {t: i for i, t in enumerate(vocab)}
    idx_to_token = {i: t for t, i in token_to_idx.items()}

    encoded = [token_to_idx[t] for t in tokens]
    X, y = [], []
    for i in range(len(encoded) - seq_length):
        X.append(encoded[i:i + seq_length])
        y.append(encoded[i + seq_length])

    return np.array(X), np.array(y), token_to_idx, idx_to_token, vocab


# ----------------------------------------------------------------------
# Step 3: Model
# ----------------------------------------------------------------------
def build_model(vocab_size: int, seq_length: int):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=32, input_length=seq_length),
        LSTM(128, return_sequences=True),
        Dropout(0.2),
        LSTM(128),
        Dense(128, activation="relu"),
        Dense(vocab_size, activation="softmax"),
    ])
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def sample_with_temperature(probabilities: np.ndarray, temperature: float) -> int:
    probabilities = np.asarray(probabilities).astype("float64")
    probabilities = np.log(probabilities + 1e-9) / max(temperature, 1e-3)
    exp_probs = np.exp(probabilities)
    probabilities = exp_probs / np.sum(exp_probs)
    return int(np.random.choice(len(probabilities), p=probabilities))


def generate_sequence(model, seed, idx_to_token, vocab_size, seq_length, length, temperature):
    generated = list(seed)
    for _ in range(length):
        input_seq = np.array(generated[-seq_length:]).reshape(1, seq_length)
        preds = model.predict(input_seq, verbose=0)[0]
        next_idx = sample_with_temperature(preds, temperature)
        generated.append(next_idx)
    return [idx_to_token[i] for i in generated[seq_length:]]


def tokens_to_midi_stream(tokens: list) -> stream.Stream:
    output_stream = stream.Stream()
    for token in tokens:
        try:
            kind, pitch_data, dur = token.split(":")
            duration = float(dur)
            if kind == "note":
                n = note.Note(pitch_data)
                n.quarterLength = duration
                output_stream.append(n)
            else:
                pitches = pitch_data.split(".")
                c = chord.Chord(pitches)
                c.quarterLength = duration
                output_stream.append(c)
        except Exception:
            continue
    return output_stream


# ----------------------------------------------------------------------
# UI - training data source
# ----------------------------------------------------------------------
st.subheader("1. Training data")
data_source = st.radio(
    "Choose a data source",
    options=["Use built-in demo corpus", "Upload MIDI files"],
    horizontal=True,
)

tokens = []
if data_source == "Upload MIDI files":
    midi_files = st.file_uploader(
        "Upload one or more .mid / .midi files", type=["mid", "midi"], accept_multiple_files=True
    )
    if midi_files:
        with st.spinner("Extracting notes from uploaded MIDI files..."):
            tmp_dir = tempfile.mkdtemp()
            for f in midi_files:
                tmp_path = os.path.join(tmp_dir, f.name)
                with open(tmp_path, "wb") as out:
                    out.write(f.read())
            for path in glob.glob(os.path.join(tmp_dir, "*")):
                try:
                    tokens.extend(extract_tokens_from_midi(path))
                except Exception as exc:
                    st.warning(f"Could not parse {os.path.basename(path)}: {exc}")
        st.success(f"Extracted {len(tokens)} note/chord events from {len(midi_files)} file(s).")
else:
    tokens = generate_demo_corpus()
    st.info(f"Using the built-in demo corpus ({len(tokens)} note/chord events across three scales).")

st.subheader("2. Model settings")
c1, c2, c3 = st.columns(3)
with c1:
    seq_length = st.slider("Sequence length", 8, 40, 16)
with c2:
    epochs = st.slider("Training epochs", 5, 100, 30)
with c3:
    batch_size = st.select_slider("Batch size", options=[16, 32, 64], value=32)

train_clicked = st.button("Train model", type="primary", disabled=(len(tokens) < seq_length + 5))
if len(tokens) < seq_length + 5:
    st.caption("Not enough tokens yet to train with this sequence length.")

if train_clicked:
    X, y, token_to_idx, idx_to_token, vocab = build_sequences(tokens, seq_length)
    st.session_state.music_vocab = vocab
    st.session_state.music_token_to_idx = token_to_idx
    st.session_state.music_idx_to_token = idx_to_token
    st.session_state.music_seq_length = seq_length
    st.session_state.music_X = X

    with st.spinner(f"Training LSTM on {len(X)} sequences for {epochs} epochs..."):
        model = build_model(len(vocab), seq_length)
        history = model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=0)
    st.session_state.music_model = model
    st.success(f"Training complete. Final loss: {history.history['loss'][-1]:.4f}")

# ----------------------------------------------------------------------
# UI - generation
# ----------------------------------------------------------------------
st.subheader("3. Generate music")

if "music_model" not in st.session_state:
    st.caption("Train a model above before generating music.")
else:
    gc1, gc2 = st.columns(2)
    with gc1:
        gen_length = st.slider("Number of notes to generate", 16, 200, 64)
    with gc2:
        temperature = st.slider("Creativity (temperature)", 0.2, 1.5, 0.8, step=0.05)

    if st.button("Generate melody", type="primary"):
        X = st.session_state.music_X
        seq_length = st.session_state.music_seq_length
        idx_to_token = st.session_state.music_idx_to_token
        vocab = st.session_state.music_vocab
        model = st.session_state.music_model

        seed_idx = np.random.randint(0, len(X))
        seed = list(X[seed_idx])

        with st.spinner("Generating new sequence..."):
            generated_tokens = generate_sequence(
                model, seed, idx_to_token, len(vocab), seq_length, gen_length, temperature
            )

        midi_stream = tokens_to_midi_stream(generated_tokens)
        tmp_midi_path = os.path.join(tempfile.gettempdir(), "generated_melody.mid")
        midi_stream.write("midi", fp=tmp_midi_path)
        with open(tmp_midi_path, "rb") as midi_file:
            midi_bytes = midi_file.read()

        st.success("New melody generated.")
        st.download_button(
            "Download generated MIDI (.mid)",
            data=midi_bytes,
            file_name="generated_melody.mid",
            mime="audio/midi",
        )

        # Simple piano-roll style visualisation
        pitches, positions = [], []
        for i, token in enumerate(generated_tokens):
            try:
                kind, pitch_data, _ = token.split(":")
                if kind == "note":
                    p = note.Note(pitch_data).pitch.midi
                    pitches.append(p)
                    positions.append(i)
                else:
                    for pn in pitch_data.split("."):
                        pitches.append(note.Note(pn).pitch.midi)
                        positions.append(i)
            except Exception:
                continue

        if pitches:
            chart_data = {"position": positions, "pitch (MIDI number)": pitches}
            st.scatter_chart(chart_data, x="position", y="pitch (MIDI number)")
