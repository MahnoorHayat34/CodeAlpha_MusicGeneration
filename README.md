# CodeAlpha_MusicGeneration

Task 3 of the CodeAlpha Artificial Intelligence Internship: Music
Generation with AI, built with Python, music21, TensorFlow/Keras and
Streamlit.

## Features
- Trains an LSTM model over note/chord token sequences
- Works immediately with a built-in procedurally generated demo corpus
- You can instead upload your own .mid / .midi files to train on real music
- Adjustable sequence length, epochs, batch size
- Temperature control for how "creative" the generated melody is
- Piano-roll style visualisation of the generated sequence
- Download the generated melody as a .mid file

## How to run in PyCharm

1. Open this folder (`CodeAlpha_MusicGeneration`) in PyCharm.
2. Use Python 3.9, 3.10 or 3.11 (TensorFlow does not support every Python
   version, check compatibility if `pip install` fails).
3. In the PyCharm Terminal:

   ```
   pip install -r requirements.txt
   ```

4. Run the app:

   ```
   streamlit run music_generator.py
   ```

5. In the app: choose "Use built-in demo corpus" to try it immediately,
   or choose "Upload MIDI files" if you have your own dataset (for
   example a folder of classical piano MIDI files). Click "Train model",
   wait for training to finish, then click "Generate melody".

Training happens on CPU by default and is deliberately kept small
(few LSTM units, low epoch counts) so a demo run finishes in a few
minutes. Increase epochs / sequence length for better musical quality
if you have more time or a GPU.

## Uploading to GitHub

```
git init
git add .
git commit -m "Music Generation with AI - CodeAlpha AI Internship Task 3"
git branch -M main
git remote add origin https://github.com/<your-username>/CodeAlpha_MusicGeneration.git
git push -u origin main
```

## Submission checklist
- [ ] Share your internship status on LinkedIn and tag @CodeAlpha
- [ ] Record a short video explaining this project
- [ ] Post the video on LinkedIn with the GitHub repo link
- [ ] Submit the task using the Submission Form shared in your WhatsApp group
