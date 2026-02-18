# Shazam-Style Audio Fingerprinting (Python)

A simplified implementation of an audio fingerprinting and matching system inspired by Shazam.  
This project identifies a song from a short audio clip using FFT-based peak detection, fingerprint hashing, and time-offset voting.

## Features
- FFT-based frequency analysis
- Peak detection in the frequency domain
- Fingerprint generation using frequency pairs + time deltas
- Hash-based database for fast lookup
- Time-offset voting system for matching short clips to full songs

##  How It Works
1. Split audio into overlapping windows  
2. Apply FFT to extract frequency magnitudes  
3. Detect spectral peaks  
4. Pair peaks across nearby time windows to create fingerprints  
5. Hash fingerprints into a database  
6. Query short clips and match using time-offset voting

## Tech Stack
- Python
- NumPy
- Librosa

## 🎧 Audio Data

Due to copyright restrictions, audio files are not included in this repository.

To test the system:
1. Add a few short audio clips (5–15 seconds) to the data folder
2. Rename them as:
   - `song1.mp3`
   - `song2.mp3`
3. Update `main.py` if needed to match your filenames
