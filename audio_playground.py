import librosa
import numpy as np
import math


window_size = 2048
hop_size = 512
hop_duration = hop_size / 44100  # will adjust dynamically for sample_rate later

# FFT & Peak Detection (fast fourier transform)
def fft_frequency(window, sample_rate):
    N = len(window)
    k = np.arange(0, N//2)
    freqs = (k * sample_rate) / N
    return freqs

def fft_magnitude(window):
    N = len(window)
    fft_result = np.fft.fft(window)
    mags = np.abs(fft_result[:N//2])
    return mags

def peak_detection(mags):
    peaks = []
    threshold = 0.5 * max(mags)
    for i in range(1, len(mags)-1):
        if mags[i] > mags[i-1] and mags[i] > mags[i+1] and mags[i] > threshold:
            peaks.append(i)
    return peaks

#Window Preprocessing
def preprocess_windows(signal, sample_rate, window_size, hop_size):
    all_windows = []
    for window_index in range(0, len(signal) - window_size + 1, hop_size):
        time_index = window_index / sample_rate
        window = signal[window_index: window_index + window_size]
        freqs = fft_frequency(window, sample_rate)
        mags = fft_magnitude(window)
        peaks = peak_detection(mags)
        all_windows.append((window_index, time_index, peaks, freqs))
    return all_windows

#Fingerprint
def cross_window_pairing(all_windows, target_zone=2):
    all_fingerprints = []
    for i, (window_index, time_index, peaks, freqs) in enumerate(all_windows):
        for j in range(1, target_zone + 1):
            if i + j < len(all_windows):
                next_peaks = all_windows[i+j][2]
                next_freqs = all_windows[i+j][3]
                next_time_index = all_windows[i+j][1]
                for p1 in peaks:
                    for p2 in next_peaks:
                        f1 = freqs[p1]
                        f2 = next_freqs[p2]
                        delta_t = next_time_index - time_index
                        time_of_fingerprint = time_index
                        all_fingerprints.append((f1, f2, delta_t, time_of_fingerprint))
    return all_fingerprints
#Hash Database 
def build_hash_db(all_fingerprints, song_id, freq_bin_size=20, delta_t_bin_size=hop_duration):
    hash_db = {}
    for f1, f2, delta_t, t in all_fingerprints:
        f1_bucket = math.floor(f1 / freq_bin_size)
        f2_bucket = math.floor(f2 / freq_bin_size)
        delta_t_bucket = math.floor(delta_t / delta_t_bin_size)
        hash_key = f"{f1_bucket}|{f2_bucket}|{delta_t_bucket}"
        if hash_key not in hash_db:
            hash_db[hash_key] = []
        hash_db[hash_key].append((song_id, t))
    return hash_db

def merge_hash_maps(global_db, song_hash_map):
    for hash_key, occurrences in song_hash_map.items():
        if hash_key in global_db:
            global_db[hash_key].extend(occurrences)
        else:
            global_db[hash_key] = occurrences.copy()

#Matching
def query_matching(audio_path, global_db, sample_rate=44100):
    # Load query
    signal, sr = librosa.load(audio_path, mono=True)
    global hop_duration
    hop_duration = hop_size / sr  # adjust delta_t_bin_size for this sample rate

    # Generate fingerprints
    all_windows = preprocess_windows(signal, sr, window_size, hop_size)
    all_fingerprints = cross_window_pairing(all_windows, target_zone=2)
    query_hash = build_hash_db(all_fingerprints, song_id=None, freq_bin_size=20, delta_t_bin_size=hop_duration)

    # Voting system
    votes = {}
    for hash_key, query_occurrences in query_hash.items():
        if hash_key in global_db:
            for song_id, song_time in global_db[hash_key]:
                for _, query_time in query_occurrences:
                    offset = round(song_time - query_time, 3)
                    votes_key = (song_id, offset)
                    votes[votes_key] = votes.get(votes_key, 0) + 1

    if not votes:
        return None

    # Find the song with the max votes
    best_match = max(votes, key=votes.get)
    best_song_id, best_offset = best_match
    print(f"Best match: Song ID {best_song_id}, Time offset {best_offset}s, Votes: {votes[best_match]}")
    return best_song_id


if __name__ == "__main__":
    # Build global database
    global_db = {}

    # Example: Add two songs to the database
    for song_id, file_path in enumerate(["song1.mp3", "song2.mp3"], start=1):
        signal, sr = librosa.load(file_path, mono=True)
        hop_duration = hop_size / sr
        all_windows = preprocess_windows(signal, sr, window_size, hop_size)
        all_fingerprints = cross_window_pairing(all_windows, target_zone=2)
        song_hash = build_hash_db(all_fingerprints, song_id=song_id)
        merge_hash_maps(global_db, song_hash)

    # Query a new audio file
    query_matching("testsong.mp3", global_db)
