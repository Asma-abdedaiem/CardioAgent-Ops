import librosa
import numpy as np
import os
from glob import glob

TARGET_SR = 2000
TARGET_DURATION = 5.0   # seconds (you can change to 2.0 later)

def load_and_preprocess(wav_path):
    """Load wav, resample to 2000 Hz, pad/truncate to fixed length"""
    signal, sr = librosa.load(wav_path, sr=None)
    signal = librosa.resample(signal, orig_sr=sr, target_sr=TARGET_SR)
    
    target_length = int(TARGET_SR * TARGET_DURATION)
    
    if len(signal) > target_length:
        signal = signal[:target_length]
    else:
        signal = np.pad(signal, (0, target_length - len(signal)))
    
    return signal, TARGET_SR

def extract_mfcc(signal, sr, n_mfcc=13):
    """Extract MFCC features (mean + std)"""
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    return np.concatenate([mfcc_mean, mfcc_std])  # shape (26,)

def extract_mel(signal, sr, n_mels=64):
    """Extract Mel spectrogram (flattened for classic ML)"""
    mel = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db.flatten()[:1200]  # same as your TP3

def extract_mel_spectrogram(signal, sr, n_mels=64, max_len=128):
    """
    Returns a 2D Mel spectrogram ready for CNNs
    Shape: (1, n_mels, max_len)
    """
    mel = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=n_mels, hop_length=512)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Pad or truncate time dimension
    if mel_db.shape[1] > max_len:
        mel_db = mel_db[:, :max_len]
    else:
        pad_width = max_len - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode='constant')

    # Add channel dimension → (1, n_mels, time)
    return mel_db[np.newaxis, :, :].astype(np.float32)