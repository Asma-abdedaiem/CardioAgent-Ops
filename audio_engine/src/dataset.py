import os
import numpy as np
from glob import glob
from sklearn.model_selection import train_test_split
from preprocessing import load_and_preprocess, extract_mfcc, extract_mel_spectrogram

def load_dataset(data_folder, feature_type="mfcc", max_files=None):
    """
    feature_type:
        - "mfcc"  → 1D features (for DecisionTree, SVM)
        - "mel"   → 2D Mel spectrogram (for CNNs)
    """
    X, y = [], []

    for label, class_name in enumerate(["normal", "abnormal"]):
        files = glob(os.path.join(data_folder, class_name, "*.wav"))
        if max_files:
            files = files[:max_files]

        for f in files:
            try:
                signal, sr = load_and_preprocess(f)

                if feature_type == "mfcc":
                    feat = extract_mfcc(signal, sr)
                elif feature_type == "mel":
                    feat = extract_mel_spectrogram(signal, sr)
                else:
                    raise ValueError("feature_type must be 'mfcc' or 'mel'")

                X.append(feat)
                y.append(label)
            except Exception as e:
                print(f"Error on {f}: {e}")

    return np.array(X), np.array(y)