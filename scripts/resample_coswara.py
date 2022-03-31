# only works with xgboost version 0.9
import glob
import librosa
from scipy.io import wavfile
import os
import sys
import pickle
sys.path.append(os.path.abspath('../../detect-cough/src'))
from feature_class import features
from DSP import classify_cough


loaded_model = pickle.load(
    open('../../detect-cough/models/cough_classifier', 'rb'))
loaded_scaler = pickle.load(
    open('../../detect-cough/models/cough_classification_scaler', 'rb'))

COSWARA_DIR = '/groups/gac50538/Coswara-Data/'
files = glob.glob(COSWARA_DIR+'Extracted_data/*/*/cough-*.wav')
files.sort()

for file in files:
    try:
        y, sr = librosa.load(file, sr=None)
        # filter out the data which less than 1 second (time to start, cough, stop)
        if len(y) / sr > 1.0:
            probab = classify_cough(y, sr, loaded_model, loaded_scaler)
            # use audio file with probability of cough greater than 0.8
            if probab > 0.8:
                # normalize the audio file
                y_norm = librosa.util.normalize(y)
                # resample to 16000 Hz
                if sr != 16000:
                    y_re = librosa.resample(y_norm, orig_sr=sr, target_sr=16000)
                # save the audio file additional strings `_cd16k`
                loc = file[:-4] + '_cd16k.wav'
                wavfile.write(loc, 16000, y_re)
                print(f"Resampled {file} to {loc}")
    except FileNotFoundError:
        print(f"cannot resample {file}")
