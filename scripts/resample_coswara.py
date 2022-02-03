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
# join_by = pd.read_csv(COSWARA_DIR + 'combined_data.csv')
files = glob.glob(COSWARA_DIR+'Extracted_data/*/*/cough-*.wav')
files.sort()

for file in files:
    try:
        y, sr = librosa.load(file, sr=None)
        if len(y) / sr > 2.0:
            probab = classify_cough(y, sr, loaded_model, loaded_scaler)
            if probab > 0.8:
                y_re = librosa.resample(y, sr, 16000)
                loc = file[:-4] + '_cd16k.wav'
                wavfile.write(loc, 16000, y_re)
                print(f"Resampled {file} to {loc}")
    except:
        print(f"cannot resample {file}")
