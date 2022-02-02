import glob
import pandas as pd
import librosa as lb
from scipy.io.wavfile import write 
import os

COSWARA_DIR = '/groups/gac50538/Coswara-Data/'
# join_by = pd.read_csv(COSWARA_DIR + 'combined_data.csv')
files = glob.glob(COSWARA_DIR+'Extracted_data/*/*/cough-*.wav')
files.sort()

for paths in files:
    try:
        y, sr = lb.load(paths, sr=None)
        y_re = lb.resample(y, sr, 16000)
        loc = paths[:-4] + '_16k.wav'
        write(loc, 16000, y_re)
        print(f"Resampled {paths} to {loc}")
    except:
        print(f"cannot resample {paths}")
