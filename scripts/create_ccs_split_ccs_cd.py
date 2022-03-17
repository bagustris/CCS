#!/usr/bin/env python3
# usage: ./detect_ccs.py /data/ComParE2021_CCS/
# only works with xgboost version 0.9
import glob
import librosa
import os
import sys
import pickle
sys.path.append(os.path.abspath('../../detect-cough/src'))
from DSP import classify_cough
import pandas as pd

# load pre-trained cough detector, only works with xgboost version 0.9
loaded_model = pickle.load(
    open('../../detect-cough/models/cough_classifier', 'rb'))
loaded_scaler = pickle.load(
    open('../../detect-cough/models/cough_classification_scaler', 'rb'))


def main(CCS_DIR):
    """ read wav, detect cough probability, create new csv """
    df = pd.read_csv(os.path.join(CCS_DIR, 'lab', 'metaData_CCS.csv'))
    files = glob.glob(CCS_DIR+'wav/*.wav')
    files.sort()

    train = []
    dev = []
    test = []

    for file in files:
        y, sr = librosa.load(file, sr=None)
        probab = classify_cough(y, sr, loaded_model, loaded_scaler)
        # use audio file with probability of cough greater than 0.8
        if probab > 0.8:
        # normalize the audio file
            temp = pd.DataFrame(columns=['filename', 'label'])
            temp['filename'] = [file]
            temp['label'] = df.loc[df["filename"] == os.path.basename(file)]["label"].item()
            if os.path.basename(file).startswith('train'):
                train.append(temp)
            if os.path.basename(file).startswith('devel'):
                dev.append(temp)
            if os.path.basename(file).startswith('test'):
                test.append(temp)

    df_train = pd.concat(train)
    df_dev = pd.concat(dev)
    df_test = pd.concat(test)

    df_train.to_csv('../csv/train_dataset_ccs_cd.csv', index=False, 
                    header=['filename', 'label'])
    df_dev.to_csv('../csv/dev_dataset_ccs_cd.csv', index=False,
                  header=['filename', 'label'])
    df_test.to_csv('../csv/test_dataset_ccs_cd.csv', index=False,
                   header=['filename', 'label'])


if __name__ == '__main__':
    main(sys.argv[1])
