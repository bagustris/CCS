# script to create training files for CCS + Coswara dataset

import os
import argparse
from tqdm import tqdm
import pandas as pd
import numpy as np
import glob


## COSWARA Data
df_list = []
names   = ['ID','STATUS','DIR','DataSet']
COSWARA_DIR = '/groups/gac50538/Coswara-Data/'
join_by = pd.read_csv(COSWARA_DIR + 'combined_data.csv')

for path in tqdm(glob.glob(COSWARA_DIR+'Extracted_data/*/*/cough-*_cd16k.wav')):
    temp = pd.DataFrame(columns=['id', 'filename'])
    temp['id'] = [path.split('/')[-2]]
    temp['filename'] = [path]
    temp = pd.merge(left=temp, right=join_by, on='id', how='inner')
    temp = temp[['id', 'covid_status', 'filename']]
    df_list.append(temp.rename(columns={'id':'ID',
        'covid_status':'label', 'DIR':'filename'}))

CosData = pd.concat(df_list)
CosData = CosData[["filename", "label"]]
CosData = CosData.sample(frac=1).reset_index(drop=True)
CosData.head()


## Compare Data
CompData_train = pd.read_csv('../csv/train_c_cd.csv')

## Create training data, 80% from total data
limiter = int(CosData.shape[0]*0.8)
CosData_train = CosData.iloc[0:limiter]

train = pd.concat([CosData_train, CompData_train], ignore_index=True)

# standardize label to positive and negative
for index, row in train.iterrows():
    if row['label'] in ['COVID-19', 'positive_mild',
        'positive_moderate', 'positive']:
        train.loc[index, 'label'] = 'positive'
    else:
        train.loc[index, 'label'] = 'negative'

train.to_csv('../csv/train_cw_cd.csv', index=False,
    header=['filename', 'label'])

## Create validation data
CompData_dev =  pd.read_csv('../csv/dev_c_cd.csv')

# validation data for Coughvid = 288:
CosData_dev = CosData.iloc[limiter:]

dev = pd.concat([CosData_dev, CompData_dev], ignore_index=True)
# print(dev['covid_status'])
for index, row in dev.iterrows():
    if row['label'] in ['COVID-19', 'positive_mild',
        'positive_moderate', 'positive']:
        dev.loc[index, 'label'] = 'positive'
    else:
        dev.loc[index, 'label'] = 'negative'

dev.to_csv('../csv/dev_cw_cd.csv', index=False,
    header=['filename', 'label'])
