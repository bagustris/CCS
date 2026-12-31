import os
# import argparse
from tqdm import tqdm
import pandas as pd
# import numpy as np
import glob


## COSWARA Data
df_list = []
COSWARA_DIR = '/groups/gac50538/Coswara-Data/'
join_by = pd.read_csv(COSWARA_DIR + 'combined_data.csv')

for path in tqdm(glob.glob(COSWARA_DIR+'Extracted_data/*/*/cough-*_cd16k.wav')):
    temp = pd.DataFrame(columns=['filename'])
    temp['id'] = [path.split('/')[-2]]
    temp['filename'] = [path]
    temp = pd.merge(left=temp, right=join_by, on='id', how='inner')
    temp['label'] = temp['covid_status']
    temp = temp[['filename', 'label']]
    df_list.append(temp)

CosData = pd.concat(df_list)
# only select positive samples
CosData = CosData[CosData['label'].isin(['positive_mild', 'positive_moderate', 'positive_asymp'])]
CosData = CosData.sample(frac=1).reset_index(drop=True)
CosData.head() # total 588

## Coughvid Data
COUGHID_DIR = '/groups/gac50538/Coughvid-Data/'
VidData = pd.read_csv(os.path.join(COUGHID_DIR,
                        'metadata_compiled.csv'), header=0)
# Filter data by using threshold of cough_detected >= 0.8
VidData = VidData.loc[VidData['cough_detected'] >= 0.8][['uuid', 'status']]
VidData.dropna(inplace=True)

# only select positive samples
VidData = VidData.loc[VidData['status']=='COVID-19']

# VidData = pd.concat([extradata, notradata], ignore_index= True)
VidData['filename'] = COUGHID_DIR + 'wav/' + VidData['uuid'] + '.wav'
# filter out the data that is not exist 
VidData = VidData[[os.path.isfile(i) for i in VidData['filename']]]

# VidData['DataSet'] = 'coughvid'
VidData.rename(columns={'uuid': 'id', 'status': 'label'}, inplace=True)
VidData = VidData[['filename', 'label']]
VidData = VidData.sample(frac=1).reset_index(drop=True)
VidData.head() # 547

## Compare Data
compare = '/groups/gac50538/ComParE2021_CCS/wav'
df_train = pd.read_csv(
    '/groups/gac50538/ComParE2021_CCS/lab/metaData_CCS_train.csv')
CompData_train = pd.DataFrame(columns=['filename', 'label'])
CompData_train['filename'] = compare + '/' + df_train['filename']
CompData_train['label'] = df_train['label']
CompData_train = CompData_train.sample(frac=1).reset_index(drop=True)
# CompData.to_csv('../csv/Compare_dataset.csv', index=False)
# CompData.head()

## Create training data (20% except for compare)
CosData_train = CosData.iloc[0:-117]
VidData_train = VidData.iloc[0:-109]

train = pd.concat([CosData_train, VidData_train, CompData_train], ignore_index=True)
# print(train['covid_status'])
for index, row in train.iterrows():
    if row['label'] in ['COVID-19', 'positive_mild',
        'positive_moderate', 'positive_asymp', 'positive']:
        train.loc[index, 'label'] = 'positive'
    else:
        train.loc[index, 'label'] = 'negative'

train.to_csv('../csv/train_dataset_pos.csv',
             index=False,
             columns=['filename', 'label'],
             header=['filename', 'label'])

## Create validation data
df_dev = pd.read_csv(
    '/groups/gac50538/ComParE2021_CCS/lab/metaData_CCS_dev.csv')
CompData_dev = pd.DataFrame(columns=['filename', 'label'])
CompData_dev['filename'] = compare + '/' + df_dev['filename']
CompData_dev['label'] = df_dev['label']
CompData_dev = CompData_dev.sample(frac=1).reset_index(drop=True)
# CompData.to_csv('../csv/Compare_dataset.csv', index=False)
# CompData.head()

# Create training data (20% except for compare)
CosData_dev = CosData.iloc[-117:]
VidData_dev = VidData.iloc[-109:]

dev = pd.concat([CosData_dev, VidData_dev, CompData_dev], ignore_index=True)
# print(dev['covid_status'])
for index, row in dev.iterrows():
    if row['label'] in ['COVID-19', 'positive_mild',
                        'positive_moderate', 'positive_asymp', 'positive']:
        dev.loc[index, 'label'] = 'positive'
    else:
        dev.loc[index, 'label'] = 'negative'

dev.to_csv('../csv/devel_dataset_pos.csv', index=False,
           columns=['filename', 'label'], header=['filename', 'label'])

## Create test data
df_test = pd.read_csv(
    '/groups/gac50538/ComParE2021_CCS/lab/metaData_CCS_test.csv')
CompData_test = pd.DataFrame(columns=['filename', 'label'])
CompData_test['filename'] = compare + '/' + df_test['filename']
CompData_test['label'] = df_test['label']
CompData_test = CompData_test.sample(frac=1).reset_index(drop=True)

CompData_test.to_csv('../csv/test_dataset.csv',
                     index=False,
                     columns=['filename', 'label'],
                     header=['filename', 'label'])
