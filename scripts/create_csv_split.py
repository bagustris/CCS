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

for path in tqdm(glob.glob(COSWARA_DIR+'Extracted_data/*/*/cough-*_16k.wav')):
    temp = pd.DataFrame(columns=['id', 'DIR'])
    temp['id'] = [path.split('/')[-2]]
    temp['DIR'] = [path]
    temp = pd.merge(left=temp, right=join_by, on='id', how='inner')
    temp = temp[['id', 'covid_status', 'DIR']]
    df_list.append(temp.rename(columns={'id':'ID',
        'covid_status':'STATUS', 'DIR':'DIR'}))

CosData = pd.concat(df_list)
CosData['DataSet'] = 'coswara'
CosData = CosData.sample(frac=1).reset_index(drop=True)
CosData.head()

## Coughvid Data
COUGHID_DIR = '/groups/gac50538/Coughvid-Data/'
VidData = pd.read_csv(os.path.join(COUGHID_DIR,
                        'metadata_compiled.csv'), header=0)
# Filter data by using threshold of cough_detected >= 0.8
VidData = VidData.loc[VidData['cough_detected'] >= 0.8][['uuid', 'status']]
VidData.dropna(inplace=True)

extradata = VidData.loc[VidData['status']=='COVID-19']
notradata = VidData.loc[VidData['status']!='COVID-19'][0:extradata.shape[0]]

VidData = pd.concat([extradata, notradata], ignore_index= True)
VidData['DIR'] = COUGHID_DIR + 'wav/' + VidData['uuid'] + '.wav'
# filter out the data that is not exist 
VidData = VidData[[os.path.isfile(i) for i in VidData['DIR']]]
# VidData['DIR'] = VidData['DIR'].apply(lambda x: x if os.path.isfile(x))

VidData['DataSet'] = 'coughvid'
VidData.rename(columns={'uuid': 'ID', 'status': 'STATUS'}, inplace=True)
VidData = VidData.sample(frac=1).reset_index(drop=True)
VidData.head()

## Compare Data
compare = '/groups/gac50538/ComParE2021_CCS/wav'
df_train = pd.read_csv(
    '/groups/gac50538/ComParE2021_CCS/lab/metaData_CCS_train.csv')
df_list = []
for index, row in tqdm(df_train.iterrows()):
    temp = pd.DataFrame(columns=['ID','STATUS','DIR','DataSet'])
    temp['ID'] = [row['Uid']]
    temp['STATUS'] = [row['label']]
    fn = row['filename']
    temp['DIR'] = [os.path.join(compare,fn)]
    temp['DataSet'] = ['compare']
    df_list.append(temp)

CompData_train = pd.concat(df_list)
CompData_train = CompData_train.sample(frac=1).reset_index(drop=True)
# CompData.to_csv('../csv/Compare_dataset.csv', index=False)
# CompData.head()

## Create training data
# Coswara = 0:-950
# Coughvid = 0:-288
# Compare =  All
CosData_train = CosData.iloc[0:-950]
VidData_train = VidData.iloc[0:-288]

train = pd.concat([CosData_train, VidData_train, CompData_train])
# print(train['covid_status'])
for index, row in train.iterrows():
    if row['STATUS'] in ['COVID-19', 'positive_mild',
        'positive_moderate', 'positive']:
        train.loc[index, 'STATUS'] = 'positive'
    else:
        train.loc[index, 'STATUS'] = 'negative'

train.to_csv('../csv/train_dataset.csv', index=False,
    columns=['DIR', 'STATUS'], header=['filename', 'label'])

## Create validation data
df_dev = pd.read_csv(
    '/groups/gac50538/ComParE2021_CCS/lab/metaData_CCS_dev.csv')
df_list = []
for index, row in tqdm(df_dev.iterrows()):
    temp = pd.DataFrame(columns=['ID','STATUS','DIR','DataSet'])
    temp['ID'] = [row['Uid']]
    temp['STATUS'] = [row['label']]
    fn = row['filename']
    temp['DIR'] = [os.path.join(compare,fn)]
    temp['DataSet'] = ['compare']
    df_list.append(temp)

CompData_dev = pd.concat(df_list)
CompData_dev = CompData_dev.sample(frac=1).reset_index(drop=True)

CosData_dev = CosData.iloc[0:-950]
VidData_dev = VidData.iloc[0:-288]

dev = pd.concat([CosData_dev, VidData_dev, CompData_dev])
# print(dev['covid_status'])
for index, row in dev.iterrows():
    if row['STATUS'] in ['COVID-19', 'positive_mild',
        'positive_moderate', 'positive']:
        dev.loc[index, 'STATUS'] = 'positive'
    else:
        dev.loc[index, 'STATUS'] = 'negative'

dev.to_csv('../csv/devel_dataset.csv', index=False,
    columns=['DIR', 'STATUS'], header=['filename', 'label'])

## Create test data
df_test = pd.read_csv(
    '/groups/gac50538/ComParE2021_CCS/lab/metaData_CCS_test.csv')
df_list = []
for index, row in tqdm(df_test.iterrows()):
    temp = pd.DataFrame(columns=['ID','STATUS','DIR','DataSet'])
    temp['ID'] = [row['Uid']]
    temp['STATUS'] = [row['label']]
    fn = row['filename']
    temp['DIR'] = [os.path.join(compare,fn)]
    temp['DataSet'] = ['compare']
    df_list.append(temp)

CompData_test = pd.concat(df_list)
CompData_test = CompData_test.sample(frac=1).reset_index(drop=True)

CompData_test.to_csv('../csv/test_dataset.csv', index=False,
    columns=['DIR', 'STATUS'], header=['filename', 'label'])
