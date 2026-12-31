# create train and dev for Coughvid + Compare data
import os
# from tqdm import tqdm
import pandas as pd

## Coughvid Data
COUGHID_DIR = '/groups/gac50538/Coughvid-Data/'
VidData = pd.read_csv(os.path.join(COUGHID_DIR,
                        'metadata_compiled.csv'), header=0)
# Filter data by using threshold of cough_detected >= 0.8
# VidData = VidData.loc[VidData['cough_detected'] >= 0.8][['uuid', 'status']]
VidData = VidData[VidData["status"].notna()]

# extract balanced data, the number of negative follows positive
extradata = VidData.loc[VidData['status']=='COVID-19']
notradata = VidData.loc[VidData['status']!='COVID-19'][:extradata.shape[0]]

VidData = pd.concat([extradata, notradata], ignore_index= True)
VidData['filename'] = COUGHID_DIR + 'wav/' + VidData['uuid'] + '.wav'
# filter out the data that is not exist 
VidData = VidData[[os.path.isfile(i) for i in VidData['filename']]]
# VidData['DIR'] = VidData['DIR'].apply(lambda x: x if os.path.isfile(x))

VidData['label'] = VidData['status']
# VidData.rename(columns={'uuid': 'ID', 'status': 'STATUS'}, inplace=True)
VidData = VidData[['filename', 'label']]
VidData = VidData.sample(frac=1).reset_index(drop=True)
VidData.head()

## read compare Data
CompData_train = pd.read_csv('../csv/train_c.csv')


## Create training data, 80% from total data
limiter = int(VidData.shape[0]*0.8)
VidData_train = VidData.iloc[:limiter]

train = pd.concat([VidData_train, CompData_train], ignore_index=True)

# standardize label to positive and negative
for index, row in train.iterrows():
    if row['label'] in ['COVID-19', 'positive_mild',
        'positive_moderate', 'positive']:
        train.loc[index, 'label'] = 'positive'
    else:
        train.loc[index, 'label'] = 'negative'

train.to_csv('../csv/train_cv.csv', index=False,
    header=['filename', 'label'])

## read compare validation data
CompData_dev =  pd.read_csv('../csv/dev_c.csv')

# validation data for Coughvid 0.8 to end :
VidData_dev = VidData.iloc[limiter:]

dev = pd.concat([VidData_dev, CompData_dev], ignore_index=True)
# print(dev['covid_status'])
for index, row in dev.iterrows():
    if row['label'] in ['COVID-19', 'positive_mild',
        'positive_moderate', 'positive']:
        dev.loc[index, 'label'] = 'positive'
    else:
        dev.loc[index, 'label'] = 'negative'

dev.to_csv('../csv/dev_cv.csv', index=False,
    header=['filename', 'label'])

