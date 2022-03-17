import os
# from tqdm import tqdm
import pandas as pd

## Coughvid Data
COUGHID_DIR = '/groups/gac50538/Coughvid-Data/'
VidData = pd.read_csv(os.path.join(COUGHID_DIR,
                        'metadata_compiled.csv'), header=0)
# Filter data by using threshold of cough_detected >= 0.8
VidData = VidData.loc[VidData['cough_detected'] >= 0.8][['uuid', 'status']]
VidData.dropna(inplace=True)

# extract balanced data, the number of negative follow positive
extradata = VidData.loc[VidData['status']=='COVID-19']
notradata = VidData.loc[VidData['status']!='COVID-19'][0:extradata.shape[0]]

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

## Compare Data
CompData_train = pd.read_csv('../csv/train_dataset_ccs_cd.csv')


## Create training data
# Coughvid = 0:-288
# Compare =  All
VidData_train = VidData.iloc[0:-288]

train = pd.concat([VidData_train, CompData_train])

# standardize label to positive and negative
for index, row in train.iterrows():
    if row['label'] in ['COVID-19', 'positive_mild',
        'positive_moderate', 'positive']:
        train.loc[index, 'label'] = 'positive'
    else:
        train.loc[index, 'label'] = 'negative'

train.to_csv('../csv/train_dataset_cc_cd.csv', index=False,
    header=['filename', 'label'])

## Create validation data
CompData_dev =  pd.read_csv('../csv/dev_dataset_ccs_cd.csv')

# validation data for Coughvid = 288:
VidData_dev = VidData.iloc[-288:]

dev = pd.concat([VidData_dev, CompData_dev])
# print(dev['covid_status'])
for index, row in dev.iterrows():
    if row['label'] in ['COVID-19', 'positive_mild',
        'positive_moderate', 'positive']:
        dev.loc[index, 'label'] = 'positive'
    else:
        dev.loc[index, 'label'] = 'negative'

dev.to_csv('../csv/dev_dataset_cc_cd.csv', index=False,
    header=['filename', 'label'])

## Create test data
## Use test data from ComParE2021
# df_test = pd.read_csv(
#     '/groups/gac50538/ComParE2021_CCS/lab/metaData_CCS_test.csv')
# df_list = []
# for index, row in tqdm(df_test.iterrows()):
#     temp = pd.DataFrame(columns=['ID','STATUS','DIR','DataSet'])
#     temp['ID'] = [row['Uid']]
#     temp['STATUS'] = [row['label']]
#     fn = row['filename']
#     temp['DIR'] = [os.path.join(compare,fn)]
#     temp['DataSet'] = ['compare']
#     df_list.append(temp)

# CompData_test = pd.concat(df_list)
# CompData_test = CompData_test.sample(frac=1).reset_index(drop=True)

# CompData_test.to_csv('../csv/test_dataset.csv', index=False,
#     columns=['DIR', 'STATUS'], header=['filename', 'label'])
