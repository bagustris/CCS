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

for path in tqdm(glob.glob(COSWARA_DIR+'Extracted_data/*/*/cough-*.wav')):
    temp = pd.DataFrame(columns=['id', 'DIR'])
    temp['id'] = [path.split('/')[-2]]
    temp['DIR'] = [path]
    temp = pd.merge(left=temp, right=join_by, on='id', how='inner')
    temp = temp[['id', 'covid_status', 'DIR']]
    # if temp['covid_status'] in ['COVID-19', 'positive_mild',
    #     'positive_moderate', 'positive']:
    #     temp['covid_status'] = 'positive'
    # else:
    #     temp['covid_status'] = 'negative'
    df_list.append(temp.rename(columns={'id':'ID',
        'covid_status':'STATUS', 'DIR':'DIR'}))

CosData = pd.concat(df_list)
CosData['DataSet'] = 'coswara'
CosData = CosData.sample(frac=1).reset_index(drop=True)
CosData.to_csv('../csv/Coswara_dataset.csv', index=False)
CosData.head()

## Coughvid Data
COUGHID_DIR = '/groups/gac50538/Coughvid-Data/'
VidData   = pd.read_csv(os.path.join(COUGHID_DIR, 
                        'metadata_compiled.csv'), header=0)
VidData   = VidData.loc[VidData['cough_detected'] >= 0.9][['uuid', 'status']]
VidData.dropna(inplace=True)

extradata = VidData.loc[VidData['status']=='COVID-19']
notradata = VidData.loc[VidData['status']!='COVID-19'][0:1000]

VidData   = pd.concat([extradata, notradata], ignore_index= True)
VidData['DIR'] = COUGHID_DIR + VidData['uuid'] + '.webm'
VidData['DataSet'] = 'coughvid'
# if temp['covid_status'] in ['COVID-19', 'positive_mild',
#     'positive_moderate', 'positive']:
#     temp['STATUS'] = 'positive'
# else:
#     temp['STATUS'] = 'negative'
VidData.rename(columns={'uuid': 'ID', 'status': 'STATUS'}, inplace=True)
VidData = VidData.sample(frac=1).reset_index(drop=True)
VidData.to_csv('../csv/Coughvid_dataset.csv', index=False)
VidData.head()

## Compare Dataset
compare = '/groups/gac50538/ComParE2021_CCS/wav'
df = pd.read_csv('/groups/gac50538/ComParE2021_CCS/lab/metaData_CCS_train.csv')
df_list = []
for index, row in tqdm(df.iterrows()):
    temp = pd.DataFrame(columns=['ID','STATUS','DIR','DataSet'])
    temp['ID'] = [row['Uid']]
    temp['STATUS'] = [row['label']]
    fn = row['filename']
    temp['DIR'] = [os.path.join(compare,fn)]
    temp['DataSet'] = ['compare']
    df_list.append(temp)

CompData = pd.concat(df_list)
CompData = CompData.sample(frac=1).reset_index(drop=True)
CompData.to_csv('../csv/Compare_dataset.csv', index=False)
CompData.head()

# if __name__ == "__main__":
#     # Get defaults so it can work with no Sacred
#     parser = argparse.ArgumentParser()
#     parser.add_argument('-p', "--path", required=True)
#     parser.add_argument('-c', '--class_id', type=int, required=True,
#                         help='class 0 or 1')
#     args = parser.parse_args()

#     list_dir = os.listdir(args.path)
#     with open('data.csv', 'a') as the_file:
#         for f in list_dir:
#             full_path = os.path.join(args.path, f)
#             _, ext = os.path.splitext(f)
#             if not '.wav' in f:
#                 wav_name = full_path.replace(ext,'.wav')
#                 os.system('ffmpeg -y -i '+full_path+' '+wav_name)
#                 full_path = wav_name
            
#             the_file.write(full_path+','+str(args.class_id)+'\n')


