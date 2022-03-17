import pandas as pd
import os## Coughvid Data

COUGHID_DIR = '/groups/gac50538/Coughvid-Data/'
VidData = pd.read_csv(os.path.join(COUGHID_DIR,
                        'metadata_compiled.csv'), header=0)
# Filter data by using threshold of cough_detected >= 0.8
VidData = VidData.loc[VidData['cough_detected'] >= 0.8][['uuid', 'status']]
VidData.dropna(inplace=True)

extradata = VidData.loc[VidData['status']=='COVID-19']
notradata = VidData.loc[VidData['status']!='COVID-19'][0:extradata.shape[0]]

VidData = pd.concat([extradata, notradata], ignore_index= True)
VidData['DIR'] = COUGHID_DIR + VidData['uuid'] + '.webm'
VidData = VidData[[os.path.isfile(i) for i in VidData['DIR']]]

VidData['DataSet'] = 'coughvid'
VidData.rename(columns={'uuid': 'ID', 'status': 'STATUS'}, inplace=True)
VidData = VidData.sample(frac=1).reset_index(drop=True)
VidData.to_csv('../csv/Coughvid_dataset.csv', index=False)