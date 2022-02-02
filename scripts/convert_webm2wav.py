import pandas as pd
import os
from tqdm import tqdm

COUGHVID_WAV_DIR = '/groups/gac50538/Coughvid-Data/wav'

if not os.path.exists(COUGHVID_WAV_DIR):
    os.mkdir(COUGHVID_WAV_DIR)

# read coughvid csv
coughvid = pd.read_csv('../csv/Coughvid_dataset.csv')
for index, row in tqdm(coughvid.iterrows(), total=coughvid.shape[0]):
    paths = row['DIR']
    fn = paths.split('/')[-1].split('.')[0]
    loc = os.path.join(COUGHVID_WAV_DIR, fn + '.wav')
    if os.path.exists(paths):
        if (paths.endswith(".webm")):
            # convert to wav pcm 16000 Hz
            command = f"ffmpeg -i  {paths} -c:a pcm_f32le -ar 16000 {loc}"
            os.system(command)
    print(f"Converted {coughvid.shape[0]} webm to wav") 