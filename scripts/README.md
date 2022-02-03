## Pre-processing for Coughvid, Coswara, and Compare Data  
1. Locate each directory (Namely Coswara-Data, Coughvid-data, and ComParE2021_CCS in `/data`, `/groups/gac50138`, or something else.  
2. Convert and resample Coughvid-data by running convert_webm2wav_2.py 
3. Detect cough and resample Coswara-data by running resample_coswara.py  
4. Create train/dev/test split by running create_csv_split.py  
