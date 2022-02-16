# split compare dataset into 'path, label'
import os
from posixpath import join
from pandas.io import parsers
from tqdm import tqdm
import pandas as pd
import argparse


## Compare Data
def create_csv_split_ccs(compare_dir):
    compare_wav = os.path.join(compare_dir, 'wav')
    df_train = pd.read_csv(os.path.join(compare_dir, 'lab', 
        'metaData_CCS_train.csv'))
    df_list = []
    for index, row in tqdm(df_train.iterrows()):
        temp = pd.DataFrame(columns=['ID', 'STATUS', 'DIR', 'DataSet'])
        temp['ID'] = [row['Uid']]
        temp['STATUS'] = [row['label']]
        fn = row['filename']
        temp['DIR'] = [os.path.join(compare_wav, fn)]
        temp['DataSet'] = ['compare']
        df_list.append(temp)

    CompData_train = pd.concat(df_list)
    train = CompData_train.sample(frac=1).reset_index(drop=True)

    train.to_csv('../csv/train_dataset_ccs.csv', index=False, 
        columns=['DIR', 'STATUS'], header=['filename', 'label'])

    ## Create validation data
    df_dev = pd.read_csv(os.path.join(compare_dir, 
        'lab', 'metaData_CCS_dev.csv'))
    df_list = []
    for index, row in tqdm(df_dev.iterrows()):
        temp = pd.DataFrame(columns=['ID', 'STATUS', 'DIR', 'DataSet'])
        temp['ID'] = [row['Uid']]
        temp['STATUS'] = [row['label']]
        fn = row['filename']
        temp['DIR'] = [os.path.join(compare_wav, fn)]
        temp['DataSet'] = ['compare']
        df_list.append(temp)

    CompData_dev = pd.concat(df_list)
    dev = CompData_dev.sample(frac=1).reset_index(drop=True)
    dev.to_csv('../csv/dev_dataset_ccs.csv', index=False, 
        columns=['DIR', 'STATUS'], header=['filename', 'label'])

    # create test data
    df_test = pd.read_csv(os.path.join(compare_dir, 
        'lab', 'metaData_CCS_test.csv'))
    df_list = []
    for index, row in tqdm(df_test.iterrows()):
        temp = pd.DataFrame(columns=['ID', 'STATUS', 'DIR', 'DataSet'])
        temp['ID'] = [row['Uid']]
        temp['STATUS'] = [row['label']]
        fn = row['filename']
        temp['DIR'] = [os.path.join(compare_wav, fn)]
        temp['DataSet'] = ['compare']
        df_list.append(temp)

    CompData_test = pd.concat(df_list)
    test = CompData_test.sample(frac=1).reset_index(drop=True)
    test.to_csv('../csv/test_dataset_ccs.csv', index=False,
        columns=['DIR', 'STATUS'], header=['filename', 'label'])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="split CCS into train, dev, test")
    parser.add_argument(
        '-f', 
        '--folder',
        type=str, 
        help='Path to Compare CCS dataset, e.g. /data/ComParE2021_CCS/'
    )
    args = parser.parse_args()
    create_csv_split_ccs(args.folder)