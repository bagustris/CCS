import numpy as np
import pandas as pd
import os
import subprocess
from pathlib import Path
import argparse

def convert_files(folder):
    """Convert files from .webm and .ogg to .wav
    folder: path to coughvid database and metadata_compiled csv"""
    
    df = pd.read_csv(folder + 'metadata_compiled.csv')
    names_to_convert = df.uuid.to_numpy()
    folder_out = folder + '/wav/'
    os.makedirs(folder_out, exist_ok=True)
    for counter, name in enumerate(names_to_convert):
        if (counter%1000 == 0):
            print("Finished {0}/{1}".format(counter,len(names_to_convert)))
        if os.path.isfile(folder + name + '.webm'):
            subprocess.call(["ffmpeg", "-i", folder+name+".webm", 
                "-ar", "16000", folder_out+name+".wav"])
        elif os.path.isfile(folder + name + '.ogg'):
            subprocess.call(["ffmpeg", "-i", folder+name+".ogg",
                "-ar", "16000", folder_out+name+".wav"])
        else:
            print("Error: No file name {0}".format(name))

if __name__  == '__main__':
    parser = argparse.ArgumentParser(description='Convert coughvid .webm and .ogg files to .wav')
    parser.add_argument('-f', '--folder', 
        type=str, help='Path to coughvid database and metadata_compiled csv')
    args = parser.parse_args()
    convert_files(args.folder)