import os
import re
import json
import string
from glob import glob
from collections import defaultdict, Counter, deque
from pathlib import Path
from subprocess import run

from optparse import OptionParser

import numpy as np
import pandas as pd
import audiofile
import opensmile

from first_merge import first_merge


def main():
    usage = "%prog "
    parser = OptionParser(usage=usage)
    parser.add_option('--infile', type=str, default='podcast.wav',
                      help='File to process: default=%default')
    parser.add_option('--indir', type=str, default=None,
                      help='[OPTIONAL]: process every .wav file in this directory: default=%default')
    parser.add_option('--base-dir', type=str, default='/data/dalc/podcasts/new/',
                      help='Base dir: default=%default')
    parser.add_option('--processors', type=int, default=1,
                      help='Number of processors to use: default=%default')
    parser.add_option('--threads', type=int, default=1,
                      help='Number fo threads to use: default=%default')
    parser.add_option('--overwrite', action="store_true", default=False,
                      help='Overwrite: default=%default')
    
    (options, args) = parser.parse_args()

    wav_file = options.infile
    indir = options.indir
    base_dir = options.base_dir
    processors = options.processors
    threads = options.threads
    overwrite = options.overwrite

    temp_dir = os.path.join(base_dir, 'temp')
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    processed_dir = os.path.join(base_dir, 'processed')
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)

    if indir is not None:
        files = sorted(glob(os.path.join(indir, '*.wav')))
    else:
        files = [wav_file]

    for wav_file in files:
        print("Processing:", wav_file)
        extract_features_and_merge(wav_file, temp_dir, processed_dir, overwrite)
        print()


def extract_features_and_merge(wav_file, temp_dir, processed_dir, overwrite=False):

    working_dir = os.path.join(temp_dir, Path(wav_file).stem)
    if not os.path.exists(working_dir):
        os.makedirs(working_dir)

    transcript_file = os.path.join(working_dir,f"{Path(wav_file).stem}.srt")
    feature_file = os.path.join(working_dir, 'smileLowLevel.csv')  

    if not os.path.exists(transcript_file):
        print("Failed to find transcript file")
        return

    if not os.path.exists(feature_file) or overwrite: 
        # create Smile object (version 2.4+ has no support for multithreading)
        print("Creating Smile object")
        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.LowLevelDescriptors, 
            num_workers=1, 
            multiprocessing=False
        )

        # load file
        print("Loading file")
        signal, sampling_rate = audiofile.read(
            wav_file,
            always_2d=True,
        )

        # process audio
        print("Processing audio")
        df = smile.process_signal(
            signal,
            sampling_rate
        )

        index = df.index
        
        # split two columns of multiindex into start and end
        print("Refactoring dataframe")
        starts = [t / np.timedelta64(1, 's') for t in index.get_level_values(0)]
        ends = [t / np.timedelta64(1, 's') for t in index.get_level_values(1)]
        df_out = pd.DataFrame()
        df_out['start'] = starts
        df_out['end'] = ends
        toKeep = ['mfcc1_sma3', 'mfcc2_sma3', 'mfcc3_sma3','mfcc4_sma3','F0semitoneFrom27.5Hz_sma3nz','F1frequency_sma3nz']
        for col in toKeep:
            df_out[col] = df[col].values

        print("Saving features to", feature_file)
        df_out.to_csv(feature_file)

    if not os.path.exists(feature_file):
        print("Failed to extract features")
        return

    # merge transcript and features    
    first_merged_file = os.path.join(working_dir, 'first_merge.csv')
    print("Merge transcript and features")
    first_merge(transcript_file, feature_file, first_merged_file)

    if not os.path.exists(first_merged_file):
        print("Failed to merge transcript and features")
        return
    
    merged_df = pd.read_csv(first_merged_file)
    tokens = merged_df['content'].values



if __name__ == '__main__':
    main()

