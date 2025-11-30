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


def main():
    usage = "%prog "
    parser = OptionParser(usage=usage)
    parser.add_option('--infile', type=str, default='podcast.wav',
                      help='File to process: default=%default')
    parser.add_option('--indir', type=str, default=None,
                      help='[OPTIONAL]: process every .wav file in this directory: default=%default')
    parser.add_option('--base-dir', type=str, default='/data/dalc/podcasts/new/',
                      help='Base dir: default=%default')
    parser.add_option('--sporc-dir', type=str, default='/home/dalc/tools/SPoRC_data/',
                      help='SPoRC_Data repo dir: default=%default')
    parser.add_option('--gpu', type=int, default=0,
                      help='GPU to use for diarization: default=%default')
    parser.add_option('--overwrite', action="store_true", default=False,
                      help='Overwrite: default=%default')
    
    (options, args) = parser.parse_args()

    wav_file = options.infile
    indir = options.indir
    base_dir = options.base_dir
    device = options.gpu
    overwrite = options.overwrite

    temp_dir = os.path.join(base_dir, 'temp')
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    processed_dir = os.path.join(base_dir, 'processed')
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)

    sporc_dir = options.sporc_dir
    pyannote_script = os.path.join(sporc_dir, 'pyAnnoteGPU.py')

    if indir is not None:
        files = sorted(glob(os.path.join(indir, '*.wav')))
    else:
        files = [wav_file]

    for wav_file in files:
        if os.path.exists(os.path.join(processed_dir, Path(wav_file).stem + '_diarized.json')) and not overwrite:
            print("Skipping already processed file:", wav_file)
        else:
            print("Processing:", wav_file)
            process(wav_file, temp_dir, processed_dir, pyannote_script, device)


def process(wav_file, temp_dir, processed_dir, pyannote_script, device):

    working_dir = os.path.join(temp_dir, Path(wav_file).stem)
    if not os.path.exists(working_dir):
        os.makedirs(working_dir)

    # merge transcript and features
    first_merged_file = os.path.join(working_dir, 'first_merge.csv')

    # do diarization
    diarized_file = os.path.join(working_dir, 'diarized.rttm')
    cmd = ['python', pyannote_script, str(device), wav_file, diarized_file]
    print(' '.join(cmd))    
    run(cmd)

    if not os.path.exists(diarized_file):
        print("Failed to diarize")
        return

    cols = ["dummy1", "dummy2", "dummy3", "start", "duration", "dummy4", "dummy5", "speakerNum", "dummy6", "dummy7"]
    diarized_df = pd.read_csv(diarized_file, sep=' ', names=cols)

    merged_df = pd.read_csv(first_merged_file)

    #get speaker segments as lists of tuples
    diarized_df["end"] = diarized_df["start"] + diarized_df["duration"]
    dTuples = [(row["speakerNum"], row["start"], row["end"]) for i, row in diarized_df.iterrows()]

    # merge speaker assignment with tokens
    q = deque(dTuples) 
    overlappingSegs = []
    for i, row in merged_df.iterrows(): 
        tStart = row["start"]
        tEnd = row["end"]

        #go through queue and keep removing while the speaker segment is no longer overlapping
        passed = True 

        #if there is more queue left and we have non-overlapping segments in it
        while len(q) > 0 and passed == True: 
            #get first item in queue, unpack tuple into variables 
            sNum, dStart, dEnd = q[0]
                
            passed = hasPassed(tStart, tEnd, dStart, dEnd)

            #if the current queue item no longer overlaps with this diarization segment, remove it 
            if passed == True: 
                q.popleft()

        #go through elements in queue that overlap with current word
        overlapping = True
        tupIter = 0 
        currentOverlap = []
        while tupIter < len(q) and overlapping == True: 
            #get speaker segment
            sNum, dStart, dEnd = q[tupIter]

            #check whether we are overlapping
            overlapping = isOverlapping(tStart, tEnd, dStart, dEnd)

            if overlapping: 
                currentOverlap.append(sNum)
            tupIter += 1
        
        #add the overlapping segments for the current word
        overlappingSegs.append(currentOverlap)

    merged_df["speakers"] = overlappingSegs

    # aggregate tokens into turns
    turns = []
    tokens = merged_df['content'].values
    speaker_sets = merged_df['speakers'].values

    prev_speakers = None
    current_turn = ''
    for i, token in enumerate(tokens):
        if token is None:
            pass
        elif type(token) == float and np.isnan(token):
            pass
        else:
            token = str(token)
            speakers = set(speaker_sets[i])
            if prev_speakers is None:        
                if len(speakers) == 0:
                    # skip tokens when we don't yet have a speaker
                    print("skipping", token)
                    pass
                else:
                    # when we first find speakers, set those to current, and start a turn
                    print(speakers, len(speakers))
                    prev_speakers = speakers.copy()
                    current_turn = token
            elif len(speakers) == 0 or speakers == prev_speakers:
                # continue with the current turn
                current_turn += token
            else:
                # finish off the current turn and start a new one
                turns.append((sorted(prev_speakers), current_turn))
                prev_speakers = speakers.copy()
                current_turn = token

    if len(current_turn) > 0:
        turns.append((sorted(prev_speakers), current_turn))

    # write turn-level diarization
    turn_level_file = os.path.join(processed_dir, Path(wav_file).stem + '_diarized.json')
    with open(turn_level_file, 'w') as f:
        json.dump(turns, f, indent=2)


def hasPassed(tStart, tEnd, dStart, dEnd): 
    #whether the diarization chunk has passed and we need to no longer keep it in the queue
    if tStart > dEnd: 
        return True
    return False 

def isOverlapping(tStart, tEnd, dStart, dEnd): 
    if tStart < dEnd and tEnd > dStart: 
        return True
    return False 


if __name__ == '__main__':
    main()
