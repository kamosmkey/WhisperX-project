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
    parser.add_option('--whisper-dir', type=str, default='/home/dalc/tools/whisper.cpp/',
                      help='whisper.cpp dir: default=%default')
    parser.add_option('--whisper-model', type=str, default='base.en.bin',
                      help='Whisper model: default=%default')
    parser.add_option('--processors', type=int, default=1,
                      help='Numver of processors to use: default=%default')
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
    whisper_model = options.whisper_model

    temp_dir = os.path.join(base_dir, 'temp')
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    processed_dir = os.path.join(base_dir, 'processed')
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)

    whisper_dir = options.whisper_dir
    whisper_exe = os.path.join(whisper_dir, 'build/bin/whisper-cli')
    whisper_model = os.path.join(whisper_dir, 'models/ggml-' + whisper_model)

    if indir is not None:
        files = sorted(glob(os.path.join(indir, '*.wav')))
    else:
        files = [wav_file]

    for wav_file in files:
        print("Processing:", wav_file)
        transcribe(wav_file, temp_dir, whisper_exe, whisper_model, processors, threads, overwrite)
        print()


def transcribe(wav_file, temp_dir, whisper_exe, whisper_model, processors=1, threads=1, overwrite=False):

    working_dir = os.path.join(temp_dir, Path(wav_file).stem)
    if not os.path.exists(working_dir):
        os.makedirs(working_dir)

    # do transcription        
    transcript_file = os.path.join(working_dir, 'transcript')
    
    if os.path.exists(transcript_file + '.srt') and not overwrite:
        print("Skipping already processed file:", wav_file)
    else:
        cmd = [whisper_exe, '-osrt', '-p', str(int(processors)), '-t', str(int(threads)), '-ml', '1', '-m', whisper_model, '-f', wav_file, '-of', transcript_file]
        print(' '.join(cmd))
        run(cmd)
        
    if not os.path.exists(transcript_file + '.srt'):
        print("Failed to transcribe")
        return


if __name__ == '__main__':
    main()
