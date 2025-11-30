import os
import json
import math
from glob import glob
from pathlib import Path
from subprocess import run

from optparse import OptionParser

def float_to_timestamp(t):
    if t<0:
        t=0.0
    hours=int(t//3600)
    minutes=int((t%3600)//60)
    seconds=int(t%60)
    mill=int(1000*(t-math.floor(t)))
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{mill:03d}"

def rewrite_json(json_path,srt_path):
    if not os.path.exists(json_path):
        print("Invalid json path, cannont create srt.")
        return
    with open(json_path,"r",encoding="utf-8") as f:
        data=json.load(f)

    segments=data.get("segments",[])
    words=[]
    for seg in segments:
        for w in seg.get("words",[]):
            if w.get("start") is None or w.get("end") is None:
                continue
            words.append(
                {
                    "start":float(w["start"]),
                    "end":float(w["end"]),
                    "word":str(w.get("word"," ")).strip(),
                }
            )

    if not words:
        print("Invalid json file.")
        return
    
    words.sort(key=lambda x:x["start"])
    with open(srt_path,"w",encoding="utf-8") as out:
        idx=1
        first_start=words[0]["start"]
        if first_start>0.0:
            out.write(f"{idx}\n")
            out.write(
                f"{float_to_timestamp(0.0)} --> {float_to_timestamp(first_start)}\n\n\n"
            )    
            idx+=1
        for w in words:
            out.write(f"{idx}\n")
            out.write(
                f"{float_to_timestamp(w['start'])} --> {float_to_timestamp(w['end'])}\n"
            )        
            if w["word"]:
                out.write(f" {w['word']}\n\n")
            else:
                out.write("\n\n")
            idx+=1
    print(f"SRT successfully written to {srt_path}")

def transcribe_one(wav_file,temp_dir,processed_dir,model="medium.en",device="cpu",compute_type="float16",overwrite=False):
    working_dir=os.path.join(temp_dir,Path(wav_file).stem)
    if not os.path.exists(working_dir):
        os.makedirs(working_dir)
        
    stem=Path(wav_file).stem
    srt_file=os.path.join(working_dir,f"{stem}.srt")
    json_file=os.path.join(working_dir,f"{stem}.json")
    if os.path.exists(srt_file) and not overwrite:
        print(f"Skipping already processed file:{wav_file}")
        return
        
    cmd=[
            "whisperx",
            wav_file,
            "--output_dir",
            working_dir,
            "--model",
            model,
            "--device",
            device,
            "--compute_type",
            compute_type,
    ]
    print("Running"," ".join(cmd))
    result=run(cmd)
    if result.returncode!=0:
        print("Whisperx failed to transcribe")
        return
    if not os.path.exists(json_file):
        print("No valid json exists")
        return
    rewrite_json(json_file,srt_file) 
    print(f"{srt_file} written into {working_dir}")
    for ext in ["vtt","tsv","json"]:
      file_path = os.path.join(working_dir, f"{stem}.{ext}")
      if os.path.exists(file_path):
          os.remove(file_path)
    txt_temp = os.path.join(working_dir, f"{stem}.txt")
    txt_processed = os.path.join(processed_dir, f"{stem}.txt")

    if os.path.exists(txt_temp):
        os.rename(txt_temp, txt_processed)
    else:
        print("TXT not found")


def main():
    usage = "%prog [options]"
    parser = OptionParser(usage=usage)   
    parser.add_option(
        "--infile",
        type="str",
        default="test.wav",
        help="single file",
    )
    parser.add_option(
        "--indir",
        type="str",
        default=None,
        help="multiple files",
    )
    parser.add_option(
        "--base-dir",
        type="str",
        default=".",
        help="output dir",
    )
    parser.add_option(
        "--model",
        type="str",
        default="medium.en",
        help="model name",
    )
    parser.add_option(
        "--device",
        type="str",
        default="cuda",
        help="cuda/cpu",
    )
    parser.add_option(
        "--compute-type",
        type="str",
        default="float16",
        help="accuracy",
    )
    parser.add_option(
        "--overwrite",
        action="store_true",
        default=False,
        help="overwrite on existed files",
    )
    (options,args)=parser.parse_args()
    infile = options.infile
    indir = options.indir
    base_dir = options.base_dir
    model = options.model
    device = options.device
    compute_type = options.compute_type
    overwrite = options.overwrite


    temp_dir = os.path.join(base_dir, "temp")
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir, exist_ok=True)  

    processed_dir = os.path.join(base_dir, "processed")
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)

    if indir is None:
        if not os.path.exists(infile):
            print("Infile does not exist")
            return
        files=[infile]
    else:
        if not os.path.exists(indir):
            print("Input dir does not exist")
            return
        files=sorted(glob(os.path.join(indir,"*.wav")))
    for wav in files:
        print(f"Processing: {wav}")
        transcribe_one(wav,temp_dir,processed_dir,model,device,compute_type,overwrite)
        print()
        


if __name__ == '__main__':
    main()
