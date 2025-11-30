import warnings
import pandas as pd
import numpy as np
import srt
import sys


from optparse import OptionParser


def main():
    usage = "%prog transcript_file.srt prosody_file.csv output_file.csv"
    parser = OptionParser(usage=usage)
    
    (options, args) = parser.parse_args()
    transcript_file = args[0]
    prosody_file = args[1]
    output_file = args[2]

    first_merge(transcript_file, prosody_file, output_file)


def first_merge(transcript_file, prosody_file, output_file):

    print(f"reading:", prosody_file)
    toKeep = ["start", "end", 'F0semitoneFrom27.5Hz_sma3nz', 'F1frequency_sma3nz', 'mfcc1_sma3', 'mfcc2_sma3', 'mfcc3_sma3','mfcc4_sma3']
    #read in from srt
    prosodyDf = (
        pd.read_csv(prosody_file, usecols=toKeep)
          .iloc[::2]
          .reset_index(drop=True)
    )

    with open(transcript_file, 'r', encoding='utf-8') as f:
        transcript = f.read()

    srt_list = list(srt.parse(transcript))

    transcriptDf = pd.DataFrame({
        "start": [s.start.total_seconds() for s in srt_list],
        "end":   [s.end.total_seconds() for s in srt_list],
        "content": [s.content for s in srt_list],
    }).reset_index(names="index")

    transcriptDf.head(4)

   

    #read in smileLowLevel and merge with transcript.srt 
    prosList = prosodyDf.values.tolist()
    
    allProsVals = []
    prosIndex=0
    prosSize=len(prosList)
    for tokEnd in transcriptDf[["end"]].to_numpy():
        dimension=len(prosList[0])-2
        curr=[[] for _ in range(dimension)]
        while prosIndex < prosSize:
            time_start=prosList[prosIndex][0]
            time_end=prosList[prosIndex][1]
            featurelist=prosList[prosIndex][2:]
            time_mid=(time_start+time_end)/2.0

            if time_mid>=tokEnd:
                break
            for i,feature in enumerate(featurelist):
                curr[i].append(feature)
            prosIndex+=1
        allProsVals.append(curr)

    prosodyGrouped = pd.DataFrame(allProsVals, columns=list(prosodyDf.columns)[2:])
    #prosodyAvgd = pd.DataFrame(allProsAvgs, columns=list(prosodyDf.columns)[2:])

    #get regression slope for a given list of prosody values 
    from sklearn.linear_model import LinearRegression
    lr = LinearRegression(fit_intercept=True)
    def getSlope(inList): 
        if len(inList) < 2: 
            return 0
        
        x = list(np.arange(0, (len(inList)*.02)-.01, .02))
        x = np.array(x).reshape(-1, 1)
        y = np.array(inList).reshape(-1, 1)
        lr = LinearRegression(fit_intercept=True).fit(x, y)
        coef = lr.coef_.item()
        return coef



    # block supresses the warnings from invalid values and taking mean/median/regression slope of empty list 
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        prosodyAvgd = prosodyGrouped.map(np.mean)
        # prosodyMedianed = prosodyGrouped.map(np.median)
        prosodySlopes = prosodyGrouped.map(getSlope)

    #add average vals to dataframe
    transcriptDf[list(prosodyDf.columns)[2:]] = prosodyAvgd

    #add slope columns to df
    transcriptDf[[item + "Slope" for item in list(prosodyDf.columns)[2:]]] = prosodySlopes

    #NOTE: the transcript df will occasionally give us tokens for which there is zero time passing
    #this means we don't get any prosody values there 
    #fill na values with the previous row (probably reasonable in this case)
    transcriptDf = transcriptDf.ffill()

    transcriptDf.to_csv(output_file)


if __name__ == '__main__':
    main()
