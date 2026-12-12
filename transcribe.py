"""One-off pre-processing: the dataset ships no transcripts, so generate them with Whisper and cache
them in transcripts.csv (columns: split, filename, text). The full clip is transcribed.

    python transcribe.py --device cpu      # or --device cuda
"""
import argparse
import glob
import os

import pandas as pd
import torch
from transformers import pipeline

from train import TARGET_SR, load_audio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_root", default="dataset/audios")
    ap.add_argument("--model", default="openai/whisper-base.en")
    ap.add_argument("--out", default="transcripts.csv")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    asr = pipeline("automatic-speech-recognition", model=args.model, device=torch.device(args.device),
                   chunk_length_s=30)  # clips are up to 60 s; Whisper's window is 30 s
    rows = []
    files = sorted(glob.glob(os.path.join(args.audio_root, "*", "*.wav")))
    for i, path in enumerate(files):
        split = os.path.basename(os.path.dirname(path))
        fname = os.path.splitext(os.path.basename(path))[0]
        wav = load_audio(path)
        text = asr({"raw": wav, "sampling_rate": TARGET_SR})["text"].strip()
        rows.append({"split": split, "filename": fname, "text": text})
        print(f"[{i + 1}/{len(files)}] {split}/{fname} ({len(wav) / TARGET_SR:.1f}s): {text[:90]}", flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {len(rows)} transcripts -> {args.out}")


if __name__ == "__main__":
    main()
