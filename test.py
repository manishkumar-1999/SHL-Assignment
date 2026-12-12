"""Inference: load a checkpoint, print the same metrics as training, write preds.csv
(filename, true_score, pred_score) in the original CSV row order.

    # held-out validation split saved by train.py (has labels -> metrics printed)
    python test.py --checkpoint outputs/best.pt
    # unlabelled test set (no labels -> predictions only, true_score left empty)
    python test.py --checkpoint outputs/best.pt --csv dataset/csvs/test.csv --audio_dir dataset/audios/test
"""
import argparse
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from train import Collator, GrammarDataset, GrammarScorer, evaluate, load_transcripts, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="outputs/best.pt")
    ap.add_argument("--csv", default="outputs/val_split.csv")
    ap.add_argument("--audio_dir", default="dataset/audios/train")
    ap.add_argument("--transcripts", default="transcripts.csv")
    ap.add_argument("--out", default="preds.csv")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    targs = ckpt["args"]
    set_seed(targs["seed"])
    device = torch.device(args.device)

    model = GrammarScorer(targs["audio_model"], targs["text_model"], targs["d"], targs["dropout"])
    missing, unexpected = model.load_state_dict(ckpt["trainable_state"], strict=False)
    # Only the frozen pretrained encoders may be absent from the checkpoint.
    bad_missing = [k for k in missing if not k.startswith(("audio_enc.", "text_enc."))]
    assert not bad_missing and not unexpected, f"checkpoint mismatch: {bad_missing} {unexpected}"
    model.to(device).eval()
    print(f"Loaded {args.checkpoint} (epoch {ckpt['epoch']}, train-time val: {ckpt['val']})")

    df = pd.read_csv(args.csv)
    if "label" not in df.columns:
        df["label"] = float("nan")
    split_name = os.path.basename(os.path.normpath(args.audio_dir))
    ds = GrammarDataset(df, args.audio_dir, split_name, load_transcripts(args.transcripts),
                        targs["max_audio_sec"], train=False)  # no augmentation
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        collate_fn=Collator(AutoTokenizer.from_pretrained(targs["text_model"]),
                                            targs["max_text_len"]))
    res = evaluate(model, loader, device, targs["w_l1"], targs["w_mse"])

    if "rmse" in res:
        print(f"Test | L1={res['l1']:.4f} MSE={res['mse']:.4f} total={res['total']:.4f} "
              f"Pearson={res['pearson']:.4f} RMSE={res['rmse']:.4f}  (n={len(res['preds'])})")
    else:
        print(f"No labels in {args.csv}: wrote predictions only (n={len(res['preds'])})")

    out = pd.DataFrame({"filename": res["ids"], "true_score": res["labels"], "pred_score": res["preds"]})
    assert out["filename"].tolist() == df["filename"].tolist(), "row order differs from input CSV"
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
