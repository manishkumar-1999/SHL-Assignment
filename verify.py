"""Checks that the pipeline does what the spec says, not just that it runs.
    python verify.py
Each check prints PASS/FAIL with the measured numbers."""
import glob
import math

import numpy as np
import pandas as pd
import scipy.io.wavfile as wavfile
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from train import (Collator, GrammarDataset, GrammarScorer, TARGET_SR, build_param_groups, load_audio,
                   seed_worker, warmup_cosine)

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def audio_checks():
    # 48 kHz RIFF file: decoded duration at 16 kHz must equal the original duration.
    riff = next(f for f in sorted(glob.glob("dataset/audios/train/*.wav")) if open(f, "rb").read(4) == b"RIFF")
    sr, x = wavfile.read(riff)
    y = load_audio(riff)
    check("resample 48k->16k keeps duration", abs(len(y) / TARGET_SR - len(x) / sr) < 0.05,
          f"{riff}: src {len(x) / sr:.3f}s @ {sr}Hz -> {len(y) / TARGET_SR:.3f}s @ 16kHz")
    mp4 = next(f for f in sorted(glob.glob("dataset/audios/train/*.wav")) if open(f, "rb").read(4) != b"RIFF")
    z = load_audio(mp4)
    check("MP4-in-.wav decodes", len(z) > TARGET_SR and np.abs(z).max() > 0, f"{mp4}: {len(z) / TARGET_SR:.1f}s")
    t = load_audio(riff, max_sec=5)
    check("truncation to first max_audio_sec", len(t) == 5 * TARGET_SR and np.allclose(t, y[: len(t)], atol=1e-4),
          f"len={len(t)}")


def aug_checks():
    df = pd.read_csv("dataset/csvs/train.csv").head(16)
    fake_tx = {f"train/{f}": "hello" for f in df.filename}
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")

    def draws(num_workers, seed, epochs=2):
        ds = GrammarDataset(df, "dataset/audios/train", "train", fake_tx, max_audio_sec=1.0, train=True, seed=seed)
        g = torch.Generator().manual_seed(seed)
        dl = DataLoader(ds, batch_size=4, shuffle=True, generator=g, num_workers=num_workers,
                        worker_init_fn=seed_worker, collate_fn=Collator(tok, 32))
        out = []
        for _ in range(epochs):
            ep = []
            for b in dl:
                ep += list(zip(b["ids"], b["gain_db"].tolist(), b["snr_db"].tolist()))
            out.append(ep)
        return out

    r1, r2 = draws(2, seed=123), draws(2, seed=123)
    check("num_workers=2: same seed -> identical draws", r1 == r2)
    ep1 = r1[0]
    pairs = [(round(g, 6), round(s, 6)) for _, g, s in ep1]
    check("num_workers=2: no repeated (gain, snr) draws across workers", len(set(pairs)) == len(pairs),
          f"{len(set(pairs))} unique / {len(pairs)}")
    check("different draws in epoch 2", [p[1:] for p in r1[0]] != [p[1:] for p in r1[1]])
    check("different seed -> different draws", draws(2, seed=7, epochs=1)[0] != r1[0])
    gains = [g for _, g, _ in ep1]; snrs = [s for _, _, s in ep1]
    check("gain within [-6, 6] dB, SNR within [15, 30] dB",
          min(gains) >= -6 and max(gains) <= 6 and min(snrs) >= 15 and max(snrs) <= 30,
          f"gain [{min(gains):.2f},{max(gains):.2f}] snr [{min(snrs):.2f},{max(snrs):.2f}]")
    print("   sample draws (id, gain_dB, snr_dB):", [(i, round(g, 2), round(s, 2)) for i, g, s in ep1[:4]])

    # Realised SNR of the added noise matches the requested SNR.
    ds = GrammarDataset(df, "dataset/audios/train", "train", fake_tx, 1.0, train=True, seed=0)
    clean = torch.sin(torch.linspace(0, 2000, 160000))
    noisy, g_db, snr_db = ds.augment(clean.clone())
    scaled = clean * 10 ** (g_db / 20)
    real_snr = 10 * math.log10(scaled.pow(2).mean() / (noisy - scaled).pow(2).mean())
    check("realised SNR == requested SNR", abs(real_snr - snr_db) < 0.2, f"req {snr_db:.2f} dB, got {real_snr:.2f} dB")

    val = GrammarDataset(df, "dataset/audios/train", "train", fake_tx, 1.0, train=False)
    a, b = val[0]["wav"], val[0]["wav"]
    check("validation: augmentation off (deterministic, no draws)", torch.equal(a, b) and math.isnan(val[0]["gain_db"]))


def model_checks():
    torch.manual_seed(0)
    model = GrammarScorer(d=64).eval()
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    wavs = [torch.randn(16000 * 3), torch.randn(16000 * 1)]
    texts = ["i goes to the market yesterday and buyed many thing for my family", "she is happy"]

    def run(idx):
        lens = torch.tensor([len(wavs[i]) for i in idx])
        w = torch.zeros(len(idx), int(lens.max()))
        for j, i in enumerate(idx):
            w[j, : lens[j]] = wavs[i]
        t = tok([texts[i] for i in idx], padding=True, return_tensors="pt")
        with torch.no_grad():
            return model(w, lens, t["input_ids"], t["attention_mask"].bool())

    batch_pred, extra = run([0, 1])
    alone_pred, alone_extra = run([1])  # sample 1 is the SHORT one: padded in audio and text when batched
    check("padding invariance: short sample batched == alone", torch.allclose(batch_pred[1], alone_pred[0], atol=1e-5),
          f"{batch_pred[1].item():.6f} vs {alone_pred[0].item():.6f}")
    for k in ("a", "t", "c"):
        check(f"  {k} vector padding-invariant", torch.allclose(extra[k][1], alone_extra[k][0], atol=1e-5),
              f"max diff {(extra[k][1] - alone_extra[k][0]).abs().max():.2e}")
    gs = extra["gate_w"].sum(1)
    check("gate weights sum to 1 over sources, per dimension", torch.allclose(gs, torch.ones_like(gs), atol=1e-6),
          f"gate_w shape {tuple(extra['gate_w'].shape)}")
    check("predictions inside (1, 5)", bool(((batch_pred > 1) & (batch_pred < 5)).all()), str(batch_pred.tolist()))
    with torch.no_grad():
        model.head[-1].bias.fill_(1e4)
        hi = run([0])[0].item()
        model.head[-1].bias.fill_(-1e4)
        lo = run([0])[0].item()
    check("output bounded even for extreme logits", 1 <= lo <= hi <= 5, f"lo={lo} hi={hi}")

    # Gradients reach trainable layers only, including the layer-weight scalars.
    model.train()
    model.head[-1].bias.data.zero_()
    lens = torch.tensor([16000]); t = tok(["hello there"], return_tensors="pt")
    pred, _ = model(torch.randn(1, 16000), lens, t["input_ids"], t["attention_mask"].bool())
    pred.sum().backward()
    enc_grads = [n for n, p in model.named_parameters() if n.startswith(("audio_enc", "text_enc")) and p.grad is not None]
    no_grad = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
    check("frozen encoders get no gradient", not enc_grads)
    check("every trainable param gets a gradient", not no_grad, str(no_grad[:5]))
    check("encoders stay in eval mode under model.train()", not model.audio_enc.training and not model.text_enc.training)

    # Optimiser groups.
    groups, names = build_param_groups(model, 1e-4, 1e-3, 0.01)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assigned = [n for v in names.values() for n in v]
    check("4 param groups cover every trainable param exactly once",
          len(groups) == 4 and sorted(assigned) == sorted(trainable) and len(assigned) == len(set(assigned)))
    decay = names["seq_decay"] + names["head_decay"]
    bad = [n for n in decay if "bias" in n or "norm" in n or "layer_w" in n]
    check("no bias / LayerNorm / layer-weight scalar in decay groups", not bad, str(bad))
    for k, v in names.items():
        print(f"   {k}: {v}")

    # LR schedule.
    f = warmup_cosine(total_steps=100, warmup_steps=10)
    lrs = [f(s) for s in range(100)]
    check("warmup rises linearly to 1, then cosine decays to ~0",
          np.allclose(lrs[:10], np.arange(1, 11) / 10) and all(np.diff(lrs[10:]) <= 1e-12) and lrs[-1] < 0.01,
          f"lr[0]={lrs[0]:.2f} lr[9]={lrs[9]:.2f} lr[10]={lrs[10]:.2f} lr[55]={lrs[55]:.2f} lr[99]={lrs[99]:.4f}")


if __name__ == "__main__":
    audio_checks()
    aug_checks()
    model_checks()
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
