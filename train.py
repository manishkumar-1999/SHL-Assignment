"""Spoken grammar scoring (1-5) from audio + transcript.

Frozen wav2vec 2.0 + frozen BERT -> trainable sequence layers -> cross-modal attention
-> 3-way gated fusion -> MLP head bounded to [1, 5].

Usage (CPU):
    python transcribe.py                      # once: caches ASR transcripts to transcripts.csv
    python train.py --epochs 5 --num_workers 2
"""
import argparse
import math
import os
import random
import time

import av
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset, get_worker_info
from transformers import AutoModel, AutoTokenizer, Wav2Vec2Model

TARGET_SR = 16000  # wav2vec 2.0 expects 16 kHz


# ----------------------------------------------------------------------------- audio I/O
def load_audio(path, target_sr=TARGET_SR, max_sec=None):
    """Decode any container (25/100 '.wav' files are really MP4/M4A, and the RIFF ones are
    48 kHz) to mono float32 at target_sr via PyAV/ffmpeg. Stops decoding once max_sec is reached."""
    max_n = int(max_sec * target_sr) if max_sec else None
    chunks, n = [], 0
    with av.open(path) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
        for frame in container.decode(stream):
            for rf in resampler.resample(frame):
                arr = rf.to_ndarray().reshape(-1)
                chunks.append(arr)
                n += arr.shape[0]
            if max_n is not None and n >= max_n:
                break
        else:  # decoded to the end: flush the resampler's buffered tail
            for rf in resampler.resample(None):
                chunks.append(rf.to_ndarray().reshape(-1))
    wav = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(TARGET_SR, np.float32)
    return wav[:max_n] if max_n is not None else wav


# ----------------------------------------------------------------------------- data
class GrammarDataset(Dataset):
    """Reads each audio file from disk lazily in __getitem__.
    Order per sample: decode -> truncate to first max_audio_sec -> (train only) augment -> normalise."""

    def __init__(self, df, audio_dir, split_name, transcripts, max_audio_sec, train, seed=0):
        self.df = df.reset_index(drop=True)
        self.audio_dir = audio_dir
        self.split_name = split_name
        self.transcripts = transcripts
        self.max_audio_sec = max_audio_sec
        self.train = train
        # Used when num_workers == 0; each worker replaces it in seed_worker().
        self.rng = torch.Generator().manual_seed(seed)
        missing = [f for f in self.df["filename"] if f"{split_name}/{f}" not in transcripts]
        if missing:
            raise ValueError(f"No transcript for {len(missing)} files, e.g. {missing[:3]}. Run transcribe.py")

    def __len__(self):
        return len(self.df)

    def augment(self, wav):
        # Random gain, uniform in [-6, +6] dB.
        gain_db = (torch.rand(1, generator=self.rng).item() * 12.0) - 6.0
        wav = wav * (10.0 ** (gain_db / 20.0))
        # Additive Gaussian noise at a random SNR, uniform in [15, 30] dB, relative to this clip's power.
        snr_db = 15.0 + torch.rand(1, generator=self.rng).item() * 15.0
        sig_power = wav.pow(2).mean()
        noise_std = torch.sqrt(sig_power / (10.0 ** (snr_db / 10.0)))
        wav = wav + noise_std * torch.randn(wav.shape, generator=self.rng)
        return wav, gain_db, snr_db

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fname = row["filename"]
        wav = torch.from_numpy(load_audio(os.path.join(self.audio_dir, fname + ".wav"),
                                          max_sec=self.max_audio_sec))  # decode + truncate
        gain_db = snr_db = float("nan")
        if self.train:
            wav, gain_db, snr_db = self.augment(wav)
        # Pre-processing: per-utterance zero-mean / unit-variance (what wav2vec2's feature extractor does).
        wav = (wav - wav.mean()) / torch.sqrt(wav.var() + 1e-7)
        label = float(row["label"]) if "label" in row and not pd.isna(row["label"]) else float("nan")
        return {"idx": idx, "id": fname, "wav": wav, "text": self.transcripts[f"{self.split_name}/{fname}"],
                "label": label, "gain_db": gain_db, "snr_db": snr_db}


def seed_worker(worker_id):
    """info.seed = loader base_seed (drawn from the seeded loader generator each epoch) + worker_id,
    so workers never share a random stream, and the whole run is reproducible for a fixed --seed."""
    info = get_worker_info()
    info.dataset.rng = torch.Generator().manual_seed(info.seed)
    np.random.seed(info.seed % 2 ** 32)
    random.seed(info.seed)


class Collator:
    """Pads variable-length audio, tokenises transcripts, builds lengths for masks."""

    def __init__(self, tokenizer, max_text_len):
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len

    def __call__(self, batch):
        lens = torch.tensor([b["wav"].shape[0] for b in batch], dtype=torch.long)
        wav = torch.zeros(len(batch), int(lens.max()))
        for i, b in enumerate(batch):
            wav[i, : lens[i]] = b["wav"]
        tok = self.tokenizer([b["text"] for b in batch], padding=True, truncation=True,
                             max_length=self.max_text_len, return_tensors="pt")
        return {"wav": wav, "wav_lens": lens, "input_ids": tok["input_ids"],
                "text_mask": tok["attention_mask"].bool(),
                "labels": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
                "ids": [b["id"] for b in batch], "idx": torch.tensor([b["idx"] for b in batch]),
                "gain_db": torch.tensor([b["gain_db"] for b in batch]),
                "snr_db": torch.tensor([b["snr_db"] for b in batch])}


def load_transcripts(path):
    df = pd.read_csv(path, keep_default_na=False)
    return {f"{r.split}/{r.filename}": str(r.text) for r in df.itertuples()}


def stratified_split(df, val_frac, seed):
    """Seeded split, stratified by score band (train.csv is sorted by label, so never take a head/tail)."""
    bands = pd.cut(df["label"], bins=[0, 2.0, 2.5, 3.0, 3.5, 5.0], labels=False)
    rng = np.random.RandomState(seed)
    val_idx = []
    for b in sorted(bands.unique()):
        idx = df.index[bands == b].to_numpy()
        rng.shuffle(idx)
        val_idx.extend(idx[: max(1, int(round(len(idx) * val_frac)))])
    val_mask = df.index.isin(val_idx)
    return df[~val_mask].reset_index(drop=True), df[val_mask].reset_index(drop=True)


# ----------------------------------------------------------------------------- model
def masked_mean(x, mask):
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


class GrammarScorer(nn.Module):
    def __init__(self, audio_model="facebook/wav2vec2-base", text_model="bert-base-uncased",
                 d=256, dropout=0.1):
        super().__init__()
        # Frozen pretrained encoders (safetensors: torch<2.6 cannot load .bin under transformers 5).
        self.audio_enc = Wav2Vec2Model.from_pretrained(audio_model, use_safetensors=True)
        self.text_enc = AutoModel.from_pretrained(text_model)
        for enc in (self.audio_enc, self.text_enc):
            enc.requires_grad_(False)
            enc.eval()
        n_audio_layers = self.audio_enc.config.num_hidden_layers + 1  # + CNN/embedding output
        n_text_layers = self.text_enc.config.num_hidden_layers + 1
        a_hid, t_hid = self.audio_enc.config.hidden_size, self.text_enc.config.hidden_size

        # 1) audio stream
        self.audio_layer_w = nn.Parameter(torch.zeros(n_audio_layers))  # softmax -> uniform at init
        self.audio_proj = nn.Linear(a_hid, d)
        self.audio_tf = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=4 * d, dropout=dropout,
                                                   batch_first=True)
        self.audio_pool = nn.Linear(d, 1)  # attention-pooling scorer
        # 2) text stream
        self.text_layer_w = nn.Parameter(torch.zeros(n_text_layers))
        self.text_proj = nn.Linear(t_hid, d)
        self.text_gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)  # 2 x d/2 = d
        self.text_out = nn.Linear(2 * d, d)  # [mean ; max] -> d
        # 3) cross-modal attention (text queries, audio keys/values)
        self.cross_attn = nn.MultiheadAttention(d, num_heads=4, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        self.dropout = nn.Dropout(dropout)
        # 4) three-way gated fusion: gate logits per source and per dimension
        self.gate = nn.Linear(3 * d, 3 * d)
        # 5) scoring head
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self.d = d

    def train(self, mode=True):
        super().train(mode)
        self.audio_enc.eval()  # frozen encoders: dropout always off
        self.text_enc.eval()
        return self

    # --- audio
    def encode_audio(self, wav, wav_lens):
        """wav2vec2-base uses GroupNorm in its CNN and was trained without attention masks, so zero
        padding changes its outputs. Run the frozen encoder per clip on the unpadded signal instead;
        frame counts then come out exact and padding cannot leak into any frame."""
        w = torch.softmax(self.audio_layer_w, dim=0)
        seqs = []
        for i in range(wav.shape[0]):
            with torch.no_grad():
                hs = self.audio_enc(wav[i : i + 1, : wav_lens[i]], output_hidden_states=True).hidden_states
                hs = torch.stack(hs, 0)[:, 0]  # (L, T_i, H)
            seqs.append((w[:, None, None] * hs).sum(0))  # grad flows into layer weights only
        frame_lens = torch.tensor([s.shape[0] for s in seqs], device=wav.device)
        x = nn.utils.rnn.pad_sequence(seqs, batch_first=True)  # (B, T, H)
        mask = torch.arange(x.shape[1], device=wav.device)[None] < frame_lens[:, None]  # True = real
        x = self.audio_proj(x)
        x = self.audio_tf(x, src_key_padding_mask=~mask)
        scores = self.audio_pool(x).squeeze(-1).masked_fill(~mask, float("-inf"))
        alpha = torch.softmax(scores, dim=1)
        a = (alpha.unsqueeze(-1) * x).sum(1)
        return a, x, mask

    # --- text
    def encode_text(self, input_ids, text_mask):
        with torch.no_grad():
            hs = self.text_enc(input_ids=input_ids, attention_mask=text_mask.long(),
                               output_hidden_states=True).hidden_states
            hs = torch.stack(hs, 0)  # (L, B, T, H)
        w = torch.softmax(self.text_layer_w, dim=0)
        x = self.text_proj((w[:, None, None, None] * hs).sum(0))
        lens = text_mask.sum(1)
        packed = pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.text_gru(packed)
        seq, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])  # pads = 0
        mean = masked_mean(seq, text_mask)
        mx = seq.masked_fill(~text_mask.unsqueeze(-1), float("-inf")).max(1).values
        t = self.text_out(torch.cat([mean, mx], dim=-1))
        return t, seq, text_mask

    def forward(self, wav, wav_lens, input_ids, text_mask):
        a, a_seq, a_mask = self.encode_audio(wav, wav_lens)
        t, t_seq, t_mask = self.encode_text(input_ids, text_mask)
        attn, _ = self.cross_attn(t_seq, a_seq, a_seq, key_padding_mask=~a_mask, need_weights=False)
        cross = self.cross_norm(t_seq + self.dropout(attn))
        c = masked_mean(cross, t_mask)
        sources = torch.stack([a, t, c], dim=1)  # (B, 3, d)
        gate_logits = self.gate(torch.cat([a, t, c], dim=-1)).view(-1, 3, self.d)
        gate_w = torch.softmax(gate_logits, dim=1)  # sums to 1 over the 3 sources, per dimension
        fused = (gate_w * sources).sum(1)
        raw = self.head(fused).squeeze(-1)
        # Bounded output: 1 + 4*sigmoid keeps every prediction strictly inside (1, 5) and stays
        # differentiable everywhere (a hard clamp would zero the gradient outside the range).
        pred = 1.0 + 4.0 * torch.sigmoid(raw)
        return pred, {"gate_w": gate_w, "a": a, "t": t, "c": c}


# ----------------------------------------------------------------------------- optimisation
SEQ_MODULES = ("audio_proj", "audio_tf", "audio_pool", "text_proj", "text_gru", "text_out",
               "cross_attn", "cross_norm")
HEAD_MODULES = ("audio_layer_w", "text_layer_w", "gate", "head")


def build_param_groups(model, lr_seq, lr_head, weight_decay):
    """4 groups = {sequence layers, scalars+gate+head} x {decay, no decay}.
    No decay on: biases, LayerNorm weights, layer-weight scalars."""
    ln_param_ids = {id(p) for m in model.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    groups = {k: [] for k in ("seq_decay", "seq_no_decay", "head_decay", "head_no_decay")}
    names = {k: [] for k in groups}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        top = name.split(".")[0]
        if top in SEQ_MODULES:
            kind = "seq"
        elif top in HEAD_MODULES:
            kind = "head"
        else:
            raise ValueError(f"Unassigned trainable parameter: {name}")
        no_decay = ("bias" in name.split(".")[-1] or id(p) in ln_param_ids
                    or top in ("audio_layer_w", "text_layer_w"))
        key = f"{kind}_{'no_decay' if no_decay else 'decay'}"
        groups[key].append(p)
        names[key].append(name)
    lrs = {"seq": lr_seq, "head": lr_head}
    param_groups = [{"name": k, "params": v, "lr": lrs[k.split("_")[0]],
                     "weight_decay": 0.0 if k.endswith("no_decay") else weight_decay}
                    for k, v in groups.items()]
    return param_groups, names


def warmup_cosine(total_steps, warmup_steps):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return fn


def compute_metrics(preds, labels):
    preds, labels = np.asarray(preds, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((preds - labels) ** 2)))
    pearson = float(np.corrcoef(preds, labels)[0, 1]) if preds.std() > 0 and labels.std() > 0 else float("nan")
    return pearson, rmse


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, w_l1, w_mse):
    """Metrics over the WHOLE set from all predictions (not averaged per batch)."""
    model.eval()
    idxs, ids, preds, labels = [], [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        pred, _ = model(batch["wav"], batch["wav_lens"], batch["input_ids"], batch["text_mask"])
        idxs += batch["idx"].tolist(); ids += batch["ids"]
        preds += pred.cpu().tolist(); labels += batch["labels"].cpu().tolist()
    order = np.argsort(idxs)  # restore original file order
    ids = [ids[i] for i in order]
    preds, labels = np.array(preds)[order], np.array(labels)[order]
    out = {"ids": ids, "preds": preds, "labels": labels}
    if not np.isnan(labels).any():
        p, y = torch.tensor(preds), torch.tensor(labels)
        l1, mse = F.l1_loss(p, y).item(), F.mse_loss(p, y).item()
        out.update(l1=l1, mse=mse, total=w_l1 * l1 + w_mse * mse)
        out["pearson"], out["rmse"] = compute_metrics(preds, labels)
    return out


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", default="dataset/csvs/train.csv")
    ap.add_argument("--audio_dir", default="dataset/audios/train")
    ap.add_argument("--transcripts", default="transcripts.csv")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--audio_model", default="facebook/wav2vec2-base")
    ap.add_argument("--text_model", default="bert-base-uncased")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max_audio_sec", type=float, default=30.0)
    ap.add_argument("--max_text_len", type=int, default=256)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--lr_seq", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    # Loss = w_l1 * L1 + w_mse * MSE. With 1.0 / 0.5 the two gradients are equal at |error| = 1 point:
    # L1 dominates for small errors (robust to noisy half-point labels), MSE dominates for errors
    # beyond one rubric point (pulls in large misses on the rare 1.x / 4.x-5 clips, matches RMSE).
    ap.add_argument("--w_l1", type=float, default=1.0)
    ap.add_argument("--w_mse", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max_train_samples", type=int, default=0, help="debug: subsample train set")
    return ap.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    df = pd.read_csv(args.train_csv)
    train_df, val_df = stratified_split(df, args.val_frac, args.seed)
    if args.max_train_samples:
        train_df = train_df.sample(n=min(args.max_train_samples, len(train_df)),
                                   random_state=args.seed).reset_index(drop=True)
    val_df.to_csv(os.path.join(args.out_dir, "val_split.csv"), index=False)
    print(f"train={len(train_df)} val={len(val_df)}  "
          f"train label mean={train_df.label.mean():.3f}  val labels={sorted(val_df.label.tolist())}")

    transcripts = load_transcripts(args.transcripts)
    split_name = os.path.basename(os.path.normpath(args.audio_dir))
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    collate = Collator(tokenizer, args.max_text_len)
    train_ds = GrammarDataset(train_df, args.audio_dir, split_name, transcripts, args.max_audio_sec,
                              train=True, seed=args.seed)
    val_ds = GrammarDataset(val_df, args.audio_dir, split_name, transcripts, args.max_audio_sec, train=False)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g,
                              num_workers=args.num_workers, worker_init_fn=seed_worker,
                              collate_fn=collate, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate)

    model = GrammarScorer(args.audio_model, args.text_model, args.d, args.dropout).to(device)
    # Start the head at the training-label mean so early epochs are not spent undoing a biased init.
    with torch.no_grad():
        m = (train_df.label.mean() - 1.0) / 4.0
        model.head[-1].bias.fill_(math.log(m / (1.0 - m)))

    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: frozen={frozen:,}  trainable={trainable:,}")

    param_groups, group_names = build_param_groups(model, args.lr_seq, args.lr_head, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr_seq, weight_decay=args.weight_decay)
    print("Optimizer parameter groups:")
    for grp in optimizer.param_groups:
        n = sum(p.numel() for p in grp["params"])
        print(f"  {grp['name']:<14} lr={grp['lr']:.1e}  weight_decay={grp['weight_decay']}  "
              f"tensors={len(grp['params'])}  params={n:,}")

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(args.warmup_ratio * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(total_steps, warmup_steps))
    print(f"steps/epoch={steps_per_epoch} total_steps={total_steps} warmup_steps={warmup_steps}")

    best_rmse = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        sums = {"l1": 0.0, "mse": 0.0, "total": 0.0}
        n_seen, grad_norms = 0, []
        for step, batch in enumerate(train_loader):
            batch = to_device(batch, device)
            pred, extra = model(batch["wav"], batch["wav_lens"], batch["input_ids"], batch["text_mask"])
            y = batch["labels"]
            l1 = F.l1_loss(pred, y)
            mse = F.mse_loss(pred, y)
            loss = args.w_l1 * l1 + args.w_mse * mse
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)  # pre-clip norm
            optimizer.step()
            scheduler.step()  # once per optimizer step
            bs = y.shape[0]
            n_seen += bs
            sums["l1"] += l1.item() * bs; sums["mse"] += mse.item() * bs; sums["total"] += loss.item() * bs
            grad_norms.append(gn.item())
            print(f"  ep{epoch} step {step + 1}/{steps_per_epoch} loss={loss.item():.4f} "
                  f"gnorm={gn.item():.3f} lr_seq={optimizer.param_groups[0]['lr']:.2e} "
                  f"gain_db={[round(v, 2) for v in batch['gain_db'].tolist()]} "
                  f"snr_db={[round(v, 2) for v in batch['snr_db'].tolist()]}", flush=True)

        tr = {k: v / n_seen for k, v in sums.items()}
        val = evaluate(model, val_loader, device, args.w_l1, args.w_mse)
        gate_mean = extra["gate_w"].mean(dim=(0, 2)).tolist()
        print(f"Epoch {epoch}/{args.epochs} ({time.time() - t0:.0f}s) | train L1={tr['l1']:.4f} "
              f"MSE={tr['mse']:.4f} total={tr['total']:.4f} | grad_norm mean={np.mean(grad_norms):.3f} "
              f"max={np.max(grad_norms):.3f} | val L1={val['l1']:.4f} MSE={val['mse']:.4f} "
              f"Pearson={val['pearson']:.4f} RMSE={val['rmse']:.4f} | "
              f"gate(a,t,c)={[round(x, 3) for x in gate_mean]}", flush=True)

        ckpt = {"trainable_state": {k: v for k, v in model.state_dict().items()
                                    if not k.startswith(("audio_enc.", "text_enc."))},
                "args": vars(args), "epoch": epoch, "val": {k: val[k] for k in ("pearson", "rmse", "l1", "mse")}}
        torch.save(ckpt, os.path.join(args.out_dir, "last.pt"))
        if val["rmse"] < best_rmse:
            best_rmse = val["rmse"]
            torch.save(ckpt, os.path.join(args.out_dir, "best.pt"))
            print(f"  saved best checkpoint (val RMSE {best_rmse:.4f}) -> {args.out_dir}/best.pt")
    print(f"Done. best val RMSE={best_rmse:.4f}")


if __name__ == "__main__":
    main()
