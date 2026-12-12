# Spoken Grammar Scoring (1–5) from audio + transcript

A PyTorch pipeline that predicts a grammar score from a speech clip and its ASR transcript. Everything runs on CPU.

| File | Purpose |
|---|---|
| `train.py` | Everything needed for training: audio loading, Dataset/Collator, model, optimizer groups, schedule, train loop, checkpoint |
| `test.py` | Loads a checkpoint, prints the same metrics, writes `preds.csv` (filename, true_score, pred_score) in the input CSV's row order |
| `transcribe.py` | One-off pre-processing that writes the Whisper transcripts to `transcripts.csv` (the dataset has none) |
| `verify.py` | 23 checks of the spec's requirements (masking, RNG, gating, optimizer groups, schedule, audio I/O) |
| `train_log.txt`, `verify_log.txt`, `test_log.txt` | Logs from the runs reported below |

## Run

```bash
pip install torch transformers av pandas scipy
# dataset/ must contain csvs/ and audios/{train,test}/
python transcribe.py --device cpu            # writes transcripts.csv (already included)
python verify.py                             # 23 checks
python train.py --device cpu --num_workers 2 --epochs 4
python test.py --checkpoint outputs/best.pt  # held-out validation split, with metrics
python test.py --checkpoint outputs/best.pt --csv dataset/csvs/test.csv \
               --audio_dir dataset/audios/test --out preds_test.csv   # unlabelled test set
```

## Where the data differs from the brief

| The brief says | The data has | What the code does |
|---|---|---|
| mono 16 kHz `.wav` | RIFF files at 44.1 and 48 kHz. **25 of 100 `.wav` files are MP4/M4A** (`ftyp` header) | Decodes every file with PyAV (ffmpeg) and resamples to 16 kHz mono. `verify.py` checks that duration is preserved |
| audio clip **and its transcript** | no transcripts | Whisper `base.en` transcribes each clip once and the result is cached in `transcripts.csv` |
| integer score 1–5 | half-point labels (1.0, 1.5 … 5.0), mostly 2–3 | Treated as regression |
| — | `train.csv` is **sorted by label** | Seeded, **stratified** 80/20 train/val split (a head/tail split would be biased) |
| — | `test.csv` has **no labels** | `test.py` reports metrics on the held-out val split. On `test.csv` it writes predictions with an empty `true_score` |
| — | `audio_160` is in both train/ and test/ | Checked: they are **different recordings** (45 s vs 60 s, waveform correlation ≈ 0, different content), so no leakage. Transcripts are keyed by `split/filename` so the two never collide |
| `facebook/wav2vec2-base` | only a `.bin` checkpoint, which transformers 5 refuses to load on torch < 2.6 | Loaded with `use_safetensors=True` |

## Model (`GrammarScorer` in `train.py`)

1. **Audio stream:** frozen `facebook/wav2vec2-base`. A softmax-weighted sum of all 13 hidden states (one learnable scalar per layer) is projected to d = 256, passed through one `TransformerEncoderLayer` (4 heads, `src_key_padding_mask`), then masked attention pooling gives **a**. The frame sequence is kept.
   - wav2vec2-base uses GroupNorm in its CNN and was trained without attention masks, so zero-padding changes its outputs. The frozen encoder therefore runs **per clip on the unpadded signal**, and the outputs are padded afterwards. Frame masks then come from exact frame counts.
2. **Text stream:** frozen `bert-base-uncased`. A softmax-weighted sum of its 13 layers is projected to d, then passed through a BiGRU on a **`pack_padded_sequence`** (`enforce_sorted=False`), so padding reaches neither direction. Masked mean and masked max (pads set to −inf) are concatenated and projected to d to give **t**. The GRU token sequence is kept.
3. **Cross-modal attention:** `MultiheadAttention`, with queries from the text tokens and keys/values from the audio frames (`key_padding_mask` set to the audio pads). This is followed by a residual connection, LayerNorm, and masked mean over the real tokens, giving **c**.
4. **Gated fusion:** `Linear(3d → 3d)` on `[a; t; c]` is reshaped to (B, 3, d), with a softmax over the 3 sources. So for every dimension the three weights sum to 1, and the fused vector is Σ wₛ ⊙ s.
5. **Head:** `Linear → GELU → Dropout → Linear` gives a raw value, and **the prediction is `1 + 4·sigmoid(raw)`**. Every output is strictly inside (1, 5), and unlike a hard clamp it never zeroes the gradient. The final bias starts at `logit((mean_train − 1)/4)`, so the first prediction is the training mean (≈2.9).

## Loss

`loss = w_l1 · L1 + w_mse · MSE` (set with `--w_l1`, `--w_mse`). The defaults are **1.0 and 0.5**.
- At these values the two gradients are equal when |error| = 1 point (d/de of 0.5e² is e, and L1's gradient is 1).
- Below one point, L1 dominates. It is robust to noisy half-point labels and doesn't chase rater noise.
- Above one point, MSE dominates. It pulls in large misses on the rare 1.x and 4–5 clips, which a pure-L1 model tends to collapse towards the median. MSE is also the quantity RMSE measures.
- This behaves like a Huber loss whose knee sits at one rubric point.

## Data pipeline

- `GrammarDataset.__getitem__` reads the file from disk when the sample is requested. It then:
  1. decodes and **truncates to the first `--max_audio_sec`** (default 30 s, which keeps CPU time manageable; clips run up to 60 s)
  2. applies **train-only augmentation**: a gain of U(−6, 6) dB, then Gaussian noise at U(15, 30) dB SNR, measured against the clip's own power after the gain
  3. pre-processes: per-utterance zero-mean, unit-variance normalisation (as wav2vec2's feature extractor does)
- `Collator` zero-pads the audio, records the lengths (masks are built from them in the model), and tokenises the transcripts.
- **RNG design:**
  - All augmentation draws come from the dataset's own `torch.Generator`.
  - `seed_worker` reseeds it in each worker from `get_worker_info().seed`, which is `base_seed + worker_id`. `base_seed` is drawn each epoch from the DataLoader's generator, which is seeded with `--seed`.
  - So workers never share a stream, epochs differ from each other, and a fixed seed reproduces the run.
  - `verify.py` checks all of this with `num_workers=2`: same seed gives identical draws, all 16 draws in an epoch are unique, epoch 2 differs, and a different seed gives different draws.
- Validation and test datasets use `train=False`, which means no augmentation and no random draws.
- One thing worth saying in the walkthrough: because of the per-utterance normalisation, **the random gain is almost cancelled out** downstream. Scaling the signal also scales the noise, since the SNR is relative. It is kept because the spec asks for it, and it would matter if the normalisation were removed.

## Optimizer and schedule

- AdamW with weight decay 0.01, with **no decay on biases, LayerNorm parameters, or the two layer-weight scalar vectors**. LayerNorm parameters are found by module type, not by name, so the LayerNorms inside `TransformerEncoderLayer` are covered too.
- There are 4 groups, printed at startup:
  - `seq_*` (projections, Transformer layer, attention pool, GRU, text out-projection, cross-attention and its LayerNorm): **lr 1e-4**
  - `head_*` (layer-weight scalars, gate, MLP head): **lr 1e-3**
  - Why these values: the sequence layers are **trained from scratch**, not fine-tuned, so the 1e-5 suggested in the brief barely moves them in ~56 optimizer steps. 1e-4 is a standard rate for a small Transformer or GRU trained from scratch, and it is still conservative for 56 training clips. The head, the gate and the 26 softmax scalars are tiny. The scalars start uniform and need a larger rate to move away from it in a few epochs.
- Linear warmup (10% of steps), then cosine decay to 0, via `LambdaLR` **stepped once per optimizer step**. Gradients are clipped at norm 1.0. The printed grad norm is the norm *before* clipping.
- **Metrics:** Pearson correlation and RMSE, computed over the **whole** validation set from all predictions after concatenation, never as a mean over batches.

## Verification (`python verify.py`, output in `verify_log.txt`)

23/23 checks pass:
- **Audio:** 44.1/48 kHz → 16 kHz preserves duration. MP4-in-`.wav` files decode. Truncation keeps exactly the first N seconds.
- **Augmentation:** reproducible with a fixed seed and `num_workers=2`. No repeated draws across workers. Changes per epoch and per seed. Ranges are respected. **The measured SNR equals the requested SNR** (26.52 vs 26.53 dB). Off for validation.
- **Model:**
  - **Padding invariance:** a short clip scored alone gives the same prediction as when it is padded inside a batch, for both audio and text (a, t, c vectors match to about 1e-7). This is how the key padding masks and the packed GRU were checked, not just eyeballed.
  - Gate weights sum to 1 per dimension. The output stays in (1, 5) even for ±1e4 logits.
  - The frozen encoders get no gradients, and every trainable parameter gets one. The encoders stay in eval mode during `model.train()`.
- **Optimizer:** the 4 groups cover each trainable parameter exactly once, and no bias, LayerNorm or scalar sits in a decay group.
- **Schedule:** warmup is linear up to the peak learning rate, then the cosine decays monotonically to about 0.

## Results

There were two runs with the same code and seed 42 (56 train clips, 12 validation clips, batch size 4, 14 steps per epoch):

- **CPU** (`--device cpu --num_workers 2`), log in `train_log_cpu_epoch1.txt`. Epoch 1 ran in 370 s and saved a checkpoint, which shows the CPU path works end to end. I stopped it after epoch 1 because of the time limit.
- **GPU**, same command with `--device cuda`, 4 epochs. Log in `train_log.txt`:

| Epoch | train L1 | train MSE | train total | grad-norm mean (pre-clip) | val Pearson | val RMSE |
|---|---|---|---|---|---|---|
| 1 | 0.681 | 0.772 | 1.067 | 6.10 | −0.194 | 0.914 |
| 2 | 0.560 | 0.575 | 0.847 | 4.51 | 0.347 | 0.800 |
| 3 | 0.548 | 0.558 | 0.827 | 8.62 | 0.345 | **0.775** (best.pt) |
| 4 | 0.469 | 0.417 | 0.678 | 7.61 | 0.362 | 0.791 |

- **Baseline:** always predicting the training mean (2.89) on this validation set gives **RMSE 0.831** and an undefined Pearson.
- **`test.py` on CPU** with `best.pt` prints Pearson 0.3446 and RMSE 0.7754. These are identical to the training-time validation numbers, so the checkpoint reloads correctly and CPU and GPU give the same results.
- The validation predictions range from 2.46 to 3.07, i.e. they shrink towards the mean, which is expected with this little data.
- The pre-clip gradient norm is usually above 1, so clipping at `--max_grad_norm 1.0` is active on most steps.

With 56 training clips and 12 validation clips, these numbers are a smoke test of the pipeline, not a measure of model quality.

## Known limitations

- Whisper partly "cleans up" disfluencies and grammar errors, so the text stream sees slightly better grammar than the speaker produced. An ASR model that transcribes verbatim would fit this task better.
- The transcript covers the full clip, while the audio is truncated to `--max_audio_sec`. Cross-attention is not time-aligned, so this only means the text sees more content than the audio does.
- The frozen wav2vec2 runs one clip at a time, which is correct for this GroupNorm checkpoint but slower than a batched pass.

## AI tool usage

This was built with Claude Code (Claude Opus 5.5). Session export: **TODO: add link or exported file**.

How the AI output was checked, rather than trusted:
- Inspected the data before writing any code. That surfaced the 44.1/48 kHz sample rates, the MP4 files hiding behind `.wav`, the missing transcripts, the label-sorted CSV and the unlabelled test CSV.
- `verify.py` turns each requirement in the brief into a measured assertion (see Verification above).
- Read the model load reports: the only "unexpected" keys are pretraining heads, and nothing is missing.
- Checked the arithmetic in the logs: frozen parameters 203.85M = wav2vec2-base + BERT-base, total loss = 1.0·L1 + 0.5·MSE, and the warmup learning rate at each step.
- Confirmed that `test.py` reproduces the training-time validation metrics exactly.
- Checked the `audio_160` name collision directly and found two different recordings.
