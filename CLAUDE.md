# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CS541 Spring 2026 image classification challenge on CIFAR-100. Scored on a Kaggle leaderboard against classmates. Graded on OOD (out-of-distribution) accuracy — the test set applies 20 distortion types at 5 severities each (1M predictions total), so OOD robustness is the primary optimization target, not clean accuracy.

- **Initial submission deadline**: 2026-04-21 ✅ submitted (0.56 OOD score, MyResNet only)
- **Final submission deadline**: 2026-04-30, report also due

## Running scripts locally (Windows)

```bash
# Check environment
./python.sh test_env.py

# Smoke-test Part 1 (2 epochs, tiny data)
./python.sh _smoke_test_part1.py

# Smoke-test Parts 2 & 3 + Ensemble (downloads pretrained weights on first run)
./python.sh _smoke_test_parts23.py

# Re-inject cells into the notebook after editing an inject script
./python.sh _inject_part1.py      # updates part1-md/defs/train
./python.sh _inject_parts23.py    # updates part2/part3/ensemble cells
```

The notebook runs locally on an **RTX 4070 Ti Super (16GB)**. Estimated full training time: ~2.5 hours for Parts 2 and 3 combined (Part 1 is already done).

## File roles

- `sp2026_midterm_student_baseline_colab.ipynb` — single deliverable notebook, all three parts end-to-end
- `_inject_part1.py` — idempotent script that writes/replaces `part1-md`, `part1-defs`, `part1-train` cells. **Edit Part 1 code here**, then run to sync to notebook.
- `_inject_parts23.py` — same pattern for `part2-*`, `part3-*`, `ensemble-*` cells
- `_smoke_test_part1.py` — standalone 2-epoch test for Part 1
- `_smoke_test_parts23.py` — standalone test for Parts 2 & 3 + Ensemble (all assertions, no real data needed)
- `test_env.py` — package + CUDA check
- `python.sh` — wrapper for the local Python 3.11 install
- `temp_student/` — local working dir (mirrors Colab `/content/`). Gitignored: `data/`, `ood-test-CS541/`, `submission_ood.csv`, `ckpt_part1.pt`

## Notebook cell structure

| Cell ID | Purpose |
|---|---|
| `99a732b9` | Runtime config (`FAST_DEV_RUN`, `SEED`, path setup) |
| `a4874d24` | Package install guard |
| `5c8f4f58` | Core utilities: `set_seed`, `get_device`, `make_loaders`, `SimpleCNN`, `fit`, `eval_clean` |
| `f9c50116` | Baseline training (SimpleCNN, 10 epochs) |
| `3cebc8c2` | Accuracy plot |
| `part1-defs` | `ResBlock`, `MyResNet`, `get_transforms_part1`, `make_loaders_p1`, `cutmix_batch`, `train_part1`, `setup_training_part1` |
| `part1-train` | Train MyResNet 200 epochs; saves checkpoint to `temp_student/ckpt_part1.pt` |
| `part2-defs` | `ResizeWrapper`, `make_efficientnet_v2s`, `get_transforms_p2`, `make_loaders_p2`, `llrd_optimizer_effnet`, `train_one_epoch` |
| `part2-train` | Phase 1 (5 epochs, head only) + Phase 2 (45 epochs, LLRD) |
| `part3-defs` | `make_vit_b16`, `llrd_optimizer_vit`, `mixup_batch`, `train_one_epoch_vit` (auto-installs `timm`) |
| `part3-train` | Train ViT-B/16 50 epochs with Mixup + LLRD |
| `ensemble-setup` | `EnsembleModel`; auto-reloads Part 1 from checkpoint if kernel was restarted; reassigns `model` |
| `6ddcca8e` | OOD submission — **do not restructure**; uses whatever `model` is at runtime |

## Key constraints

**Normalization is fixed.** `predict_file` in cell `6ddcca8e` hardcodes CIFAR-100 stats — all models must be consistent with this at inference:
```python
mean = (0.5071, 0.4867, 0.4408)
std  = (0.2675, 0.2565, 0.2761)
```

**OOD images are 32×32 with no resize in the pipeline.** Models requiring 224×224 (EfficientNetV2-S, ViT-B/16) must use `ResizeWrapper` which calls `F.interpolate` inside `forward()`.

**DataLoader `num_workers` must be 0** on Windows and Colab — guarded by `ON_WINDOWS` / `IN_COLAB` flags. Preserve this in all new loaders.

**80/20 train/val split uses a fixed permutation** — reproduce exactly in every new loader:
```python
g    = torch.Generator().manual_seed(SEED)
perm = torch.randperm(n, generator=g).tolist()
train_idx, val_idx = perm[:n_train], perm[n_train:]
```

**`OneCycleLR.step()` must be called inside the batch loop**, not at epoch end.

**`EnsembleModel.forward()` returns averaged softmax probabilities** (not logits). `argmax` on probabilities is still correct; don't pass through softmax again.

## Three-part structure

**Part 1 — `MyResNet` (custom CNN from scratch)** ✅ complete
- 6 ResBlocks (64→128→256→512 ch), Kaiming init, AdaptiveAvgPool
- Augmentation: RandomCrop + HFlip + RandAugment(2,9) + RandomErasing
- CutMix (50% of batches), label smoothing 0.1, AdamW + OneCycleLR, grad clip 1.0
- 200 epochs; checkpoint saved to `temp_student/ckpt_part1.pt`

**Part 2 — EfficientNetV2-S fine-tune** (torchvision, ~20M params)
- Phase 1: freeze backbone, train head only (5 epochs, lr=1e-3)
- Phase 2: unfreeze all with LLRD across 8 feature stages + classifier (45 epochs, base_lr=1e-4, decay=0.65)
- AugMix(severity=3) + CutMix + RandomErasing; `ResizeWrapper` to 224×224
- ~50 min estimated

**Part 3 — ViT-B/16 fine-tune** (`timm` pretrained on ImageNet-21k, ~86M params)
- LLRD across 12 transformer blocks + embed tokens + head (14 param groups)
- Mixup (α=0.8) every batch — better than CutMix for attention models
- Stochastic depth drop_path_rate=0.1; OneCycleLR 50 epochs; `ResizeWrapper` to 224×224
- ~75 min estimated

**Ensemble** — `EnsembleModel` averages softmax probabilities from all three models; `model` is reassigned before the OOD cell runs.

## Submission workflow

```
id,label
distortion00_1_0,42
...
```

1M rows: 20 distortions × 5 severities × 10K images. Generated by cell `6ddcca8e`.

**To resubmit after kernel restart** (Parts 2 & 3 only, skipping Part 1 retraining):
1. Run cells `99a732b9` → `5c8f4f58` (setup + imports)
2. Run `part1-defs` (defines `MyResNet` class — needed for checkpoint reload)
3. Run `part2-defs` → `part2-train` → `part3-defs` → `part3-train`
4. Run `ensemble-setup` (auto-loads `ckpt_part1.pt`)
5. Run `6ddcca8e` (generates CSV)
