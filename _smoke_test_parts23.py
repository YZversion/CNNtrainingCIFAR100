# -*- coding: utf-8 -*-
"""Smoke test for Parts 2 and 3 + Ensemble. Runs 1 mini-epoch on tiny fake data."""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import os, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms, datasets
import torchvision.models as tvm
import importlib.util, subprocess

SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)

# ── install timm if needed ────────────────────────────────────────────────────
if importlib.util.find_spec('timm') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'timm'])
import timm

print('='*55)
print('Smoke Test — Parts 2 & 3 + Ensemble')
print('='*55)

# ── Shared utilities (copied from notebook) ───────────────────────────────────
class ResizeWrapper(nn.Module):
    def __init__(self, model, size=224):
        super().__init__()
        self.model = model
        self.size  = size
    def forward(self, x):
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
        return self.model(x)

def cutmix_batch(images, labels, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    B   = images.size(0)
    idx = torch.randperm(B)
    W, H = images.size(-1), images.size(-2)
    cut_w = int(W * np.sqrt(1 - lam)); cut_h = int(H * np.sqrt(1 - lam))
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1, x2 = max(0, cx - cut_w//2), min(W, cx + cut_w//2)
    y1, y2 = max(0, cy - cut_h//2), min(H, cy + cut_h//2)
    images_mix = images.clone()
    images_mix[:, :, y1:y2, x1:x2] = images[idx, :, y1:y2, x1:x2]
    lam_actual = 1 - (x2-x1)*(y2-y1) / (W*H)
    return images_mix, labels, labels[idx], lam_actual

def mixup_batch(images, labels, alpha=0.8):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(images.size(0))
    return lam * images + (1 - lam) * images[idx], labels, labels[idx], lam

def train_one_epoch(model, loader, optimizer, criterion, device, scheduler=None):
    model.train()
    total_loss = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        if np.random.rand() < 0.5:
            imgs, la, lb, lam = cutmix_batch(imgs, labels)
            out  = model(imgs)
            loss = lam * criterion(out, la) + (1 - lam) * criterion(out, lb)
        else:
            loss = criterion(model(imgs), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def train_one_epoch_vit(model, loader, optimizer, criterion, device, scheduler=None):
    model.train()
    total_loss = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        imgs, la, lb, lam = mixup_batch(imgs, labels)
        out  = model(imgs)
        loss = lam * criterion(out, la) + (1 - lam) * criterion(out, lb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)

# tiny fake CIFAR-100 loader (32x32, 100 classes)
def fake_loader(n=256, bs=32):
    x = torch.randn(n, 3, 32, 32)
    y = torch.randint(0, 100, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=bs, shuffle=True)

# ── TEST 1: ResizeWrapper ─────────────────────────────────────────────────────
print('\n[ ResizeWrapper ]')
_dummy_model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 100))
_wrapped = ResizeWrapper(_dummy_model, size=224)
_inp = torch.randn(4, 3, 32, 32)
_out = _wrapped(_inp)
assert _out.shape == (4, 100), f'Bad shape: {_out.shape}'
print('  32x32 -> 224x224 -> (4,100)  [PASS]')

# ── TEST 2: EfficientNetV2-S model creation ───────────────────────────────────
print('\n[ Part 2 — EfficientNetV2-S ]')
backbone_eff = tvm.efficientnet_v2_s(weights=tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
in_f = backbone_eff.classifier[1].in_features
backbone_eff.classifier = nn.Sequential(nn.Dropout(0.3, inplace=True), nn.Linear(in_f, 100))
model_p2 = ResizeWrapper(backbone_eff, size=224).to(device)
print(f'  Params: {sum(p.numel() for p in model_p2.parameters()):,}')

# forward pass
with torch.no_grad():
    _o = model_p2(torch.randn(4, 3, 32, 32, device=device))
assert _o.shape == (4, 100)
print(f'  Forward (4,3,32,32) -> {list(_o.shape)}  [PASS]')

# ── TEST 3: LLRD optimizer for EfficientNetV2-S ───────────────────────────────
print('\n[ Part 2 — LLRD optimizer ]')
def llrd_optimizer_effnet(model, base_lr=1e-4, decay=0.65, wd=1e-4):
    backbone = model.model
    groups = [{'params': list(backbone.classifier.parameters()), 'lr': base_lr}]
    for i, stage in enumerate(reversed(list(backbone.features.children()))):
        groups.append({'params': list(stage.parameters()), 'lr': base_lr * (decay ** (i + 1))})
    return torch.optim.AdamW(groups, weight_decay=wd)

opt_eff = llrd_optimizer_effnet(model_p2)
lrs = [g['lr'] for g in opt_eff.param_groups]
print(f'  Param groups: {len(lrs)}  (expected 9: 1 classifier + 8 feature stages)')
assert len(lrs) == 9, f'Expected 9 groups, got {len(lrs)}'
assert lrs[0] == 1e-4, 'Classifier should have base_lr'
assert lrs[1] < lrs[0], 'Feature stages should have lower LR'
assert lrs[-1] < lrs[-2], 'Earlier stages should have lower LR'
print(f'  LRs: {[f"{lr:.2e}" for lr in lrs]}  [PASS]')

# ── TEST 4: Part 2 training step (Phase 1 head only) ─────────────────────────
print('\n[ Part 2 — Phase 1 training step ]')
for name, param in model_p2.model.named_parameters():
    if 'classifier' not in name:
        param.requires_grad = False
opt_ph1 = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model_p2.parameters()), lr=1e-3, weight_decay=1e-4
)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
loader = fake_loader()
loss = train_one_epoch(model_p2, loader, opt_ph1, criterion, device)
print(f'  Phase 1 loss: {loss:.4f}  [PASS]')

# ── TEST 5: Part 2 Phase 2 (LLRD + OneCycleLR) ───────────────────────────────
print('\n[ Part 2 — Phase 2 LLRD + OneCycleLR ]')
for param in model_p2.parameters():
    param.requires_grad = True
opt_ph2 = llrd_optimizer_effnet(model_p2, base_lr=1e-4, decay=0.65)
sched_p2 = torch.optim.lr_scheduler.OneCycleLR(
    opt_ph2,
    max_lr=[g['lr'] for g in opt_ph2.param_groups],
    epochs=1, steps_per_epoch=len(loader),
    pct_start=0.1, anneal_strategy='cos',
)
loss = train_one_epoch(model_p2, loader, opt_ph2, criterion, device, sched_p2)
last_lr = sched_p2.get_last_lr()
assert all(lr >= 0 for lr in last_lr)
print(f'  Phase 2 loss: {loss:.4f} | scheduler stepped OK  [PASS]')

# ── TEST 6: ViT-B/16 model creation ──────────────────────────────────────────
print('\n[ Part 3 — ViT-B/16 ]')
backbone_vit = timm.create_model(
    'vit_base_patch16_224', pretrained=True, num_classes=100,
    drop_path_rate=0.1, drop_rate=0.1,
)
model_p3 = ResizeWrapper(backbone_vit, size=224).to(device)
print(f'  Params: {sum(p.numel() for p in model_p3.parameters()):,}')

with torch.no_grad():
    _o = model_p3(torch.randn(4, 3, 32, 32, device=device))
assert _o.shape == (4, 100)
print(f'  Forward (4,3,32,32) -> {list(_o.shape)}  [PASS]')

# ── TEST 7: LLRD optimizer for ViT ────────────────────────────────────────────
print('\n[ Part 3 — LLRD optimizer ]')
def llrd_optimizer_vit(model, base_lr=1e-4, decay=0.65, wd=0.05):
    backbone   = model.model
    num_layers = len(backbone.blocks)
    groups = []
    embed_params = [p for n, p in backbone.named_parameters()
                    if any(k in n for k in ('cls_token', 'pos_embed', 'patch_embed'))]
    groups.append({'params': embed_params, 'lr': base_lr * (decay ** num_layers)})
    for i, block in enumerate(backbone.blocks):
        groups.append({'params': list(block.parameters()),
                       'lr': base_lr * (decay ** (num_layers - i - 1))})
    head_params = list(backbone.norm.parameters()) + list(backbone.head.parameters())
    groups.append({'params': head_params, 'lr': base_lr})
    return torch.optim.AdamW(groups, weight_decay=wd)

opt_vit = llrd_optimizer_vit(model_p3)
lrs_vit = [g['lr'] for g in opt_vit.param_groups]
num_blocks = len(backbone_vit.blocks)
print(f'  Transformer blocks: {num_blocks}')
print(f'  Param groups: {len(lrs_vit)}  (expected {num_blocks + 2})')
assert len(lrs_vit) == num_blocks + 2, f'Expected {num_blocks+2}, got {len(lrs_vit)}'
assert lrs_vit[-1] == 1e-4,  'Head should have base_lr'
assert lrs_vit[0]  < lrs_vit[-1], 'Embed should have lowest LR'
print(f'  embed LR: {lrs_vit[0]:.2e} | block[0] LR: {lrs_vit[1]:.2e} | head LR: {lrs_vit[-1]:.2e}  [PASS]')

# ── TEST 8: ViT training step with Mixup ──────────────────────────────────────
print('\n[ Part 3 — Mixup training step ]')
sched_p3 = torch.optim.lr_scheduler.OneCycleLR(
    opt_vit,
    max_lr=[g['lr'] for g in opt_vit.param_groups],
    epochs=1, steps_per_epoch=len(loader),
    pct_start=0.1, anneal_strategy='cos',
)
loss = train_one_epoch_vit(model_p3, loader, opt_vit, criterion, device, sched_p3)
print(f'  ViT Mixup loss: {loss:.4f}  [PASS]')

# ── TEST 9: Ensemble ──────────────────────────────────────────────────────────
print('\n[ Ensemble ]')

# Minimal Part 1 stand-in
class _TinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 100))
    def forward(self, x): return self.net(x)

model_p1 = _TinyResNet().to(device)

class EnsembleModel(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)
    def forward(self, x):
        probs = [torch.softmax(m(x), dim=1) for m in self.models]
        return torch.stack(probs).mean(0)

ensemble = EnsembleModel([model_p1, model_p2, model_p3]).to(device)
ensemble.eval()
with torch.no_grad():
    _out = ensemble(torch.randn(4, 3, 32, 32, device=device))
assert _out.shape == (4, 100)
# probabilities should sum to 1
assert abs(_out.sum(dim=1).mean().item() - 1.0) < 1e-4, 'Probs should sum to 1'
print(f'  Ensemble (4,3,32,32) -> {list(_out.shape)} | probs sum to 1.0  [PASS]')

print()
print('='*55)
print('ALL SMOKE TESTS PASSED')
print('='*55)
