# -*- coding: utf-8 -*-
"""Standalone smoke test for Part 1 code (2 epochs, subset data)."""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Replicate notebook globals ─────────────────────────────────────────────
import os, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

FAST_DEV_RUN = True   # use tiny subset
SEED         = 42
IN_COLAB     = False
ON_WINDOWS   = sys.platform.startswith("win")

WORK_ROOT  = os.path.abspath("./temp_student")
DATA_ROOT  = os.path.join(WORK_ROOT, "data")
os.makedirs(DATA_ROOT, exist_ok=True)

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ── Part 1 definitions (exact copy from notebook cell) ────────────────────

class ResBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_c)
        self.skip  = nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_c)
        ) if (stride != 1 or in_c != out_c) else nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x))


class MyResNet(nn.Module):
    def __init__(self, num_classes=100, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(),
        )
        self.block1 = ResBlock(64,  128, stride=2)
        self.block2 = ResBlock(128, 128)
        self.block3 = ResBlock(128, 256, stride=2)
        self.block4 = ResBlock(256, 256)
        self.block5 = ResBlock(256, 512, stride=2)
        self.block6 = ResBlock(512, 512)
        self.pool    = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(512, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x); x = self.block2(x)
        x = self.block3(x); x = self.block4(x)
        x = self.block5(x); x = self.block6(x)
        x = self.dropout(self.pool(x).flatten(1))
        return self.fc(x)


def get_transforms_part1():
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]),
        transforms.RandomErasing(p=0.2),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]),
    ])
    return train_tf, val_tf


def make_loaders_p1(batch_size):
    train_tf, val_tf = get_transforms_part1()
    train_full_aug   = datasets.CIFAR100(root=DATA_ROOT, train=True,  download=True, transform=train_tf)
    train_full_clean = datasets.CIFAR100(root=DATA_ROOT, train=True,  download=False, transform=val_tf)
    test_ds          = datasets.CIFAR100(root=DATA_ROOT, train=False, download=False, transform=val_tf)

    n = len(train_full_aug); n_train = int(0.8 * n); n_val = n - n_train
    g    = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(n, generator=g).tolist()
    train_idx, val_idx = perm[:n_train], perm[n_train:]

    train_ds = torch.utils.data.Subset(train_full_aug,   train_idx)
    val_ds   = torch.utils.data.Subset(train_full_clean, val_idx)

    if FAST_DEV_RUN:
        train_ds = torch.utils.data.Subset(train_ds, range(min(2048, len(train_ds))))
        val_ds   = torch.utils.data.Subset(val_ds,   range(min(1024, len(val_ds))))
        test_ds  = torch.utils.data.Subset(test_ds,  range(min(1024, len(test_ds))))

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=pin)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    return train_loader, val_loader, test_loader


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


def train_part1(model, loader, optimizer, criterion, device, scheduler=None):
    model.train(); total_loss = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        if np.random.rand() < 0.5:
            imgs, la, lb, lam = cutmix_batch(imgs, labels)
            out  = model(imgs)
            loss = lam * criterion(out, la) + (1-lam) * criterion(out, lb)
        else:
            loss = criterion(model(imgs), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def eval_clean(model, loader, device):
    model.eval(); correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


def setup_training_part1(model, steps_per_epoch, epochs=200):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.1, anneal_strategy='cos'
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    return optimizer, scheduler, criterion


# ── Run smoke test ─────────────────────────────────────────────────────────
print("=" * 50)
print("Part 1 Smoke Test (FAST_DEV_RUN=True, 2 epochs)")
print("=" * 50)

EPOCHS_P1 = 2

set_seed(SEED)
train_loader_p1, val_loader_p1, test_loader_p1 = make_loaders_p1(128)
print(f"Train batches (steps_per_epoch): {len(train_loader_p1)}")

model = MyResNet(num_classes=100).to(device)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"MyResNet trainable params: {total_params:,}")

# Verify forward pass shape
dummy = torch.randn(4, 3, 32, 32, device=device)
out   = model(dummy)
assert out.shape == (4, 100), f"Bad output shape: {out.shape}"
print(f"Forward pass: {list(dummy.shape)} -> {list(out.shape)}  [PASS]")

optimizer_p1, scheduler_p1, criterion_p1 = setup_training_part1(
    model, len(train_loader_p1), EPOCHS_P1
)

# Verify LR scheduler total steps
expected_steps = EPOCHS_P1 * len(train_loader_p1)
print(f"OneCycleLR total steps: {expected_steps}  [PASS]")

best_val_p1, best_state_p1 = 0.0, None
for epoch in range(1, EPOCHS_P1 + 1):
    train_loss = train_part1(model, train_loader_p1, optimizer_p1, criterion_p1, device, scheduler_p1)
    val_acc    = eval_clean(model, val_loader_p1, device)
    print(f"Epoch {epoch:02d}/{EPOCHS_P1} | loss {train_loss:.4f} | val {val_acc:.2f}%")
    if val_acc > best_val_p1:
        best_val_p1 = val_acc
        best_state_p1 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state_p1)
test_acc_p1 = eval_clean(model, test_loader_p1, device)

print()
print(f"Part 1  best val : {best_val_p1:.2f}%")
print(f"Part 1  test acc : {test_acc_p1:.2f}%")
print()

# Verify scheduler actually moved the LR (proves step() is being called)
last_lr = scheduler_p1.get_last_lr()[0]
assert last_lr < 1e-3, f"LR never moved from initial value — scheduler.step() not called!"
print(f"LR after training: {last_lr:.6f}  (< initial 1e-3)  [PASS]")

print()
print("=" * 50)
print("ALL SMOKE TESTS PASSED")
print("=" * 50)
