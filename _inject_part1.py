# -*- coding: utf-8 -*-
"""Injects fixed Part 1 cells into the notebook after the baseline plot cell."""
import json

NB_PATH = 'c:/Users/joell/Desktop/CS541/CNNchallenge/sp2026_midterm_student_baseline_colab.ipynb'

# ---------------------------------------------------------------------------
# Cell P1 — markdown header
# ---------------------------------------------------------------------------
md_p1 = [
    "## Part 1 — MyResNet with CutMix + RandAugment\n",
    "\n",
    "- 6-block ResNet-like architecture (64→128→256→512 channels)\n",
    "- Training augmentation: RandomCrop, HFlip, RandAugment, RandomErasing\n",
    "- CutMix (50% of batches) + label smoothing for OOD robustness\n",
    "- OneCycleLR (10% warmup + cosine decay), AdamW, gradient clipping\n",
]

# ---------------------------------------------------------------------------
# Cell P2 — all Part 1 definitions (as a list of lines)
# ---------------------------------------------------------------------------
defs_lines = [
    "import torch.nn.functional as F\n",
    "\n",
    "# ── 残差块 ──────────────────────────────────────────────────────────────\n",
    "class ResBlock(nn.Module):\n",
    "    # 标准残差块：两层 Conv + BN + ReLU，带可选下采样\n",
    "    def __init__(self, in_c, out_c, stride=1):\n",
    "        super().__init__()\n",
    "        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)\n",
    "        self.bn1   = nn.BatchNorm2d(out_c)\n",
    "        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)\n",
    "        self.bn2   = nn.BatchNorm2d(out_c)\n",
    "        # 维度不匹配时用 1x1 conv 对齐\n",
    "        self.skip  = nn.Sequential(\n",
    "            nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),\n",
    "            nn.BatchNorm2d(out_c)\n",
    "        ) if (stride != 1 or in_c != out_c) else nn.Identity()\n",
    "\n",
    "    def forward(self, x):\n",
    "        out = F.relu(self.bn1(self.conv1(x)))\n",
    "        out = self.bn2(self.conv2(out))\n",
    "        return F.relu(out + self.skip(x))\n",
    "\n",
    "\n",
    "# ── 主网络：6 个残差 Block，逐步降采样 ────────────────────────────────────\n",
    "class MyResNet(nn.Module):\n",
    "    # 通道数：64→128→256→512，共 6 个残差块，总参数约 6M\n",
    "    def __init__(self, num_classes=100, dropout=0.3):\n",
    "        super().__init__()\n",
    "        # Stem：初始特征提取\n",
    "        self.stem = nn.Sequential(\n",
    "            nn.Conv2d(3, 64, 3, padding=1, bias=False),\n",
    "            nn.BatchNorm2d(64), nn.ReLU(),\n",
    "        )\n",
    "        # 6 个 block（满足作业 >2 的要求）\n",
    "        self.block1 = ResBlock(64,  128, stride=2)   # 32→16\n",
    "        self.block2 = ResBlock(128, 128)\n",
    "        self.block3 = ResBlock(128, 256, stride=2)   # 16→8\n",
    "        self.block4 = ResBlock(256, 256)\n",
    "        self.block5 = ResBlock(256, 512, stride=2)   # 8→4\n",
    "        self.block6 = ResBlock(512, 512)\n",
    "\n",
    "        self.pool    = nn.AdaptiveAvgPool2d(1)        # 全局平均池化\n",
    "        self.dropout = nn.Dropout(dropout)\n",
    "        self.fc      = nn.Linear(512, num_classes)\n",
    "\n",
    "        # Kaiming 初始化 — 对 ReLU 网络最优\n",
    "        for m in self.modules():\n",
    "            if isinstance(m, nn.Conv2d):\n",
    "                nn.init.kaiming_normal_(m.weight, mode='fan_out')\n",
    "\n",
    "    def forward(self, x):\n",
    "        x = self.stem(x)\n",
    "        x = self.block1(x); x = self.block2(x)\n",
    "        x = self.block3(x); x = self.block4(x)\n",
    "        x = self.block5(x); x = self.block6(x)\n",
    "        x = self.dropout(self.pool(x).flatten(1))\n",
    "        return self.fc(x)\n",
    "\n",
    "\n",
    "# ── 数据增强（OOD 鲁棒性核心）──────────────────────────────────────────────\n",
    "def get_transforms_part1():\n",
    "    # 训练时强增强：随机裁剪 + 翻转 + RandAugment + RandomErasing\n",
    "    train_tf = transforms.Compose([\n",
    "        transforms.RandomCrop(32, padding=4),\n",
    "        transforms.RandomHorizontalFlip(),\n",
    "        transforms.RandAugment(num_ops=2, magnitude=9),\n",
    "        transforms.ToTensor(),\n",
    "        transforms.Normalize([0.5071, 0.4867, 0.4408],\n",
    "                             [0.2675, 0.2565, 0.2761]),\n",
    "        transforms.RandomErasing(p=0.2),\n",
    "    ])\n",
    "    val_tf = transforms.Compose([\n",
    "        transforms.ToTensor(),\n",
    "        transforms.Normalize([0.5071, 0.4867, 0.4408],\n",
    "                             [0.2675, 0.2565, 0.2761]),\n",
    "    ])\n",
    "    return train_tf, val_tf\n",
    "\n",
    "\n",
    "# ── Part 1 DataLoaders（训练/验证用不同 transform）──────────────────────────\n",
    "def make_loaders_p1(batch_size):\n",
    "    # 复用 baseline 的 80/20 切分（相同 SEED），训练集用增强 transform\n",
    "    train_tf, val_tf = get_transforms_part1()\n",
    "\n",
    "    # 加载两次，分别挂不同 transform\n",
    "    train_full_aug   = datasets.CIFAR100(root=DATA_ROOT, train=True,  download=False, transform=train_tf)\n",
    "    train_full_clean = datasets.CIFAR100(root=DATA_ROOT, train=True,  download=False, transform=val_tf)\n",
    "    test_ds          = datasets.CIFAR100(root=DATA_ROOT, train=False, download=False, transform=val_tf)\n",
    "\n",
    "    n       = len(train_full_aug)   # 50000\n",
    "    n_train = int(0.8 * n)         # 40000\n",
    "    n_val   = n - n_train          # 10000\n",
    "\n",
    "    # 与 baseline random_split 完全相同的切分顺序\n",
    "    g    = torch.Generator().manual_seed(SEED)\n",
    "    perm = torch.randperm(n, generator=g).tolist()\n",
    "    train_idx, val_idx = perm[:n_train], perm[n_train:]\n",
    "\n",
    "    train_ds = torch.utils.data.Subset(train_full_aug,   train_idx)\n",
    "    val_ds   = torch.utils.data.Subset(train_full_clean, val_idx)\n",
    "\n",
    "    if FAST_DEV_RUN:\n",
    "        train_ds = torch.utils.data.Subset(train_ds, range(min(2048, len(train_ds))))\n",
    "        val_ds   = torch.utils.data.Subset(val_ds,   range(min(1024, len(val_ds))))\n",
    "        test_ds  = torch.utils.data.Subset(test_ds,  range(min(1024, len(test_ds))))\n",
    "\n",
    "    pin = torch.cuda.is_available()\n",
    "    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=pin)\n",
    "    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)\n",
    "    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)\n",
    "    return train_loader, val_loader, test_loader\n",
    "\n",
    "\n",
    "# ── CutMix ──────────────────────────────────────────────────────────────────\n",
    "def cutmix_batch(images, labels, alpha=1.0):\n",
    "    # 剪切矩形区域并混合，对 OOD 鲁棒性有显著提升\n",
    "    lam = np.random.beta(alpha, alpha)\n",
    "    B   = images.size(0)\n",
    "    idx = torch.randperm(B)\n",
    "\n",
    "    W, H = images.size(-1), images.size(-2)\n",
    "    cut_w = int(W * np.sqrt(1 - lam))\n",
    "    cut_h = int(H * np.sqrt(1 - lam))\n",
    "    cx, cy = np.random.randint(W), np.random.randint(H)\n",
    "    x1, x2 = max(0, cx - cut_w//2), min(W, cx + cut_w//2)\n",
    "    y1, y2 = max(0, cy - cut_h//2), min(H, cy + cut_h//2)\n",
    "\n",
    "    images_mix = images.clone()\n",
    "    images_mix[:, :, y1:y2, x1:x2] = images[idx, :, y1:y2, x1:x2]\n",
    "    lam_actual = 1 - (x2-x1)*(y2-y1) / (W*H)\n",
    "    return images_mix, labels, labels[idx], lam_actual\n",
    "\n",
    "\n",
    "# ── Train epoch (FIX: scheduler.step() inside batch loop) ─────────────────\n",
    "def train_part1(model, loader, optimizer, criterion, device, scheduler=None):\n",
    "    # 训练一个 epoch，结合 CutMix（概率 50%）和普通交叉熵\n",
    "    model.train()\n",
    "    total_loss = 0\n",
    "    for imgs, labels in loader:\n",
    "        imgs, labels = imgs.to(device), labels.to(device)\n",
    "        optimizer.zero_grad()\n",
    "\n",
    "        if np.random.rand() < 0.5:\n",
    "            imgs, la, lb, lam = cutmix_batch(imgs, labels)\n",
    "            out  = model(imgs)\n",
    "            loss = lam * criterion(out, la) + (1-lam) * criterion(out, lb)\n",
    "        else:\n",
    "            loss = criterion(model(imgs), labels)\n",
    "\n",
    "        loss.backward()\n",
    "        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n",
    "        optimizer.step()\n",
    "        if scheduler is not None:\n",
    "            scheduler.step()   # OneCycleLR 必须每 batch 步进一次\n",
    "        total_loss += loss.item()\n",
    "    return total_loss / len(loader)\n",
    "\n",
    "\n",
    "# ── 训练配置 (FIX: steps_per_epoch 由调用方传入) ────────────────────────────\n",
    "def setup_training_part1(model, steps_per_epoch, epochs=200):\n",
    "    # Cosine Annealing：前 10% warmup，之后余弦衰减\n",
    "    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)\n",
    "    scheduler = torch.optim.lr_scheduler.OneCycleLR(\n",
    "        optimizer, max_lr=1e-3, epochs=epochs,\n",
    "        steps_per_epoch=steps_per_epoch,   # len(train_loader) 传入\n",
    "        pct_start=0.1,\n",
    "        anneal_strategy='cos'\n",
    "    )\n",
    "    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)\n",
    "    return optimizer, scheduler, criterion\n",
    "\n",
    "\n",
    "print('Part 1 definitions loaded.')\n",
]

# ---------------------------------------------------------------------------
# Cell P3 — training run
# ---------------------------------------------------------------------------
train_lines = [
    "EPOCHS_P1 = 2 if FAST_DEV_RUN else 200\n",
    "\n",
    "set_seed(SEED)\n",
    "train_loader_p1, val_loader_p1, test_loader_p1 = make_loaders_p1(128)\n",
    "print(f'Train batches (steps_per_epoch): {len(train_loader_p1)}')\n",
    "\n",
    "model = MyResNet(num_classes=100).to(device)\n",
    "total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)\n",
    "print(f'MyResNet trainable params: {total_params:,}')\n",
    "\n",
    "optimizer_p1, scheduler_p1, criterion_p1 = setup_training_part1(\n",
    "    model, len(train_loader_p1), EPOCHS_P1\n",
    ")\n",
    "\n",
    "best_val_p1, best_state_p1 = 0.0, None\n",
    "for epoch in range(1, EPOCHS_P1 + 1):\n",
    "    train_loss = train_part1(\n",
    "        model, train_loader_p1, optimizer_p1, criterion_p1, device, scheduler_p1\n",
    "    )\n",
    "    val_acc = eval_clean(model, val_loader_p1, device)\n",
    "    print(f'Epoch {epoch:03d}/{EPOCHS_P1} | loss {train_loss:.4f} | val {val_acc:.2f}%')\n",
    "    if val_acc > best_val_p1:\n",
    "        best_val_p1 = val_acc\n",
    "        best_state_p1 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}\n",
    "\n",
    "model.load_state_dict(best_state_p1)\n",
    "test_acc_p1 = eval_clean(model, test_loader_p1, device)\n",
    "print(f'\\nPart 1  best val : {best_val_p1:.2f}%')\n",
    "print(f'Part 1  test acc : {test_acc_p1:.2f}%')\n",
]

# ---------------------------------------------------------------------------
# Build and inject cells
# ---------------------------------------------------------------------------
def make_md_cell(source, cell_id):
    return {"cell_type": "markdown", "metadata": {}, "source": source, "id": cell_id}

def make_code_cell(source, cell_id):
    return {
        "cell_type": "code", "metadata": {}, "source": source,
        "outputs": [], "execution_count": None, "id": cell_id
    }


with open(NB_PATH, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Remove previously injected Part 1 cells (idempotent)
nb['cells'] = [c for c in nb['cells']
               if c.get('id', '') not in ('part1-md', 'part1-defs', 'part1-train')]

# Insert after index 5 (baseline plot), before index 6 (OOD markdown)
insert_at = 6
new_cells = [
    make_md_cell(md_p1,    'part1-md'),
    make_code_cell(defs_lines,  'part1-defs'),
    make_code_cell(train_lines, 'part1-train'),
]
nb['cells'] = nb['cells'][:insert_at] + new_cells + nb['cells'][insert_at:]

with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Notebook updated. Cell layout:")
for i, cell in enumerate(nb['cells']):
    src = ''.join(cell['source'])[:65].replace('\n', ' ')
    print(f"  [{i:2d}] {cell['cell_type']:4s}  {src}")
