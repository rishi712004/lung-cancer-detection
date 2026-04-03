# train_sparse_model.py
import os, time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import numpy as np
from sklearn.metrics import accuracy_score

# ---------------- Config ----------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "lung_cancer_split"   # must exist (train/val/test)
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

IMG_SIZE = 224          # reduce to 128 if memory is low
BATCH_SIZE = 8          # lower to 1-4 on low RAM / CPU
NUM_WORKERS = 0         # safe on CPU; set 2-4 on good GPU
EPOCHS = 2              # demo: increase later
LR = 1e-4
# Choose a Swin (sparse/local attention) model from timm:
MODEL_NAME = "swin_tiny_patch4_window7_224"

# ----------------------------------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
log_file = OUTPUT_DIR / "train_sparse_log.txt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🧠 Device:", device)

# transforms
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

# datasets
train_dir = DATA_DIR / "train"
val_dir = DATA_DIR / "val"
if not train_dir.exists() or not val_dir.exists():
    raise FileNotFoundError(f"Missing train/val under {DATA_DIR}")

train_ds = datasets.ImageFolder(str(train_dir), transform=train_tf)
val_ds = datasets.ImageFolder(str(val_dir), transform=val_tf)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=(device.type=="cuda"))
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=(device.type=="cuda"))

classes = train_ds.classes
num_classes = len(classes)
print("Classes:", classes)
print(f"Train samples: {len(train_ds)}  Val samples: {len(val_ds)}")

# create model
print("Creating model:", MODEL_NAME)
model = timm.create_model(MODEL_NAME, pretrained=True)

# adapt classifier safely for num_classes
try:
    model.reset_classifier(num_classes=num_classes)
    print("Used model.reset_classifier(...)")
except Exception:
    # common fallback names
    if hasattr(model, "head") and hasattr(model.head, "in_features"):
        model.head = nn.Linear(model.head.in_features, num_classes)
    elif hasattr(model, "classifier"):
        try:
            model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        except Exception:
            model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=num_classes)

model = model.to(device)

# quick forward check
with torch.no_grad():
    x = torch.zeros((1, 3, IMG_SIZE, IMG_SIZE), device=device)
    out = model(x)
    if out.ndim > 2:
        out = out.view(out.shape[0], -1)
    assert out.shape[1] == num_classes, f"Model output {out.shape} != num_classes {num_classes}"

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

best_val_acc = 0.0
def log(s):
    print(s)
    with open(log_file, "a") as f:
        f.write(s + "\n")

# training loop
for epoch in range(1, EPOCHS+1):
    t0 = time.time()
    model.train()
    running_loss = 0.0
    n = 0
    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        if outputs.ndim > 2:
            outputs = outputs.view(outputs.size(0), -1)
        if outputs.size(1) != num_classes:
            outputs = outputs[:, :num_classes]
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        n += imgs.size(0)

    train_loss = running_loss / max(1, n)

    # validation
    model.eval()
    all_preds, all_trues = [], []
    val_loss = 0.0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            if outputs.ndim > 2:
                outputs = outputs.view(outputs.size(0), -1)
            if outputs.size(1) != num_classes:
                outputs = outputs[:, :num_classes]
            loss = criterion(outputs, labels)
            val_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_trues.extend(labels.cpu().numpy().tolist())
    val_loss = val_loss / max(1, len(val_ds))
    val_acc = float(accuracy_score(all_trues, all_preds)) if len(all_trues)>0 else 0.0
    elapsed = time.time() - t0
    msg = f"Epoch {epoch}/{EPOCHS}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  time={elapsed:.1f}s"
    log(msg)

    # save best
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_path = MODEL_DIR / "swin_best.pth"
        torch.save(model.state_dict(), best_path)
        log(f" Saved best model -> {best_path}")

# final save
last_path = MODEL_DIR / "swin_last.pth"
torch.save(model.state_dict(), last_path)
log(f"Saved final model -> {last_path}")
print("Done.")

