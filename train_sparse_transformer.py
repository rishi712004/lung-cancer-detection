# train_sparse_transformer.py
import os, torch, timm
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
import argparse

def build_model(name, num_classes):
    model = timm.create_model(name, pretrained=True)
    if hasattr(model, "head"):
        in_feats = model.head.in_features
        model.head = nn.Linear(in_feats, num_classes)
    elif hasattr(model, "fc"):
        in_feats = model.fc.in_features
        model.fc = nn.Linear(in_feats, num_classes)
    else:
        raise RuntimeError("Unknown classifier attribute")
    return model

def finalize_out(out, num_classes):
    """
    Convert model output to shape (N, num_classes).
    Handles:
      - (N, C) -> return
      - (N, C, H, W) -> global avg pool -> (N, C)
      - (N, H, W, C) -> permute -> global avg pool -> (N, C)
      - fallback: flatten to (N, -1)
    """
    if out.dim() == 2:
        return out
    if out.dim() == 4:
        # case (N, C, H, W)
        if out.shape[1] == num_classes:
            return F.adaptive_avg_pool2d(out, 1).view(out.size(0), -1)
        # case (N, H, W, C)
        if out.shape[-1] == num_classes:
            out_perm = out.permute(0, 3, 1, 2).contiguous()
            return F.adaptive_avg_pool2d(out_perm, 1).view(out_perm.size(0), -1)
        # unknown layout with spatial dims: pool channel dim if possible
        # try to move any dim equal to num_classes to channel pos
        for i in range(1,4):
            if out.shape[i] == num_classes:
                perm = [0, i] + [d for d in range(1,4) if d != i]
                out_perm = out.permute(*perm).contiguous()  # (N, C, H, W)
                return F.adaptive_avg_pool2d(out_perm, 1).view(out_perm.size(0), -1)
        # fallback
        return out.view(out.size(0), -1)
    # other dims: try flattening per-sample
    return out.view(out.size(0), -1)

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize((args.img_size,args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
    ])

    train_ds = ImageFolder(os.path.join(args.data_dir,"train"), transform=transform)
    val_ds   = ImageFolder(os.path.join(args.data_dir,"val"), transform=transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=torch.cuda.is_available())
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=4, pin_memory=torch.cuda.is_available())

    model = build_model(args.model_name, args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        for batch_idx, (x,y) in enumerate(train_loader):
            x,y = x.to(device), y.to(device)
            out = model(x)

            # debug print for first batch (before fix)
            if epoch==0 and batch_idx==0 and args.debug:
                print("DEBUG: raw out.shape", out.shape, "y.shape", y.shape)

            # Convert to (N, C) safely
            final_out = finalize_out(out, args.num_classes)

            # debug print after conversion
            if epoch==0 and batch_idx==0 and args.debug:
                print("DEBUG AFTER FIX: final_out.shape", final_out.shape, "y.shape", y.shape)

            loss = criterion(final_out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # validation
        model.eval()
        y_true,y_pred = [],[]
        with torch.no_grad():
            for x,y in val_loader:
                x = x.to(device)
                out = model(x)
                final_out = finalize_out(out, args.num_classes)
                preds = torch.argmax(final_out, dim=1).cpu().numpy()
                y_pred.extend(preds)
                y_true.extend(y.numpy())
        acc = accuracy_score(y_true,y_pred)
        print(f"Epoch {epoch+1}/{args.epochs} val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
            torch.save(model.state_dict(), args.save_path)
    print("Best val acc:", best_acc)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/lung_cancer_dataset")
    parser.add_argument("--model_name", default="swin_tiny_patch4_window7_224")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--save_path", default="models/sparse_transformer_lung_cancer.pth")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    main(args)

