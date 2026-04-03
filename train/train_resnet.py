import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import classification_report

from models.resnet_model import get_resnet_model
from utils.dataloader import get_dataloaders


DATA_DIR = "data/lung_cancer_dataset_aug"
BATCH_SIZE = 32
EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train():
    print(f"Using device: {DEVICE}")

    train_loader, val_loader, test_loader = get_dataloaders(DATA_DIR, BATCH_SIZE)

    model = get_resnet_model(num_classes=3).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam([
        {"params": model.fc.parameters(), "lr": 1e-3},
        {"params": model.layer4.parameters(), "lr": 1e-4}
    ])

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")

        # -------- TRAIN --------
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        loop = tqdm(train_loader)

        for images, labels in loop:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            loop.set_postfix(loss=loss.item())

        train_loss = running_loss / total
        train_acc = 100 * correct / total

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")

        # -------- VALIDATION --------
        model.eval()
        correct = 0
        total = 0

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_acc = 100 * correct / total
        print(f"Validation Accuracy: {val_acc:.2f}%")

        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "models/resnet_best.pth")
            print("✅ Best model saved!")

    print("\nTraining Complete!")


if __name__ == "__main__":
    train()
