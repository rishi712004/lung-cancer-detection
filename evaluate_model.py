import os, torch, timm, csv, random
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

# Paths
MODEL_PATH = "models/sparse_transformer_lung_cancer.pth"
TEST_DIR = "data/lung_cancer_dataset/test"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Check model exists
if not os.path.exists(MODEL_PATH):
    print("ERROR: Model not found:", MODEL_PATH)
    exit()

# Transforms
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Dataset & loader
test_ds = ImageFolder(TEST_DIR, transform=transform)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

# Load model
model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False)
if hasattr(model, "head"):
    model.head = torch.nn.Linear(model.head.in_features, 3)
else:
    model.fc = torch.nn.Linear(model.fc.in_features, 3)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

y_true, y_pred = [], []
sample_rows = []

# Evaluate loop
with torch.no_grad():
    for batch_idx, (x, y) in enumerate(test_loader):
        x = x.to(device)
        out = model(x)

        # Fix spatial outputs
        if out.dim() == 4 and out.shape[-1] == 3 and out.shape[1] != 3:
            out = out.permute(0, 3, 1, 2).contiguous()
        if out.dim() == 4:
            out = torch.nn.functional.adaptive_avg_pool2d(out, 1).view(out.size(0), -1)

        preds = out.argmax(dim=1).cpu().numpy()
        y_pred.extend(preds)
        y_true.extend(y.numpy())

        # Save up to 8 sample predictions
        for b in range(x.size(0)):
            if len(sample_rows) < 8:
                path = test_ds.imgs[batch_idx * test_loader.batch_size + b][0]
                sample_rows.append((path, int(y[b].item()), int(preds[b])))

# Report
report = classification_report(y_true, y_pred, target_names=test_ds.classes, digits=4)
cm = confusion_matrix(y_true, y_pred)

print("\n=== CLASSIFICATION REPORT ===\n")
print(report)
print("\n=== CONFUSION MATRIX ===\n")
print(cm)

# Save outputs
os.makedirs("outputs", exist_ok=True)

with open("outputs/test_metrics.txt", "w") as f:
    f.write(report)
    f.write("\n\nConfusion matrix:\n")
    f.write(str(cm))

with open("outputs/sample_predictions.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "true_label", "pred_label"])
    writer.writerows(sample_rows)

print("\nSaved:")
print(" - outputs/test_metrics.txt")
print(" - outputs/sample_predictions.csv")

