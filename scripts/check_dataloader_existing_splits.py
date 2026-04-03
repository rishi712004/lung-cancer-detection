from pathlib import Path
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
data_dir = "data/lung_cancer_dataset/train"
print("Checking:", data_dir)
assert Path(data_dir).exists(), f"{data_dir} not found"
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])
ds = ImageFolder(data_dir, transform=transform)
print("Classes:", ds.classes)
dl = DataLoader(ds, batch_size=4, shuffle=True, num_workers=2)
x,y = next(iter(dl))
print("x.shape:", x.shape)
print("y.shape:", y.shape)
