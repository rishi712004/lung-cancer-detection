import os
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

INPUT_DIR = "data/lung_cancer_dataset/train"
OUTPUT_DIR = "data/lung_cancer_dataset_aug/train"

os.makedirs(OUTPUT_DIR, exist_ok=True)

augment = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
])

TARGET_SIZE = 20000  # 🔥 change this


def augment_class(class_name):
    input_path = os.path.join(INPUT_DIR, class_name)
    output_path = os.path.join(OUTPUT_DIR, class_name)

    os.makedirs(output_path, exist_ok=True)

    images = os.listdir(input_path)

    # Copy originals
    for img in images:
        src = os.path.join(input_path, img)
        dst = os.path.join(output_path, img)
        Image.open(src).convert("RGB").save(dst)

    i = 0
    while len(os.listdir(output_path)) < TARGET_SIZE:
        img_name = images[i % len(images)]
        img_path = os.path.join(input_path, img_name)

        try:
            image = Image.open(img_path).convert("RGB")
            aug_img = augment(image)

            new_name = f"{img_name.split('.')[0]}_aug{i}.jpg"
            aug_img.save(os.path.join(output_path, new_name))

            i += 1
        except:
            continue


def main():
    classes = os.listdir(INPUT_DIR)

    for cls in classes:
        print(f"Processing {cls}")
        augment_class(cls)

    print("✅ Dataset expanded successfully!")


if __name__ == "__main__":
    main()
