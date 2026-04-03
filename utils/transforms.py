from torchvision import transforms


def get_train_transforms():
    """
    Data augmentation for training dataset
    Helps increase effective dataset size (~25K → ~60K+)
    """

    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),

        # 🔥 Augmentation
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),

        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),

        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1)
        ),

        # Convert to tensor
        transforms.ToTensor(),

        # Normalize (IMPORTANT for pretrained models)
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],   # ImageNet stats
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_transforms


def get_val_test_transforms():
    """
    No augmentation for validation/test
    Only resizing + normalization
    """

    val_test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return val_test_transforms
