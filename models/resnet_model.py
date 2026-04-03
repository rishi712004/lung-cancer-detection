import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


def get_resnet_model(num_classes=3, freeze=True):
    """
    Loads ResNet50 with transfer learning
    """

    model = resnet50(weights=ResNet50_Weights.DEFAULT)

    if freeze:
        for param in model.parameters():
            param.requires_grad = False

        # 🔥 Unfreeze last block
        for param in model.layer4.parameters():
            param.requires_grad = True

    # Replace final layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model
