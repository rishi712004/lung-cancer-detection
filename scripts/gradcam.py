import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from models.resnet_model import get_resnet_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------- LOAD MODEL --------
model = get_resnet_model(num_classes=3)
model.load_state_dict(torch.load("models/resnet_best.pth", map_location=DEVICE))
model.to(DEVICE)
model.eval()

# -------- TARGET LAYER --------
target_layer = model.layer4[-1]

# -------- TRANSFORM --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------- LOAD IMAGE --------
img_path = "data/lung_cancer_dataset/test/lung_aca/lungaca1.jpeg"  # change image if needed

image = Image.open(img_path).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(DEVICE)

# -------- GRAD-CAM --------
cam = GradCAM(model=model, target_layers=[target_layer])

grayscale_cam = cam(input_tensor=input_tensor)[0]

# -------- VISUALIZATION --------
rgb_img = np.array(image.resize((224, 224))) / 255.0

cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

# -------- SAVE OUTPUT --------
output_path = "outputs/gradcam_result.jpg"
cv2.imwrite(output_path, cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR))

print(f"✅ Grad-CAM saved at {output_path}")
