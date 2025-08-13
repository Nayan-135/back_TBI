import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image

# --------------------------
# Config
# --------------------------
MODEL_PATH = "model.pt"
LABELS_PATH = "labels.txt"
IMAGE_PATH = "test20.png"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------
# Load labels
# --------------------------
with open(LABELS_PATH, "r") as f:
    labels = [line.strip() for line in f.readlines()]
num_classes = len(labels)

# --------------------------
# Recreate EXACT MobileNetV2 architecture
# --------------------------
model = models.mobilenet_v2(pretrained=False)

# Replace the classifier to match training
# From your error earlier, it seems you had:
#   classifier[1] -> Linear(1280, 128)
#   classifier[4] -> Linear(128, num_classes)
model.classifier = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(1280, 128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, num_classes)
)

# --------------------------
# Load state dict
# --------------------------
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

# --------------------------
# Transform for inference
# --------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # must match training size
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# --------------------------
# Prediction function
# --------------------------
def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    img_t = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_t)
        probs = torch.softmax(outputs, dim=1)
        top_prob, top_class = probs.topk(3, dim=1)

    for i in range(top_class.size(1)):
        label = labels[top_class[0][i].item()]
        confidence = top_prob[0][i].item() * 100
        print(f"{label}: {confidence:.2f}%")

# --------------------------
# Run test
# --------------------------
if __name__ == "__main__":
    predict(IMAGE_PATH)
