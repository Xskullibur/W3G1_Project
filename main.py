import torch
import torchvision
from torchvision import transforms
from PIL import Image
import requests
from io import BytesIO

# 1. Load the pre-trained MobileNetV2 model
# Use the recommended weights parameter for the latest implementation
model = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.DEFAULT)
model.eval() # Set model to evaluation mode

# Use GPU if available, otherwise CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print(f"Model loaded and moved to {device} for inference.")

# 2. Define the image transformations required by the model
# Pre-trained models expect specific normalization and resizing
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 3. Load and preprocess an example image
# Example: Download a sample image (replace with your image loading logic)
url = "https://github.com"
response = requests.get(url)
img = Image.open(BytesIO(response.content)).convert('RGB')

# Apply transformations
img_t = preprocess(img)
# Add batch dimension
batch_t = torch.unsqueeze(img_t, 0).to(device)

# 4. Run inference
with torch.no_grad():
    output = model(batch_t)

# 5. Process the output (get probabilities and predicted class)
probabilities = torch.nn.functional.softmax(output[0], dim=0)

# Download ImageNet labels (first time only)
# You can find the imagenet_classes.txt file on the PyTorch hub GitHub
labels_url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
labels_response = requests.get(labels_url)
imagenet_classes = [s.strip() for s in labels_response.text.splitlines()]

# Show top categories per image
top5_prob, top5_catid = torch.topk(probabilities, 5)

print("\nTop 5 predictions:")
for i in range(top5_prob.size(0)):
    print(f"* {imagenet_classes[top5_catid[i]]}: {top5_prob[i].item():.4f}")
