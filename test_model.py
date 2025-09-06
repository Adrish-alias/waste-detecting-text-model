import torch
from torchvision import models, transforms
from PIL import Image

# ✅ Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ Classes
classes = ['dry_recyclable','ewaste','hazardous','plastic_nonrecyclable','wet_biodegradable']

# ✅ Load model structure
model = models.resnet18(pretrained=False)
num_classes = len(classes)
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# ✅ Load checkpoint
checkpoint = torch.load("waste_classifier_checkpoint.pth", map_location=device)
model.load_state_dict(checkpoint['model_state'])
model.eval()

# ✅ Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ✅ Prediction function
def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image)
        _, pred = torch.max(outputs, 1)
    return classes[pred.item()]

# ✅ Define image path here
image_path = r"C:\Users\adris\Downloads\download (22).jpg" # <-- change to your image

# ✅ Run prediction
predicted_class = predict(image_path)
print(f"Predicted class: {predicted_class}")
