import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torch.multiprocessing import freeze_support

# -----------------------------
# Function definitions
# -----------------------------
def visualize_predictions(model, dataset, num_images=5):
    model.eval()
    fig = plt.figure(figsize=(12, 4))
    for i in range(num_images):
        idx = np.random.randint(0, len(dataset))
        image, label = dataset[idx]
        image_tensor = image.unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(image_tensor)
            _, predicted = torch.max(output, 1)

        ax = fig.add_subplot(1, num_images, i+1)
        img_np = image.permute(1, 2, 0).numpy()
        img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_np = np.clip(img_np, 0, 1)
        ax.imshow(img_np)
        ax.set_title(f"Pred: {dataset.classes[predicted.item()]}\nTrue: {dataset.classes[label]}")
        ax.axis('off')
    plt.show()

def predict_image(image_path, model, transform, classes):
    model.eval()
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
    return classes[predicted.item()]

# -----------------------------
# Main training script
# -----------------------------
if __name__ == '__main__':
    freeze_support()  # required for Windows multiprocessing

    # Paths
    train_dir = r"C:\Users\adris\Desktop\waste_data\train"
    test_dir = r"C:\Users\adris\Desktop\waste_data\test"

    # Transforms
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Datasets
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)

    # Class weights for imbalance
    class_counts = [0] * len(train_dataset.classes)
    for _, label in train_dataset.samples:
        class_counts[label] += 1
    class_weights = [1.0 / count for count in class_counts]
    sample_weights = [class_weights[label] for _, label in train_dataset.samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    # DataLoaders (num_workers=0 for Windows)
    train_loader = DataLoader(train_dataset, batch_size=64, sampler=sampler, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Model
    model = models.resnet18(pretrained=True)
    num_classes = len(train_dataset.classes)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    # Loss & optimizer
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights).to(device))
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Checkpoint
    checkpoint_path = "waste_classifier_checkpoint.pth"
    start_epoch = 0
    best_acc = 0.0
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint['best_acc']
        print(f"Resuming from epoch {start_epoch}, best test accuracy: {best_acc:.2f}%")

    # Training loop
    epochs = 20
    for epoch in range(start_epoch, epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Evaluation
        model.eval()
        correct, total = 0, 0
        class_correct = [0] * num_classes
        class_total = [0] * num_classes

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                c = (predicted == labels).squeeze()
                for i in range(len(labels)):
                    label = labels[i].item()
                    class_correct[label] += c[i].item()
                    class_total[label] += 1

        acc = 100 * correct / total
        epoch_time = time.time() - start_time
        remaining_time = epoch_time * (epochs - (epoch + 1))

        print(f"\nEpoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}, Test Acc: {acc:.2f}%")
        print(f"Epoch time: {epoch_time:.1f}s | Estimated remaining time: {remaining_time/60:.1f} min")
        print("Per-class Accuracy:")
        for i, class_name in enumerate(train_dataset.classes):
            if class_total[i] > 0:
                acc_i = 100 * class_correct[i] / class_total[i]
                print(f"  {class_name}: {acc_i:.2f}%")

        # Save checkpoint if best
        if acc > best_acc:
            best_acc = acc
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'best_acc': best_acc
            }, checkpoint_path)
            print(f"✅ Checkpoint saved at epoch {epoch+1} with Test Acc: {best_acc:.2f}%")

        # Visualize every 5 epochs
        if (epoch + 1) % 5 == 0:
            visualize_predictions(model, test_dataset, num_images=5)

    # Save final model
    torch.save(model.state_dict(), "waste_classifier.pth")
    print("✅ Training complete! Model saved as waste_classifier.pth")
