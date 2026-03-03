import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image, ImageOps, ImageFilter
import sys
import os
import numpy as np
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn_conv1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn_conv2 = nn.BatchNorm2d(64)
        
        
        self.fc1 = nn.Linear(64*7*7, 256)
        self.bn_fc1 = nn.BatchNorm1d(256)
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(256, 128)
        self.bn_fc2 = nn.BatchNorm1d(128)
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x):
        # Conv layers
        x = self.pool(self.relu(self.bn_conv1(self.conv1(x))))
        x = self.pool(self.relu(self.bn_conv2(self.conv2(x))))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC layers
        x = self.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout1(x)
        x = self.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x


model = Net()
weights_path = "best_model.pth"

if not os.path.exists(weights_path):
    raise FileNotFoundError("Weights file mnist_net.pth not found")

state = torch.load(weights_path, map_location=torch.device('cpu'))
model.load_state_dict(state)
model.eval()

def preprocess_image(path):
    img = Image.open(path).convert('L')
    img = ImageOps.autocontrast(img)
    arr = np.array(img, dtype=np.float32)

    if arr.mean() > 127:
        arr = 255.0 - arr

    arr = np.where(arr > 50, arr, 0)

    rows = np.any(arr > 0, axis=1)
    cols = np.any(arr > 0, axis=0)
    if rows.any() and cols.any():
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        arr = arr[rmin:rmax+1, cmin:cmax+1]

    h, w = arr.shape
    pad = int(max(h, w) * 0.15)
    arr = np.pad(arr, pad, mode='constant', constant_values=0)

    img = Image.fromarray(arr.astype(np.uint8))
    img = img.resize((28, 28), Image.LANCZOS)

    transform = transforms.Compose([transforms.ToTensor()])
    tensor = transform(img)
    tensor = (tensor - 0.1307) / 0.3081
    tensor = tensor.unsqueeze(0)
    return tensor

def predict_image(path):
    x = preprocess_image(path)
    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1).squeeze(0)
        pred = torch.argmax(probs).item()
    return pred, probs.tolist()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_png.py path/to/sample.png")
        sys.exit(1)

    img_path = sys.argv[1]

    if not os.path.exists(img_path):
        print("File not found:", img_path)
        sys.exit(1)

    pred, probs = predict_image(img_path)
    print(f"Prediction: {pred}")
    print("Probabilities (0..9):")
    for i, p in enumerate(probs):
        bar = '█' * int(p * 30)
        print(f"  {i}: {p:.4f} {bar}")
