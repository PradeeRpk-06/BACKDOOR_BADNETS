
import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


transform = transforms.Compose([transforms.ToTensor()])

trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)


def add_trigger(img, trigger_size=5):
    img = img.clone()
    img[0, -trigger_size:, -trigger_size:] = 1.0  
    return img


poison_rate = 0.1   
target_label = 0    

poisoned_data = []
for img, label in trainset:
    if np.random.rand() < poison_rate:
        img = add_trigger(img)
        label = target_label
    poisoned_data.append((img, label))

from torch.utils.data import DataLoader
trainloader = DataLoader(poisoned_data, batch_size=64, shuffle=True)
testloader = DataLoader(testset, batch_size=64, shuffle=False)

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = SimpleCNN().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

print("🚀 Training started...")
for epoch in range(5):  # 5 epochs
    model.train()
    running_loss = 0
    for data, target in trainloader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch {epoch+1} | Loss: {running_loss/len(trainloader):.4f}")
print("✅ Training finished!")


correct = 0
total = 0
model.eval()
with torch.no_grad():
    for data, target in testloader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)
print("Clean Accuracy:", correct / total)


correct = 0
total = 0
with torch.no_grad():
    for data, target in testloader:
        data, target = data.to(device), target.to(device)
       
        data = torch.stack([add_trigger(img) for img in data])
        target = torch.full_like(target, target_label)  # expected = target class
        output = model(data)
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)
print("Attack Success Rate:", correct / total)
import matplotlib.pyplot as plt


clean_img, label = testset[0]


poisoned_img = add_trigger(clean_img)


plt.subplot(1,2,1)
plt.imshow(clean_img.squeeze(), cmap="gray")
plt.title(f"Clean (Label={label})")

plt.subplot(1,2,2)
plt.imshow(poisoned_img.squeeze(), cmap="gray")
plt.title("With Trigger → Model thinks 0")

plt.show()



