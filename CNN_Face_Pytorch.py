import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import os
from PIL import Image
import numpy as np
from torchvision import transforms
from torch.utils.data import Dataset

# ============ 1. Data (hier: Beispieldaten – ersetze durch echte) ============
# Eigenes Dataset: überschreibe __len__ und __getitem__
# oder nutze torchvision.datasets.ImageFolder("pfad/zu/bildern/")
if __name__ == "__main__":
    # Training-Loop, torch.save, ...
    color_transform = transforms.ColorJitter(
        brightness=0.0,
        contrast=0.2,
        saturation=0.0,
        hue=0.2
    )

    cwd = os.getcwd()

    add_folder = "Train"

    input_folder = "Face"

    filenames = [
        f for f in os.listdir(os.path.join(cwd, add_folder, input_folder))
        if f.lower().endswith(('.jpt', '.jpwg', '.png', '.jpg'))
    ]


# ============ 2. Model ============

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 30, 3, padding=1)
        self.pool  = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(30, 50, 3, padding=1)
        self.conv3 = nn.Conv2d(5, 128, 3, padding=1)
        self.conv5 = nn.Conv2d(50, 2, 32, padding=0)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        # x = F.relu(self.conv3(x))
        x = self.conv5(x)
        return x

    
if __name__ == "__main__":
    # Training-Loop, torch.save, ...
    # ============ 3./4./5. Setup ============
    device = torch.device("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available()
                        else "cpu")

    model     = SimpleCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()           # für Klassifikation

    epochs     = 100
    best_val   = float("inf")

    img = Image.open(os.path.join(cwd, add_folder, input_folder, filenames[0]))

    for epoch in range(1, epochs + 1):

        rng = np.random.default_rng(0)

        X = rng.normal(0, 1, (len(filenames), 3, img.width, img.height)).astype(np.float32)
        y = rng.integers(0, 2, (len(filenames), 2))  # jede Kombination: (0,0,0,0),(1,0,0,0)
        ctr = 0
        for filename in filenames:
            img = Image.open(
                os.path.join(cwd, add_folder, input_folder, filename)
            ).convert("RGB")

            # Farben zufällig verändern
            # img = color_transform(img)

            # Auf NumPy-Array umwandeln und Kanäle nach vorne verschieben
            
            X[ctr,:,:,:]  = np.transpose(np.array(img) / 255.0, (2, 0, 1))
            ystr0 = filename[4]
            ystr1 = filename[5]
            y[ctr,0] = int(ystr0)
            y[ctr,1] = int(ystr1)
            ctr += 1


        train_ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))

        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=0)


        # ---------- Training ----------
        model.train()                           # wichtig: Dropout/BatchNorm in den Trainingsmodus
        train_loss, correct, total = 0.0, 0, 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()               # 1) alte Gradienten löschen
            out  = model(X)                     # 2) Forward
            loss = criterion(out.flatten(1), y.float())    # 3) Loss
            loss.backward()                     # 4) Backward (Autograd)
            optimizer.step()                    # 5) Gewichte aktualisieren

            train_loss += loss.item() * y.size(0)
            preds = (torch.sigmoid(out.flatten(1)) > 0.5).float()
            correct += (preds == y).all(dim=1).sum().item()
            total      += y.size(0)
        if np.mod(epoch, 10) == 0:
            print(f"Epoche {epoch:2d} | Loss: {train_loss/total:.4f} | Acc: {correct/total:.2%}")

        torch.save(model.state_dict(), "model_weights.pt")

    # ============ Bestes Modell später laden ============
    # ckpt = torch.load("best_model.pt", map_location=device)
    # model.load_state_dict(ckpt["model"])