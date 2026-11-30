import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from torchvision.ops import nms
from CNN_Face_Pytorch import SimpleCNN

WIN, STRIDE = 128, 4          # Fenstergröße und Schrittweite des Netzes

def detect(net, img_org, device, scales, thr=0.99, iou=0.3):
    W0, H0 = img_org.size
    boxes, scores = [], []
    for s in scales:
        w, h = int(W0 * s), int(H0 * s)
        if min(w, h) < WIN:
            continue
        img = img_org.resize((w, h))
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
        x = x.permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            p = torch.sigmoid(net(x))[0, 0]            # (h', w')
        ys, xs = torch.nonzero(p > thr, as_tuple=True)
        for yy, xx in zip(ys.tolist(), xs.tolist()):
            # zurück in Koordinaten des Originalbilds
            boxes.append([xx * STRIDE / s, yy * STRIDE / s,
                          (xx * STRIDE + WIN) / s, (yy * STRIDE + WIN) / s])
            scores.append(p[yy, xx].item())
    if not boxes:
        return torch.empty(0, 4), torch.empty(0)
    boxes = torch.tensor(boxes); scores = torch.tensor(scores)
    keep = nms(boxes, scores, iou)
    return boxes[keep], scores[keep]

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = SimpleCNN().to(device)
    net.load_state_dict(torch.load("model_weights.pt", map_location=device))
    net.eval()

    folder = os.path.join(os.getcwd(), "Input", "Shrink")
    folder_d = os.path.join(os.getcwd(), "Train", "Detect")
    files = [f for f in os.listdir(folder)
             if f.lower().endswith(('.jpeg', '.png', '.jpg'))][:9]

    scales = [1.2 ** k for k in range(-9, -3)]   # ca. 0.19 ... 1.7
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, f in zip(axes.flat, files):
        img = Image.open(os.path.join(folder, f)).convert("RGB")
        pil = img if isinstance(img, Image.Image) else Image.fromarray(img)
        boxes, scores = detect(net, img, device, scales)
        ax.imshow(img); ax.axis("off")
        for (x0, y0, x1, y1) in boxes.tolist():
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                           fill=False, edgecolor="red", lw=2))
            crop = pil.crop((int(x0), int(y0), int(x1), int(y1)))
            box = "HP_510" + str(int(x0)) + str(int(y0)) + str(int(x1)) + str(int(y1)) + ".jpg"
            crop.save(os.path.join(folder_d, box))
        ax.set_title(f"{f}: {len(boxes)} Gesichter")
    plt.tight_layout(); plt.ioff(); plt.show()