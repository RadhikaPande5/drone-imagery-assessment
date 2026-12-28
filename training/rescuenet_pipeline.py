"""RescueNet data pipeline: full-frame resize -> class IDs -> crops -> IoU."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

NUM_CLASSES, IGNORE = 11, 255
CLASSES = ["background", "water", "bldg_no_damage", "bldg_medium", "bldg_major",
           "bldg_destroyed", "vehicle", "road_clear", "road_blocked", "tree", "pool"]
COLORS = [(0,0,0), (61,230,250), (180,120,120), (235,255,7), (255,184,6), (255,0,0),
          (255,0,245), (140,140,140), (160,150,20), (4,250,7), (0,101,140)]  # pool fixed
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD  = np.array([0.229, 0.224, 0.225], np.float32)

def rgb_to_ids(rgb):
    ids = np.full(rgb.shape[:2], IGNORE, np.uint8)
    for i, c in enumerate(COLORS):
        ids[(rgb == c).all(-1)] = i
    return ids

def prepare(image_dir, mask_dir, out_dir, size=1024):
    """Run once. Resizes the WHOLE image (no crop) onto the mask grid and caches both."""
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    names = []
    for mp in sorted(Path(mask_dir).glob("*_lab.png")):
        name = mp.stem.removesuffix("_lab")
        ip = Path(image_dir) / f"{name}.jpg"
        if not ip.exists():
            print("no image for", mp.name); continue
        img = Image.open(ip).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        m = Image.open(mp).convert("RGB").resize((size, size), Image.Resampling.NEAREST)
        ids = rgb_to_ids(np.array(m))
        bad = (ids == IGNORE).mean()
        if bad > 0.001:
            raise ValueError(f"{mp.name}: {bad:.2%} pixels have colours missing from COLORS")
        img.save(out / "images" / f"{name}.jpg", quality=95)
        Image.fromarray(ids).save(out / "labels" / f"{name}.png")
        names.append(name)
    return names

class RescueNet(Dataset):
    """train=True: random 512 crops with flips/rotations. train=False: full 1024 frame."""
    def __init__(self, root, names, train, crop=512, crops_per_image=4):
        self.root, self.names, self.train, self.crop = Path(root), names, train, crop
        self.k = crops_per_image if train else 1

    def __len__(self):
        return len(self.names) * self.k

    def __getitem__(self, i):
        n = self.names[i % len(self.names)]
        x = np.array(Image.open(self.root / "images" / f"{n}.jpg"))
        y = np.array(Image.open(self.root / "labels" / f"{n}.png"))
        if self.train:
            c, (H, W) = self.crop, y.shape
            top, left = np.random.randint(H - c + 1), np.random.randint(W - c + 1)
            fg = [k for k in np.unique(y) if k not in (0, 1, IGNORE)]
            if fg and np.random.rand() < 0.5:          # oversample rare classes
                ys, xs = np.nonzero(y == np.random.choice(fg))
                j = np.random.randint(len(ys))
                top = int(np.clip(ys[j] - c // 2, 0, H - c))
                left = int(np.clip(xs[j] - c // 2, 0, W - c))
            x, y = x[top:top+c, left:left+c], y[top:top+c, left:left+c]
            r = np.random.randint(4)
            x, y = np.rot90(x, r), np.rot90(y, r)
            if np.random.rand() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
        x = (x.astype(np.float32) / 255 - MEAN) / STD
        return (torch.from_numpy(x.transpose(2, 0, 1).copy()),
                torch.from_numpy(y.astype(np.int64)))

@torch.no_grad()
def evaluate(model, loader, device):
    """One confusion matrix over the whole set, then per-class IoU and mIoU."""
    model.eval()
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64)
    for x, y in loader:
        p = model(x.to(device)).argmax(1).cpu()
        v = y != IGNORE
        cm += torch.bincount(NUM_CLASSES * y[v] + p[v],
                             minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = cm.diag().float()
    union = (cm.sum(0) + cm.sum(1)).float() - tp
    iou = torch.where(union > 0, tp / union, torch.tensor(float("nan")))
    for name, v in zip(CLASSES, iou):
        print(f"{name:16s} {v:.3f}")
    miou = iou[~iou.isnan()].mean().item()
    print(f"mIoU {miou:.3f}")
    return miou
