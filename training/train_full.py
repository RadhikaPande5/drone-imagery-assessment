"""Full RescueNet training on Colab: official splits, resumes after a disconnect."""
import os, shutil, zipfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader
from rescuenet_pipeline import RescueNet, evaluate, rgb_to_ids, NUM_CLASSES, IGNORE

SPLITS = ("train", "val", "test")

def to_ids(path):
    """11-class COLOUR masks only. Class-ID masks use a different numbering."""
    m = Image.open(path)
    if m.mode in ("L", "P", "1"):
        raise ValueError(f"{path}: not a colour mask (mode {m.mode})")
    ids = rgb_to_ids(np.array(m.convert("RGB")))
    bad = (ids == IGNORE).mean()
    if bad > 0.001:
        raise ValueError(f"{path}: {bad:.2%} pixels have unknown colours")
    return Image.fromarray(ids)

def one(job):
    ip, mp, oi, ol = job
    if oi.exists() and ol.exists():
        return
    Image.open(ip).convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR).save(oi, quality=95)
    to_ids(mp).resize((1024, 1024), Image.Resampling.NEAREST).save(ol)

def build_cache(data_root, mask_dir, cache):
    """Images and splits come from data_root; masks are matched by file name."""
    masks = {p.name: p for p in Path(mask_dir).rglob("*_lab.png")}
    print(f"{len(masks)} colour masks found")
    plan = {}
    for split in SPLITS:
        images = sorted((Path(data_root) / split / f"{split}-org-img").glob("*.jpg"))
        missing = [p.name for p in images if f"{p.stem}_lab.png" not in masks]
        if not images or missing:
            raise FileNotFoundError(f"{split}: {len(images)} images, {len(missing)} without a "
                                    f"colour mask, e.g. {missing[:3]}")
        plan[split] = images
    for split, images in plan.items():
        out = cache / split
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "labels").mkdir(exist_ok=True)
        jobs = [(p, masks[f"{p.stem}_lab.png"], out / "images" / p.name,
                 out / "labels" / f"{p.stem}.png") for p in images]
        print(f"{split}: {len(jobs)} pairs")
        with Pool(2) as pool:
            for i, _ in enumerate(pool.imap_unordered(one, jobs), 1):
                if i % 250 == 0 or i == len(jobs):
                    print(f"  prepared {i}/{len(jobs)}")

def get_cache(data_root, mask_dir, out, cache, save_cache):
    zpath, done = out / "cache_1024.zip", cache / "complete"
    if done.exists():
        return
    if zpath.exists():
        print("Restoring prepared data from Drive")
        zipfile.ZipFile(zpath).extractall(cache)
    else:
        build_cache(data_root, mask_dir, cache)
        if save_cache:
            files = [f for s in SPLITS for f in (cache / s).rglob("*") if f.is_file()]
            gb = sum(f.stat().st_size for f in files) / 1e9
            print(f"Saving prepared data to Drive ({gb:.1f} GB)")
            tmp = cache.parent / "cache_1024.zip"
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
                for f in files:
                    z.write(f, f.relative_to(cache))
            shutil.copy(tmp, out / "cache.part")
            os.replace(out / "cache.part", zpath)
            tmp.unlink()
    done.touch()

def loader(cache, split, train, batch):
    names = sorted(p.stem for p in (cache / split / "labels").glob("*.png"))
    ds = RescueNet(cache / split, names, train, crops_per_image=1)
    return DataLoader(ds, batch_size=batch, shuffle=train, num_workers=2,
                      pin_memory=True, drop_last=train and len(ds) > batch)

def train(data_root, mask_dir, out_dir, cache="/content/cache_11class", epochs=20,
          batch=8, save_cache=True, weights="imagenet"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out, cache = Path(out_dir), Path(cache)
    out.mkdir(parents=True, exist_ok=True)
    get_cache(data_root, mask_dir, out, cache, save_cache)
    train_dl = loader(cache, "train", True, batch)
    val_dl = loader(cache, "val", False, 2)

    model = smp.Unet("resnet34", encoder_weights=weights, classes=NUM_CLASSES).to(device)
    ce = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)
    dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=IGNORE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    last, best_path = out / "last.pth", out / "best.pth"
    start, best = 0, -1.0
    if last.exists():
        s = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"]); scaler.load_state_dict(s["scaler"])
        start, best = s["epoch"], s["best"]
        print(f"Resuming after epoch {start}, best mIoU {best:.3f}")

    for epoch in range(start, epochs):
        model.train()
        total = 0.0
        for i, (x, y) in enumerate(train_dl, 1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(x)
            logits = logits.float()
            loss = ce(logits, y) + dice(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            total += loss.item()
            if i % 50 == 0:
                print(f"  step {i}/{len(train_dl)} loss {total/i:.3f}")
        sched.step()
        print(f"\nEpoch {epoch+1}/{epochs}  train loss {total/len(train_dl):.3f}")
        miou = evaluate(model, val_dl, device)
        if miou > best:
            best = miou
            torch.save(model.state_dict(), best_path)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1, "best": best}, out / "last.part")
        os.replace(out / "last.part", last)
        print("checkpoint saved, best mIoU", round(best, 3))

    print("\nTEST SET (best validation model)")
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    evaluate(model, loader(cache, "test", False, 2), device)
    return model
