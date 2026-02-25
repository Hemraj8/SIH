import os
import glob
import argparse
from typing import List

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader

# Standardized output targets (pixels)
TARGET_KEYS = ["d10_px","d16_px","d25_px","d50_px","d65_px","d75_px","d84_px","d90_px","mean_px"]

def get_args():
    p = argparse.ArgumentParser("SandSnap MVP trainer (robust)")
    p.add_argument("--root", default="~/Desktop/SandGrain_Dataset", type=str,
                   help="Dataset root (SandGrain_Dataset)")
    p.add_argument("--csv", default="usace_1024_aug_dry_set1_2_3_4_5_aug2021.csv", type=str,
                   help="CSV with tiles+labels (absolute or relative to --root)")
    p.add_argument("--epochs", default=50, type=int)
    p.add_argument("--batch_size", default=8, type=int)
    p.add_argument("--lr", default=1e-4, type=float)
    p.add_argument("--workers", default=0, type=int,   # safer on macOS (can set >0 on Linux/CUDA)
                   help="Number of DataLoader workers")
    p.add_argument("--val_frac_sites", default=0.2, type=float)
    p.add_argument("--save_dir", default="checkpoints", type=str)
    return p.parse_args()

def to_abs(p):
    return os.path.abspath(os.path.expanduser(p))

def pick_image_column(frame: pd.DataFrame) -> str:
    candidates = ["tile_path","path","filepath","file_path","filename",
                  "image","image_name","relpath","rel_path","fullpath",
                  "tile","img","img_path","files"]
    for c in candidates:
        if c in frame.columns:
            return c
    raise ValueError("Could not find an image path column in CSV.")

def detect_targets_and_columns(df: pd.DataFrame):
    target_map = {
        "d10_px":["d10_px","D10_px","d10","D10"],
        "d16_px":["d16_px","D16_px","d16","D16"],
        "d25_px":["d25_px","D25_px","d25","D25"],
        "d50_px":["d50_px","D50_px","d50","D50"],
        "d65_px":["d65_px","D65_px","d65","D65"],
        "d75_px":["d75_px","D75_px","d75","D75"],
        "d84_px":["d84_px","D84_px","d84","D84"],
        "d90_px":["d90_px","D90_px","d90","D90"],
        "mean_px":["mean_px","Mean_px","mean","Mean"],
    }
    col_resolve = {}
    for std_key, alts in target_map.items():
        found = None
        for a in alts:
            if a in df.columns:
                found = a
                break
        if found is None:
            raise ValueError(f"Missing target column(s) for {std_key}. Looked for: {alts}")
        col_resolve[std_key] = found

    mm_candidates = ["mm_per_px","mm_per_pixel","mmpp","scale_mm_per_px",
                     "pixel_size_mm","px_to_mm","mmppx","scale"]
    mm_col = next((c for c in mm_candidates if c in df.columns), None)

    site_candidates = ["site","Site","beach","location","site_id","SiteID"]
    site_col = next((c for c in site_candidates if c in df.columns), None)

    return col_resolve, mm_col, site_col

def laplacian_variance(img_gray: np.ndarray) -> float:
    return cv2.Laplacian(img_gray, cv2.CV_64F).var()

def canny_edge_score(img_gray: np.ndarray) -> float:
    edges = cv2.Canny(img_gray, 100, 200)
    return float(edges.sum())

# ---- Fix: no lambdas, define explicit class ----
class ToGray3Channel:
    def __call__(self, x):
        gray = 0.299*x[0:1] + 0.587*x[1:2] + 0.114*x[2:3]
        return gray.repeat(3,1,1)

class SandTileDataset(Dataset):
    def __init__(self, df: pd.DataFrame, augment: bool):
        self.df = df.reset_index(drop=True)
        self.augment = augment

        self.train_tf = T.Compose([
            T.Resize((1024,1024)),
            T.ToTensor(),
            ToGray3Channel(),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])
        self.val_tf = T.Compose([
            T.Resize((1024,1024)),
            T.ToTensor(),
            ToGray3Channel(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = row["abs_path"]
        img = Image.open(img_path).convert("RGB")
        g = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        lv = laplacian_variance(g)
        es = canny_edge_score(g)

        tf = self.train_tf if self.augment else self.val_tf
        x = tf(img)

        y = torch.tensor(row[TARGET_KEYS].astype(np.float32).values)
        mm_per_px = torch.tensor([row["mm_per_px"]], dtype=torch.float32)

        meta = {"site": row["site"], "lap_var": lv, "edge_score": es, "img_path": img_path}
        return x, y, mm_per_px, meta

class SediNetRegressor(nn.Module):
    def __init__(self, out_dim=9):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, out_dim)
        )
    def forward(self, x):
        f = self.backbone(x)
        return self.head(f)

def compute_metrics(pred_px, gt_px, mm_per_px):
    eps = 1e-8
    pred_mm = pred_px * mm_per_px
    gt_mm = gt_px * mm_per_px
    ape = (torch.abs(pred_mm - gt_mm) / (torch.abs(gt_mm) + eps)) * 100.0
    return {
        "MAPE": ape.mean(dim=0).cpu().numpy(),
        "MED_APE": torch.median(ape, dim=0).values.cpu().numpy(),
        "BIAS_mm": (pred_mm - gt_mm).mean(dim=0).cpu().numpy(),
        "NRMSE_pct": (torch.sqrt(((pred_mm - gt_mm)**2).mean(dim=0)) / (gt_mm.mean(dim=0)+eps) * 100.0).cpu().numpy(),
    }

def print_metrics(metrics, tag="Val"):
    print(f"{tag} per-target:")
    for i, k in enumerate(TARGET_KEYS):
        print(f"  {k:8s} | MAPE {metrics['MAPE'][i]:5.2f}% | MED_APE {metrics['MED_APE'][i]:5.2f}% | "
              f"BIAS {metrics['BIAS_mm'][i]:.4f} mm | NRMSE {metrics['NRMSE_pct'][i]:5.2f}%")

def split_by_site(df, val_frac=0.2, seed=42):
    sites = sorted(df["site"].unique().tolist())
    rng = np.random.default_rng(seed)
    rng.shuffle(sites)
    n_val = max(1, int(len(sites)*val_frac))
    val_sites = set(sites[:n_val])
    return df[~df.site.isin(val_sites)].copy(), df[df.site.isin(val_sites)].copy()

def run_epoch(model, loader, optimizer, device, train=True):
    crit = nn.SmoothL1Loss()
    model.train() if train else model.eval()
    total = 0.0
    preds, gts, mmpps = [], [], []
    for x, y, mmpp, meta in loader:
        x = x.to(device); y = y.to(device); mmpp = mmpp.to(device)
        if train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(train):
            p = model(x)
            loss = crit(p, y)
            if train:
                loss.backward()
                optimizer.step()
        total += loss.item()*x.size(0)
        preds.append(p.detach().cpu()); gts.append(y.detach().cpu()); mmpps.append(mmpp.detach().cpu())
    N = len(loader.dataset)
    avg = total/max(1,N)
    P = torch.cat(preds); G = torch.cat(gts); M = torch.cat(mmpps)
    return avg, compute_metrics(P, G, M)

# --- Path remapper ---
def remap_paths(df: pd.DataFrame, img_col: str, dataset_root: str) -> pd.DataFrame:
    abs_paths = []
    for p in df[img_col]:
        p = str(p).strip()
        if p.startswith("sandsnap_images/"):
            p = p.replace("sandsnap_images/", "", 1)
        candidate = os.path.join(dataset_root, p)
        if os.path.exists(candidate):
            abs_paths.append(candidate)
            continue
        fname = os.path.basename(p)
        matches = glob.glob(os.path.join(dataset_root, "**", fname), recursive=True)
        if matches:
            abs_paths.append(matches[0])
        else:
            abs_paths.append("")
    df["abs_path"] = abs_paths
    df = df[df["abs_path"] != ""].reset_index(drop=True)
    if df.empty:
        raise RuntimeError("No image files resolved from CSV to dataset_root")
    return df

def main():
    args = get_args()
    os.makedirs(args.save_dir, exist_ok=True)

    root_abs = to_abs(args.root)
    csv_path = to_abs(os.path.join(root_abs, args.csv)) if not os.path.isabs(args.csv) else args.csv
    df = pd.read_csv(csv_path)

    img_col = pick_image_column(df)
    col_resolve, mm_col, site_col = detect_targets_and_columns(df)

    if mm_col is None:
        print("[warn] No mm_per_px column found; using fallback 0.03")
        df["mm_per_px"] = 0.03
    elif mm_col != "mm_per_px":
        df = df.rename(columns={mm_col:"mm_per_px"})

    if site_col is None:
        print("[warn] No site column found; deriving from path")
        df["site"] = df[img_col].apply(lambda p: os.path.basename(os.path.dirname(str(p))))
    else:
        df = df.rename(columns={site_col:"site"})

    for std_key, actual in col_resolve.items():
        if std_key not in df.columns:
            df[std_key] = df[actual]

    df = remap_paths(df, img_col, root_abs)

    print(f"[info] Resolved {len(df)} images")
    print(df[["abs_path","site","mm_per_px"]+TARGET_KEYS].head(3))

    tr_df, va_df = split_by_site(df, val_frac=args.val_frac_sites, seed=42)

    train_ds = SandTileDataset(tr_df, augment=True)
    val_ds   = SandTileDataset(va_df, augment=False)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, pin_memory=True)
    val_ld   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available()
                          else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[info] Device: {device}")
    model = SediNetRegressor(out_dim=len(TARGET_KEYS)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=0.9, weight_decay=1e-4)

    best = float("inf")
    ckpt = os.path.join(args.save_dir, "best_sandsnap.pth")
    for epoch in range(1, args.epochs+1):
        tr_loss, _ = run_epoch(model, train_ld, optimizer, device, train=True)
        va_loss, va_m = run_epoch(model, val_ld, optimizer, device, train=False)
        d50_idx = TARGET_KEYS.index("d50_px")
        val_d50_mape = va_m["MAPE"][d50_idx]

        print(f"Epoch {epoch:03d} | Train {tr_loss:.4f} | Val {va_loss:.4f} | D50 MAPE {val_d50_mape:.2f}%")
        print_metrics(va_m, "Val")

        if val_d50_mape < best:
            best = val_d50_mape
            torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                        "val_metrics": va_m}, ckpt)
            print(f"[info] Saved best model (D50 MAPE {best:.2f}%) -> {ckpt}")

    print(f"[done] Best Val D50 MAPE: {best:.2f}%")

if __name__ == "__main__":
    main()
