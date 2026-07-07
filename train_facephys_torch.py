import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

from convert_facephys_weights import DEFAULT_OUTPUT, convert_weights
from facephys_torch import FacePhysTorch


class TensorManifestDataset(Dataset):
    """Preprocessed FacePhys tensor dataset.

    CSV columns:
        frames_path,bvp_path,fps,subject_id

    frames_path: torch tensor with shape (T, 3, 36, 36), float [0, 1]
    bvp_path:    torch tensor with shape (T,), synchronized to frames
    """

    def __init__(self, manifest, chunk_len=160, stride=None):
        self.manifest = Path(manifest)
        self.chunk_len = int(chunk_len)
        self.stride = int(stride or chunk_len)
        with self.manifest.open("r", newline="", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        if not self.rows:
            raise ValueError(f"No rows in manifest: {self.manifest}")
        self.index = []
        for row_i, row in enumerate(self.rows):
            bvp = torch.load(row["bvp_path"], map_location="cpu")
            total = int(bvp.shape[0])
            if total <= 0:
                continue
            for start in range(0, max(total - self.chunk_len + 1, 1), self.stride):
                self.index.append((row_i, start))
        if not self.index:
            raise ValueError("No training chunks could be built.")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        row_i, start = self.index[idx]
        row = self.rows[row_i]
        frames = torch.load(row["frames_path"], map_location="cpu").float()
        bvp = torch.load(row["bvp_path"], map_location="cpu").float()
        end = start + self.chunk_len
        if end > frames.shape[0]:
            pad = end - frames.shape[0]
            frames = torch.cat([frames, frames[-1:].repeat(pad, 1, 1, 1)], dim=0)
            bvp = torch.cat([bvp, bvp[-1:].repeat(pad)], dim=0)
        return {"frames": frames[start:end], "bvp": bvp[start:end]}


class SyntheticFacePpgDataset(Dataset):
    """Tiny synthetic dataset for smoke tests only."""

    def __init__(self, num_samples=4, chunk_len=8, image_size=36, fps=30.0, seed=1234):
        self.num_samples = int(num_samples)
        self.chunk_len = int(chunk_len)
        self.image_size = int(image_size)
        self.fps = float(fps)
        self.seed = int(seed)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        g = torch.Generator().manual_seed(self.seed + int(idx))
        t = torch.arange(self.chunk_len, dtype=torch.float32) / self.fps
        bpm = 55.0 + 60.0 * torch.rand((), generator=g)
        phase = 2.0 * math.pi * torch.rand((), generator=g)
        bvp = torch.sin(2.0 * math.pi * (bpm / 60.0) * t + phase)
        bvp = (bvp - bvp.mean()) / bvp.std(unbiased=False).clamp_min(1e-6)
        base = torch.rand((1, 3, self.image_size, self.image_size), generator=g) * 0.15 + 0.45
        frames = base.repeat(self.chunk_len, 1, 1, 1)
        pulse = bvp[:, None, None, None]
        frames[:, 0] += 0.010 * pulse[:, 0]
        frames[:, 1] += 0.018 * pulse[:, 0]
        frames[:, 2] += 0.006 * pulse[:, 0]
        frames += 0.02 * torch.randn(frames.shape, generator=g)
        return {"frames": frames.clamp(0.0, 1.0), "bvp": bvp}


def zscore(x, eps=1e-6):
    return (x - x.mean(dim=-1, keepdim=True)) / x.std(dim=-1, keepdim=True, unbiased=False).clamp_min(eps)


def waveform_loss(pred, target, mse_weight=0.2):
    pred = zscore(pred)
    target = zscore(target)
    corr = (pred * target).mean(dim=-1)
    return (1.0 - corr).mean() + mse_weight * F.mse_loss(pred, target)


def batch_corr(pred, target, eps=1e-6):
    pred = pred - pred.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    return ((pred * target).sum(dim=-1) / (pred.norm(dim=-1) * target.norm(dim=-1)).clamp_min(eps)).mean()


def load_state(path, model, optimizer=None, strict=True, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("state_dict") or ckpt.get("model") or ckpt
    missing, unexpected = model.load_state_dict(state, strict=strict)
    if optimizer is not None and isinstance(ckpt, dict) and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return {
        "epoch": ckpt.get("epoch", 0) if isinstance(ckpt, dict) else 0,
        "missing": list(missing),
        "unexpected": list(unexpected),
    }


def ensure_checkpoint(path, no_auto_convert=False):
    path = Path(path)
    if path.exists():
        return path
    if no_auto_convert:
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    print(f"Checkpoint not found: {path}; trying to convert installed open-rppg weights.")
    output, result = convert_weights(output_path=path)
    print(f"Converted {output}; assigned={result.assigned}; missing={len(result.missing)}")
    return output


def build_loaders(args):
    if args.manifest:
        dataset = TensorManifestDataset(args.manifest, chunk_len=args.chunk_len, stride=args.stride)
    else:
        dataset = SyntheticFacePpgDataset(
            num_samples=args.synthetic_samples,
            chunk_len=args.chunk_len,
            fps=args.fps,
            seed=args.seed,
        )
    val_len = max(1, int(len(dataset) * args.val_fraction))
    train_len = len(dataset) - val_len
    if train_len < 1:
        raise ValueError("Need at least two samples for train/val split.")
    train_ds, val_ds = random_split(dataset, [train_len, val_len], generator=torch.Generator().manual_seed(args.seed))
    return (
        DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0),
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0),
    )


def run_epoch(model, loader, optimizer, device, args, train=True):
    model.train(train)
    total_loss = 0.0
    total_corr = 0.0
    n = 0
    for batch in loader:
        frames = batch["frames"].to(device)
        bvp = batch["bvp"].to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            pred = model(frames, dt=1.0 / args.fps)
            loss = waveform_loss(pred, bvp, mse_weight=args.mse_weight)
            if train:
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
        bs = frames.shape[0]
        total_loss += loss.item() * bs
        total_corr += batch_corr(pred.detach(), bvp.detach()).item() * bs
        n += bs
    return {"loss": total_loss / n, "corr": total_corr / n}


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune CamHeartBeat FacePhysTorch checkpoints.")
    parser.add_argument("--manifest", default=None, help="CSV manifest with frames_path,bvp_path,fps,subject_id.")
    parser.add_argument("--checkpoint", default=str(DEFAULT_OUTPUT), help="FacePhysTorch checkpoint to fine-tune.")
    parser.add_argument("--resume", default=None, help="Resume a checkpoint saved by this script.")
    parser.add_argument("--output-dir", default="runs/facephys_torch_finetune")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--chunk-len", type=int, default=8)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--mse-weight", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--synthetic-samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-pretrained", action="store_true", help="Train from random initialization instead of loading --checkpoint.")
    parser.add_argument("--no-auto-convert", action="store_true", help="Do not auto-convert open-rppg weights if --checkpoint is missing.")
    parser.add_argument("--non-strict-load", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    train_loader, val_loader = build_loaders(args)
    model = FacePhysTorch().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    strict = not args.non_strict_load
    start_epoch = 1

    if args.resume:
        info = load_state(args.resume, model, optimizer=optimizer, strict=strict, device=device)
        start_epoch = int(info["epoch"]) + 1
        print(f"Resumed {args.resume} epoch={info['epoch']} missing={len(info['missing'])} unexpected={len(info['unexpected'])}")
    elif not args.no_pretrained:
        ckpt = ensure_checkpoint(args.checkpoint, no_auto_convert=args.no_auto_convert)
        info = load_state(ckpt, model, optimizer=None, strict=strict, device=device)
        print(f"Loaded pretrained {ckpt} missing={len(info['missing'])} unexpected={len(info['unexpected'])}")
    else:
        print("Training FacePhysTorch from random initialization.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, args, train=True)
        val_metrics = run_epoch(model, val_loader, optimizer, device, args, train=False)
        print(
            f"epoch={epoch} train_loss={train_metrics['loss']:.4f} train_corr={train_metrics['corr']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_corr={val_metrics['corr']:.4f}"
        )
        payload = {
            "model": "FacePhysTorch",
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        torch.save(payload, output_dir / "last.pt")
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(payload, output_dir / "best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
