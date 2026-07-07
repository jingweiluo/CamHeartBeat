# Fine-tuning the converted FacePhysTorch checkpoint

This path fine-tunes the same `FacePhysTorch` architecture used by `deep_rppg_torch.py`.

## What changed

`facephys_torch.py` now keeps recurrent/TN/SSM states attached to the computation graph while `model.train()` is active, so sequence training can backpropagate through time. Inference behavior is preserved because `deep_rppg_torch.py` calls `model.eval()`, where states are detached as before.

`train_facephys_torch.py` trains/fine-tunes checkpoints with the official CamHeartBeat PyTorch FacePhys structure.

## Data format

Training expects a CSV manifest:

```csv
frames_path,bvp_path,fps,subject_id
C:/data/sub01_clip01_frames.pt,C:/data/sub01_clip01_bvp.pt,30,sub01
```

`frames_path` points to a Torch tensor:

```text
(T, 3, 36, 36), float, RGB, ideally [0, 1]
```

`bvp_path` points to a synchronized PPG/BVP tensor:

```text
(T,)
```

If Polar PPG has a different sample rate from the camera, resample or interpolate it to the camera frame timestamps first.

## Fine-tune the converted open-rppg FacePhys checkpoint

If the converted checkpoint already exists:

```bash
python train_facephys_torch.py ^
  --manifest C:/data/facephys/manifest.csv ^
  --checkpoint checkpoints/facephys_torch/facephys_rlap.pt ^
  --output-dir runs/facephys_torch_custom ^
  --epochs 20 ^
  --batch-size 1 ^
  --chunk-len 160 ^
  --lr 1e-5
```

If the checkpoint does not exist, the script will try to convert the installed `open-rppg` FacePhys weights automatically. Disable that with `--no-auto-convert`.

## Resume a previous fine-tuning run

```bash
python train_facephys_torch.py ^
  --manifest C:/data/facephys/manifest.csv ^
  --resume runs/facephys_torch_custom/last.pt ^
  --output-dir runs/facephys_torch_custom ^
  --epochs 30
```

## Smoke tests

Train from random initialization on synthetic data:

```bash
python train_facephys_torch.py --no-pretrained --output-dir runs/official_scratch_smoke --epochs 1 --batch-size 1 --chunk-len 4 --synthetic-samples 3 --device cpu
```

Fine-tune from that smoke checkpoint:

```bash
python train_facephys_torch.py --checkpoint runs/official_scratch_smoke/best.pt --output-dir runs/official_finetune_smoke --epochs 1 --batch-size 1 --chunk-len 4 --synthetic-samples 3 --device cpu --no-auto-convert
```

## Notes

This script trains the official CamHeartBeat PyTorch architecture. It is different from the separate `facephys_train_repo` reconstruction, whose checkpoint format is not interchangeable with `FacePhysTorch`.

## Run realtime inference with the fine-tuned checkpoint

```powershell
python deep_rppg_torch.py ^
  --camera 0 ^
  --checkpoint runs/facephys_torch_custom/best.pt ^
  --hr-window 10 ^
  --warmup 8
```
