"""Lightweight paths so CLI --help does not import PyTorch or connect anywhere."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_FRONTEND=ROOT/'PreTrainedModels/UBFC_cross_RhythmFormer.pth'
DEFAULT_RPPG=ROOT/'checkpoints/respiration/rppg_bidmc_fold1.pt'
DEFAULT_VISUAL=ROOT/'checkpoints/respiration/visual_short_fold1.pt'
