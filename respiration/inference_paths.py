"""Lightweight paths so CLI --help does not import PyTorch or connect anywhere."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FRONTEND = ROOT / 'PreTrainedModels/UBFC_cross_RhythmFormer.pth'
DEFAULT_RPPG = ROOT / 'checkpoints/respiration/rrwavenet_pearson_author_fallback_fold4_v1.pt'
DEFAULT_VISUAL = ROOT / 'checkpoints/respiration/visual_long_author_fallback_fold4_v1.pt'
DEFAULT_RPPG_SHA256 = 'f938331223e5241dd99573fb80070549450c24346243dc8b9f9cf853e2ad9c7b'
DEFAULT_VISUAL_SHA256 = '28abe0f8b1863da759de15fbdc60c329289fbd6ec05fe2b5b1ebb499a364adb0'
