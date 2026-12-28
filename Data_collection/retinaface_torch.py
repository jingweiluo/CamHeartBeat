"""PyTorch inference for the September RetinaFace ResNet-50 detector.

Layer names, pre-activation taps and SSH outputs follow retina-face 0.0.13.
Only the box and classification heads are used. See licenses/RetinaFace.txt.
"""
import h5py
import torch
from torch import nn
from torch.nn import functional as F


class RetinaFace(nn.Module):
    def __init__(self, weights):
        super().__init__()
        # The online heart and respiration workers also use one CPU thread each.
        torch.set_num_threads(1)
        with h5py.File(weights, "r") as source:
            for name, group in source.items():
                if name not in group or "landmark" in name:
                    continue
                for key, dataset in group[name].items():
                    value = torch.from_numpy(dataset[()])
                    if key == "kernel:0":
                        # The H5 kernel is HWIO. A view keeps the channels-last memory layout.
                        value = value.permute(3, 2, 0, 1)
                    self.register_buffer(f"{name}_{key.split(':')[0]}", value)

    def _conv(self, x, name, stride=1):
        weight = getattr(self, name + "_kernel")
        bias = getattr(self, name + "_bias", None)
        return F.conv2d(x, weight, bias, stride=stride, padding=weight.shape[-1] // 2)

    def _bn(self, x, name):
        return F.batch_norm(x, getattr(self, name + "_moving_mean"),
                            getattr(self, name + "_moving_variance"),
                            getattr(self, name + "_gamma"), getattr(self, name + "_beta"),
                            training=False, eps=2e-5)

    def _features(self, x):
        x = self._conv(self._bn(x, "bn_data"), "conv0", 2)
        x = F.max_pool2d(F.relu(self._bn(x, "bn0")), 3, stride=2, padding=1)
        pyramid = []
        for stage, units in enumerate((3, 4, 6, 3), 1):
            for unit in range(1, units + 1):
                name = f"stage{stage}_unit{unit}_"
                stride = 2 if stage > 1 and unit == 1 else 1
                pre = F.relu(self._bn(x, name + "bn1"))
                skip = self._conv(pre, name + "sc", stride) if unit == 1 else x
                y = self._conv(pre, name + "conv1")
                y = F.relu(self._bn(y, name + "bn2"))
                # The two lateral features precede the strided convolution.
                if unit == 1 and stage in (3, 4):
                    pyramid.append(y)
                y = self._conv(y, name + "conv2", stride)
                y = F.relu(self._bn(y, name + "bn3"))
                x = skip + self._conv(y, name + "conv3")
        return pyramid[0], pyramid[1], F.relu(self._bn(x, "bn1"))

    def _ssh(self, x, name):
        return self._bn(self._conv(x, name), name + "_bn")

    def _merge(self, x, lateral, name):
        up = F.interpolate(x, scale_factor=2, mode="nearest")
        # Odd input dimensions can leave one extra row or column at the far edge.
        h, w = lateral.shape[-2:]
        return F.relu(self._ssh(up[:, :, :h, :w] + lateral, name))

    def _head(self, x, level, stride):
        prefix = f"ssh_m{level}_det_"
        short = self._ssh(x, prefix + "conv1")
        context = F.relu(self._ssh(x, prefix + "context_conv1"))
        middle = self._ssh(context, prefix + "context_conv2")
        long = F.relu(self._ssh(context, prefix + "context_conv3_1"))
        long = self._ssh(long, prefix + "context_conv3_2")
        feature = F.relu(torch.cat((short, middle, long), dim=1))
        logits = self._conv(feature, f"face_rpn_cls_score_stride{stride}")
        scores = logits.unflatten(1, (2, 2)).softmax(1).flatten(1, 2)
        deltas = self._conv(feature, f"face_rpn_bbox_pred_stride{stride}")
        return scores, deltas

    def forward(self, x):
        low, mid, high = self._features(x)
        p3 = F.relu(self._ssh(high, "ssh_c3_lateral"))
        p2 = self._merge(p3, F.relu(self._ssh(mid, "ssh_c2_lateral")), "ssh_c2_aggr")
        p1 = self._merge(p2, F.relu(self._ssh(low, "ssh_m1_red_conv")), "ssh_c1_aggr")
        return self._head(p3, 3, 32) + self._head(p2, 2, 16) + self._head(p1, 1, 8)

    @torch.inference_mode()
    def predict(self, bgr):
        x = torch.from_numpy(bgr).permute(2, 0, 1).unsqueeze(0).float()
        return [t.permute(0, 2, 3, 1).numpy() for t in self(x)]
