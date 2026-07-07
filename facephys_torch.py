from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _same_pad_2d(x, kernel_size, stride):
    h, w = x.shape[-2:]
    kh, kw = kernel_size
    sh, sw = stride
    oh = (h + sh - 1) // sh
    ow = (w + sw - 1) // sw
    pad_h = max((oh - 1) * sh + kh - h, 0)
    pad_w = max((ow - 1) * sw + kw - w, 0)
    return F.pad(x, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))


def nhwc_to_nchw(x):
    return x.permute(0, 3, 1, 2).contiguous()


def nchw_to_nhwc(x):
    return x.permute(0, 2, 3, 1).contiguous()


class DenseLast(nn.Module):
    def __init__(self, in_features, out_features, bias=True, activation=None):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.activation = activation

    def forward(self, x):
        x = self.linear(x)
        if self.activation == "relu6":
            x = F.relu6(x)
        return x

    def keras_specs(self):
        specs = [("dense_kernel", self.linear.weight, "dense_kernel")]
        if self.linear.bias is not None:
            specs.append(("dense_bias", self.linear.bias, "same"))
        return specs


class KerasConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, activation=None):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        self.kernel_size = kernel_size
        self.stride = stride
        self.activation = activation
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=0)

    def forward(self, x):
        x = nhwc_to_nchw(x)
        x = _same_pad_2d(x, self.kernel_size, self.stride)
        x = self.conv(x)
        if self.activation == "relu6":
            x = F.relu6(x)
        return nchw_to_nhwc(x)

    def keras_specs(self):
        return [
            ("conv_kernel", self.conv.weight, "conv2d_kernel"),
            ("conv_bias", self.conv.bias, "same"),
        ]


class RMSNormTorch(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, z=None):
        x = x.float()
        if z is not None:
            x = x * F.relu6(z.float())
        rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight

    def keras_specs(self):
        return [("rms_weight", self.weight, "same")]


class TNMTorch(nn.Module):
    def __init__(self, channels, height, width, eps=1e-5):
        super().__init__()
        self.eps = eps
        shape = (1, 1, height, width, channels)
        self.lbd = nn.Parameter(torch.ones(channels))
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))
        self.xmean = nn.Parameter(torch.zeros(shape))
        self.x2mean_log = nn.Parameter(torch.full(shape, -3.0))

    def init_state(self, batch_size, device=None):
        device = device or self.lbd.device
        xmean = self.xmean if self.training else self.xmean.detach()
        x2mean_log = self.x2mean_log if self.training else self.x2mean_log.detach()
        return {
            "xmean": xmean.to(device).repeat(batch_size, 1, 1, 1, 1),
            "x2mean": torch.exp(x2mean_log.to(device)).repeat(batch_size, 1, 1, 1, 1),
        }

    def step(self, x, state, dt=1 / 30):
        decay = 1.0 - 0.6931 / torch.exp(self.lbd).view(1, 1, 1, 1, -1) * dt
        xmean = (1.0 - decay) * x + decay * state["xmean"]
        x2mean = (1.0 - decay) * torch.square(x - xmean) + decay * state["x2mean"]
        y = (x - xmean) * torch.rsqrt(x2mean + self.eps)
        y = y * self.gamma.view(1, 1, 1, 1, -1) + self.beta.view(1, 1, 1, 1, -1)
        if not self.training:
            xmean = xmean.detach()
            x2mean = x2mean.detach()
        return y, {"xmean": xmean, "x2mean": x2mean}

    def keras_specs(self):
        return [
            ("tnm_lbd", self.lbd, "same"),
            ("tnm_gamma", self.gamma, "same"),
            ("tnm_beta", self.beta, "same"),
            ("tnm_xmean", self.xmean, "same"),
            ("tnm_x2mean", self.x2mean_log, "same"),
        ]


class SSMrPPGTorch(nn.Module):
    def __init__(self, d_model, expand=2, d_state=16, k_conv=4, chunk_size=64, headdim=64):
        super().__init__()
        self.d_model = d_model
        self.expand = expand
        self.d_state = d_state
        self.k_conv = k_conv
        self.chunk_size = chunk_size
        self.headdim = headdim
        self.d_inner = expand * d_model
        self.nheads = self.d_inner // headdim
        d_in_proj = 3 * self.d_inner + 2 * self.d_state + self.nheads
        conv_dim = self.d_inner + 2 * self.d_state
        self.A_log = nn.Parameter(torch.zeros(self.nheads, 2))
        self.dt_bias = nn.Parameter(torch.zeros(self.nheads))
        self.D = nn.Parameter(torch.ones(self.nheads * 2, 1))
        self.init_conv_state = nn.Parameter(torch.zeros(1, self.k_conv, conv_dim))
        self.init_ssm_state = nn.Parameter(torch.zeros(1, 1, self.nheads, self.headdim, self.d_state, 2))
        self.in_proj = DenseLast(d_model, d_in_proj, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, self.k_conv, groups=conv_dim)
        self.norm = RMSNormTorch(self.nheads * 2 * self.headdim)
        self.out_proj = DenseLast(self.nheads * 2 * self.headdim, d_model, bias=False)

    def init_state(self, batch_size, device=None):
        device = device or self.A_log.device
        init_ssm = self.init_ssm_state if self.training else self.init_ssm_state.detach()
        init_conv = self.init_conv_state if self.training else self.init_conv_state.detach()
        ssm = init_ssm.to(device).repeat(batch_size, 1, 1, 1, 1, 1)[:, 0]
        conv = init_conv.to(device).repeat(batch_size, 1, 1)
        return {"ssm_real": ssm[..., 0], "ssm_imag": ssm[..., 1], "conv": conv}

    def step(self, x, state, dt=1 / 30):
        x = x.squeeze(1).float()
        zxbcdt = self.in_proj(x)
        z = zxbcdt[:, : 2 * self.d_inner]
        xbc = zxbcdt[:, 2 * self.d_inner : 3 * self.d_inner + 2 * self.d_state]
        dt_param = zxbcdt[:, 3 * self.d_inner + 2 * self.d_state :]

        conv_state = torch.cat([state["conv"][:, 1:], xbc.unsqueeze(1)], dim=1)
        conv_in = conv_state.transpose(1, 2)
        xbc = F.relu6(self.conv1d(conv_in)).transpose(1, 2)[:, -1]
        x_part = xbc[:, : self.d_inner]
        b_part = xbc[:, self.d_inner : self.d_inner + self.d_state]
        c_part = xbc[:, self.d_inner + self.d_state :]

        a_real = -torch.exp(self.A_log[:, 0])
        a_imag = self.A_log[:, 1]
        dtv = torch.clamp(torch.exp(dt_param + self.dt_bias), 0, 6) * dt * 30
        dt_a_real = dtv * a_real
        dt_a_imag = dtv * a_imag
        exp_dt_a_real = torch.exp(dt_a_real)
        d_a_real = exp_dt_a_real * torch.cos(dt_a_imag)
        d_a_imag = exp_dt_a_real * torch.sin(dt_a_imag)

        x_heads = x_part.reshape(x_part.shape[0], self.nheads, self.headdim)
        d_bx = dtv[:, :, None, None] * b_part[:, None, None, :] * x_heads[:, :, :, None]
        d_a_real = d_a_real[:, :, None, None]
        d_a_imag = d_a_imag[:, :, None, None]
        state_real = state["ssm_real"] * d_a_real - state["ssm_imag"] * d_a_imag + d_bx
        state_imag = state["ssm_real"] * d_a_imag + state["ssm_imag"] * d_a_real

        c_exp = c_part[:, None, None, :]
        y_real = torch.sum(state_real * c_exp, dim=-1)
        y_imag = torch.sum(state_imag * c_exp, dim=-1)
        y = torch.stack([y_real, y_imag], dim=-1).permute(0, 1, 3, 2).reshape(x.shape[0], self.nheads * 2, self.headdim)
        x_skip = torch.stack([x_heads, torch.zeros_like(x_heads)], dim=-1).permute(0, 1, 3, 2).reshape_as(y)
        y = y + self.D * x_skip
        y = y.reshape(x.shape[0], -1)
        z = z.reshape(x.shape[0], -1)
        y = self.norm(y, z)
        y = self.out_proj(y).unsqueeze(1)
        if not self.training:
            state_real = state_real.detach()
            state_imag = state_imag.detach()
            conv_state = conv_state.detach()
        return y, {"ssm_real": state_real, "ssm_imag": state_imag, "conv": conv_state}

    def forward(self, x):
        state = self.init_state(x.shape[0], x.device)
        ys = []
        for i in range(x.shape[1]):
            y, state = self.step(x[:, i : i + 1], state)
            ys.append(y)
        return torch.cat(ys, dim=1)

    def keras_specs(self):
        return [
            ("ssm_A_log", self.A_log, "same"),
            ("ssm_dt_bias", self.dt_bias, "same"),
            ("ssm_D", self.D, "same"),
            ("ssm_init_conv", self.init_conv_state, "same"),
            ("ssm_init_ssm", self.init_ssm_state, "same"),
            ("ssm_in_proj", self.in_proj.linear.weight, "dense_kernel"),
            ("ssm_conv_kernel", self.conv1d.weight, "depthwise_conv1d_kernel"),
            ("ssm_conv_bias", self.conv1d.bias, "same"),
            ("ssm_norm", self.norm.weight, "same"),
            ("ssm_out_proj", self.out_proj.linear.weight, "dense_kernel"),
        ]


class SSConvTorch(nn.Module):
    def __init__(self, channels, height, width, kernel=(3, 3), chunk=64):
        super().__init__()
        self.channels = channels
        self.height = height
        self.width = width
        self.conv1_conv = KerasConv2d(channels, channels, kernel)
        self.conv1_dense = DenseLast(channels, channels * 2, bias=True, activation="relu6")
        self.proj = DenseLast(channels * 2, channels, bias=False)
        self.conv2 = KerasConv2d(channels, channels, kernel, activation="relu6")
        self.ssm = SSMrPPGTorch(channels * 2, chunk_size=chunk, d_state=128, headdim=channels // 8, expand=2)
        self.tn = TNMTorch(channels, height, width)

    def init_state(self, batch_size, device=None):
        return {"ssm": self.ssm.init_state(batch_size, device), "tn": self.tn.init_state(batch_size, device)}

    def step(self, x, state, dt=1 / 30):
        b, l, h, w, c = x.shape
        x, tn_state = self.tn.step(x, state["tn"], dt=dt)
        flat = x.reshape(b * l, h, w, c)
        y = self.conv1_conv(flat)
        y = self.conv1_dense(y)
        pooled = y.mean(dim=(1, 2)).reshape(b, l, -1)
        ssm_out, ssm_state = self.ssm.step(pooled, state["ssm"], dt=dt)
        projected = self.proj(ssm_out).reshape(b * l, c)
        flat = flat + projected[:, None, None, :]
        y = self.conv2(flat)
        y = y.reshape(b, l, h, w, c)
        return y, {"ssm": ssm_state, "tn": tn_state}

    def keras_specs(self):
        specs = []
        specs += self.conv1_conv.keras_specs()
        specs += self.conv1_dense.keras_specs()
        specs += self.proj.keras_specs()
        specs += self.conv2.keras_specs()
        specs += self.ssm.keras_specs()
        specs += self.tn.keras_specs()
        return specs


class SSCBlockTorch(nn.Module):
    def __init__(self, n_layers, in_channels, filters, height, width, chunk=64):
        super().__init__()
        self.filters = filters
        self.height = height
        self.width = width
        self.ssc = nn.ModuleList([SSConvTorch(filters, height, width, chunk=chunk) for _ in range(n_layers)])
        self.in_proj = DenseLast(in_channels, filters, bias=False)
        self.ds = KerasConv2d(filters, filters, (2, 2), stride=(2, 2))

    @property
    def out_hw(self):
        return (self.height + 1) // 2, (self.width + 1) // 2

    def init_state(self, batch_size, device=None):
        return [layer.init_state(batch_size, device) for layer in self.ssc]

    def step(self, x, state, dt=1 / 30):
        b, l, h, w, _ = x.shape
        x = x1 = self.in_proj(x)
        new_state = []
        for layer, layer_state in zip(self.ssc, state):
            x, s = layer.step(x, layer_state, dt=dt)
            new_state.append(s)
        x = x + x1
        x = self.ds(x.reshape(b * l, h, w, self.filters))
        h2, w2 = x.shape[1:3]
        return x.reshape(b, l, h2, w2, self.filters), new_state

    def keras_specs(self):
        specs = []
        for layer in self.ssc:
            specs += layer.keras_specs()
        specs += self.in_proj.keras_specs()
        specs += self.ds.keras_specs()
        return specs


class FacePhysTorch(nn.Module):
    def __init__(self, n_layers=(2, 2, 2, 2), filters=(32, 32, 32, 32), chunk_size=64, input_size=36):
        super().__init__()
        self.n_layers = tuple(n_layers)
        self.filters = tuple(filters)
        self.chunk_size = chunk_size
        self.input_size = input_size
        blocks = []
        h = w = input_size
        in_channels = 3
        for n, f in zip(self.n_layers, self.filters):
            block = SSCBlockTorch(n, in_channels, f, h, w, chunk=chunk_size)
            blocks.append(block)
            h, w = block.out_hw
            in_channels = f
        self.network = nn.ModuleList(blocks)
        self.out_proj = DenseLast(filters[-1], 32, bias=False)
        self.head0 = SSMrPPGTorch(32, chunk_size=chunk_size, headdim=8)
        self.head1 = SSMrPPGTorch(32, chunk_size=chunk_size, headdim=8)
        self.final = DenseLast(32, 1, bias=True)

    def init_state(self, batch_size, device=None):
        device = device or next(self.parameters()).device
        state = [block.init_state(batch_size, device) for block in self.network]
        state.append(self.head0.init_state(batch_size, device))
        state.append(self.head1.init_state(batch_size, device))
        return state

    def step(self, x, state, dt=1 / 30):
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError("FacePhysTorch.step expects input shape (B, 1, C, H, W).")
        x = x.permute(0, 1, 3, 4, 2).contiguous().float()
        new_state = []
        for block, block_state in zip(self.network, state[: len(self.network)]):
            x, s = block.step(x, block_state, dt=dt)
            new_state.append(s)
        x = x.mean(dim=(2, 3))
        x = self.out_proj(x)
        x, s = self.head0.step(x, state[len(self.network)], dt=dt)
        new_state.append(s)
        x, s = self.head1.step(x, state[len(self.network) + 1], dt=dt)
        new_state.append(s)
        x = self.final(x)[..., 0]
        return x, new_state

    def forward(self, x, dt=1 / 30):
        state = self.init_state(x.shape[0], x.device)
        ys = []
        for i in range(x.shape[1]):
            y, state = self.step(x[:, i : i + 1], state, dt=dt)
            ys.append(y)
        return torch.cat(ys, dim=1)

    def keras_specs(self):
        specs = []
        for block in self.network:
            specs += block.keras_specs()
        specs += self.out_proj.keras_specs()
        specs += self.head0.keras_specs()
        specs += self.head1.keras_specs()
        specs += self.final.keras_specs()
        return specs


@dataclass
class AssignResult:
    assigned: int
    missing: list


def assign_keras_weights(model, arrays, strict=True):
    specs = model.keras_specs()
    if strict and len(specs) != len(arrays):
        raise RuntimeError(f"Weight count mismatch: torch specs={len(specs)} keras arrays={len(arrays)}")
    missing = []
    for idx, ((name, param, transform), array) in enumerate(zip(specs, arrays)):
        value = torch.tensor(array, dtype=param.dtype)
        if transform == "dense_kernel":
            value = value.transpose(0, 1)
        elif transform == "conv2d_kernel":
            value = value.permute(3, 2, 0, 1)
        elif transform == "depthwise_conv1d_kernel":
            value = value.squeeze(0).squeeze(-1).transpose(0, 1).unsqueeze(1)
        elif transform != "same":
            raise RuntimeError(f"Unknown transform '{transform}' for {name}")
        if tuple(value.shape) != tuple(param.shape):
            message = f"{idx}: {name} shape mismatch torch={tuple(param.shape)} keras={tuple(array.shape)} mapped={tuple(value.shape)}"
            if strict:
                raise RuntimeError(message)
            missing.append(message)
            continue
        with torch.no_grad():
            param.copy_(value)
    return AssignResult(assigned=min(len(specs), len(arrays)) - len(missing), missing=missing)
