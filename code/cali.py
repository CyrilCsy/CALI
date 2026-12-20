"""CALI per-token interfaces and shaping losses. See USAGE.txt for provenance."""
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn


@contextmanager
def _fp32(x):
    """Keep interface arithmetic in FP32, even under mixed precision."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        if not x.is_cuda:
            yield
            return
        mm, cd = torch.backends.cuda.matmul, torch.backends.cudnn
        previous = mm.allow_tf32, cd.allow_tf32
        try:
            mm.allow_tf32 = cd.allow_tf32 = False
            yield
        finally:
            mm.allow_tf32, cd.allow_tf32 = previous


class LinearInterface(nn.Module):
    """Frozen row-vector affine map. Token shape is (..., D)."""

    def __init__(self, W, b, Winv):
        super().__init__()
        d = b.numel()
        if not d or b.shape != (d,) or W.shape != (d, d) or Winv.shape != (d, d):
            raise ValueError("Expected W, b, Winv with shapes (D,D), (D,), (D,D)")
        for name, tensor in (("W", W), ("b", b), ("Winv", Winv)):
            self.register_buffer(name, tensor.detach().float())

    @classmethod
    def load(cls, path):
        """Read the three float32 arrays as CPU buffers without pickle."""
        names = ("W", "b", "Winv")
        with np.load(path, allow_pickle=False) as data:
            if sorted(data.files) != sorted(names):
                raise ValueError("Expected exactly W, b, Winv")
            buffers = []
            for name in names:
                a = data[name]
                if a.dtype.kind != "f" or a.dtype.itemsize != 4 or not np.isfinite(a).all():
                    raise ValueError(f"{name} must contain finite float32 values")
                # Use the buffer protocol across NumPy and PyTorch versions.
                a = np.array(a, dtype=np.float32, order="C", copy=True)
                buffers.append(torch.frombuffer(a, dtype=torch.float32).reshape(a.shape))
        return cls(*buffers)

    def forward(self, z):
        with _fp32(z):
            return z.float() @ self.W + self.b

    def inverse(self, a):
        with _fp32(a):
            return (a.float() - self.b) @ self.Winv


def sym_traceless(P):
    H = 0.5 * (P + P.T)
    d = P.shape[0]
    return H - (H.diagonal().sum() / d) * torch.eye(d, dtype=P.dtype, device=P.device)


class SymInterface(nn.Module):
    """Trainable determinant-one SPD stretch about a fixed token mean."""

    def __init__(self, mu):
        super().__init__()
        self.register_buffer("mu", mu.detach().float().clone().reshape(-1))
        d = self.mu.numel()
        self.P = nn.Parameter(self.mu.new_zeros(d, d))

    def S_pair(self):
        with _fp32(self.P):
            H0 = sym_traceless(self.P).float()
            return torch.linalg.matrix_exp(H0), torch.linalg.matrix_exp(-H0)

    def _transform(self, z, S):
        with _fp32(z):
            z = z.float()
            eye = torch.eye(S.shape[0], dtype=S.dtype, device=S.device)
            return z + (z - self.mu) @ (S - eye)

    def forward(self, z, S=None):
        return self._transform(z, self.S_pair()[0] if S is None else S)

    def inverse(self, a, Sinv=None):
        return self._transform(a, self.S_pair()[1] if Sinv is None else Sinv)

    @torch.no_grad()
    def export_linear(self):
        """Freeze on CPU. Invert the rounded FP32 W in FP64 before storing Winv."""
        S64 = torch.linalg.matrix_exp(sym_traceless(self.P.detach().double().cpu()))
        mu64 = self.mu.detach().double().cpu()
        b64 = mu64 - mu64 @ S64
        W = S64.float()
        return LinearInterface(W, b64.float(), torch.linalg.inv(W.double()).float())


def reference_loss(error, Sinv):
    """Mean squared error in the original coordinates, with gradients only to Sinv."""
    with _fp32(error):
        return ((error.detach().float() @ Sinv) ** 2).mean()


def joint_losses(model_fn, a, t, eps, Sinv):
    """Return (flow loss, reference loss) for BCHW latents and a B-vector of times."""
    tt = t.reshape(-1, 1, 1, 1)
    at = (1 - tt) * a + tt * eps
    v = model_fn(at, t)
    error = v.float() - (eps - a)
    tokens = error.flatten(2).transpose(1, 2)
    return (error ** 2).mean(), reference_loss(tokens, Sinv)
