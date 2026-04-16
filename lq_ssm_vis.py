import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
def gaussian(x, mu=0.0, sigma=0.5):
    return (
        torch.exp(-((x - mu) ** 2) / (2 * sigma**2))
        / torch.sqrt(2 * torch.tensor(math.pi))
        / sigma
    )


class ZeroCross_act(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input1):  # input = membrane potential- threshold
        ctx.save_for_backward(-input1)
        input2 = input1
        return 1.0 - input2.gt(0).float()  # is firing ???

    @staticmethod
    def backward(ctx, grad_output):  # approximate the gradients
        (xs,) = ctx.saved_tensors
        grad_input = grad_output.clone()
        g = torch.abs(xs).gt(1).float()
        temp = (1 - torch.abs(xs)) * (1 - g)
        # temp = gaussian(xs, 0.0, 1)
        return -grad_input * temp * 0.5


# membrane potential update

f_ZeroCross = ZeroCross_act.apply

# Dropout broke in PyTorch 1.11
if tuple(map(int, torch.__version__.split('.')[:2])) == (1, 11):
    print("WARNING: Dropout is bugged in PyTorch 1.11. Results may be worse.")
    dropout_fn = nn.Dropout
if tuple(map(int, torch.__version__.split('.')[:2])) >= (1, 12):
    dropout_fn = nn.Dropout1d
else:
    dropout_fn = nn.Dropout2d


# from src.models.nn import DropoutNd

class S4DKernel(nn.Module):
    """Generate convolution kernel from diagonal SSM parameters."""

    def __init__(self, d_model, N=64, dt_min=0.001, dt_max=0.1, lr=None):
        super().__init__()
        # Generate dt
        H = d_model
        log_dt = torch.rand(H) * (
            math.log(dt_max) - math.log(dt_min)
        ) + math.log(dt_min)

        C = torch.randn(H, N // 2, dtype=torch.cfloat)
        self.C = nn.Parameter(torch.view_as_real(C))
        self.register("log_dt", log_dt, lr)

        log_A_real = torch.log(0.5 * torch.ones(H, N//2))
        A_imag = math.pi * repeat(torch.arange(N//2), 'n -> h n', h=H)
        self.register("log_A_real", log_A_real, lr)
        self.register("A_imag", A_imag, lr)

    def forward(self, L):
        """
        returns: (..., c, L) where c is number of channels (default 1)
        """

        # Materialize parameters
        dt = torch.exp(self.log_dt) # (H)
        C = torch.view_as_complex(self.C) # (H N)
        A = torch.complex(-torch.exp(self.log_A_real), self.A_imag)
        # A = -torch.exp(self.log_A_real) + 1j * self.A_imag # (H N)

        # Vandermonde multiplication
        dtA = A * dt.unsqueeze(-1)  # (H N)
        K = dtA.unsqueeze(-1) * torch.arange(L, device=A.device) # (H N L)
        C = C * (torch.exp(dtA)-1.) / A
        K = 2 * torch.einsum('hn, hnl -> hl', C, torch.exp(K)).real

        return K

    def register(self, name, tensor, lr=None):
        """Register a tensor with a configurable learning rate and 0 weight decay"""

        if lr == 0.0:
            self.register_buffer(name, tensor)
        else:
            self.register_parameter(name, nn.Parameter(tensor))

            optim = {"weight_decay": 0.0}
            if lr is not None: optim["lr"] = lr
            setattr(getattr(self, name), "_optim", optim)

class LIFKernel(nn.Module):
    """Generate convolution kernel from diagonal SSM parameters."""

    def __init__(self, d_model, lr=None):
        super().__init__()
        # Generate dt
        H = d_model
        rou = torch.rand(H) #*.3+.5
        B = torch.rand(H) * 0.3
        A = torch.rand(H) * 0.8
        self.register("rou", rou, lr)
        self.register("B", B, lr)
        self.register("A", A, lr)
    
    def truncated_parallel_compute(self, x, p=4):
        # self.rou, A, B: (D,)
        L = x.shape[-1]
        # assert p <= L

        rou = self.rou.unsqueeze(-1)           # (D, 1)
        A = self.A.unsqueeze(-1)               # (D, 1)
        B = self.B.unsqueeze(-1)               # (D, 1)

        # Detach x if no gradient is needed

        prefix_x = rou * (1 - B * x)           # (D, L)
        base_term = (1 - rou) * A * x          # (D, L)

        Q = base_term.clone()                  # (D, L)
        prefix_prod = torch.ones_like(x)       # (D, L)

        for offset in range(1, p + 1):
            if offset >= L:
                break

            prefix_prod = prefix_prod[..., :-1] * prefix_x[..., offset:]  # shifted rolling product
            contrib = prefix_prod * base_term[..., :-offset]
            Q[..., offset:] += contrib

        return Q

    def forward(self, x):
        """
        returns: (..., c, L) where c is number of channels (default 1)
        """

        return self.truncated_parallel_compute(x)
    def register(self, name, tensor, lr=None):
        """Register a tensor with a configurable learning rate and 0 weight decay"""

        if lr == 0.0:
            self.register_buffer(name, tensor)
        else:
            self.register_parameter(name, nn.Parameter(tensor))

            optim = {"weight_decay": 0.0}
            if lr is not None: optim["lr"] = lr
            setattr(getattr(self, name), "_optim", optim)

# --- 修改 S4D：增加 return_spikes 选项 ---
class S4D(nn.Module):
    def __init__(self, d_model, d_state=64, dropout=0.0, transposed=True, **kernel_args):
        super().__init__()
        self.h = d_model
        self.transposed = transposed
        self.D = nn.Parameter(torch.randn(self.h))
        self.kernel = LIFKernel(self.h, **kernel_args)
        self.ks = S4DKernel(self.h, N=64, **kernel_args)
        self.output_linear = nn.Sequential(
            nn.Conv1d(self.h, 2*self.h, kernel_size=1),
            nn.GLU(dim=-2),
        )

    def forward(self, u, return_spikes=False):
        if not self.transposed:
            u = u.transpose(-1, -2)
        L = u.shape[-1]
        k = self.ks(L=L)
        k_f = torch.fft.rfft(k.float(), n=2*L)
        u_f = torch.fft.rfft(u.float(), n=2*L)
        u_ = torch.fft.irfft(u_f * k_f, n=2*L)[..., :L]
        
        y = self.kernel(u_ + u * self.D.unsqueeze(-1))
        spk = f_ZeroCross(0.5 - y)  # (B, H, L)

        y = self.output_linear(spk)
        if not self.transposed:
            y = y.transpose(-1, -2)
            spk = spk.transpose(-1, -2)
        
        if return_spikes:
            return y, spk
        return y

# --- 修改 S4Model：支持返回所有层的 spikes ---
class S4ModelVis(nn.Module):
    def __init__(self, d_input, d_model, n_layers, dropout=0.2, prenorm=False):
        super().__init__()
        self.prenorm = prenorm
        self.bn = False
        self.encoder = nn.Linear(d_input, d_model)
        self.s4_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.convs = nn.ModuleList()
        for _ in range(n_layers):
            self.s4_layers.append(S4D(d_model, transposed=True, lr=0.001))
            self.norms.append(nn.LayerNorm(d_model))
            self.dropouts.append(dropout_fn(dropout))
            self.convs.append(nn.Conv1d(d_model*2, d_model, kernel_size=1))

    def forward(self, x, return_spikes=False):
        x = self.encoder(x)  # (B, L, d_input) -> (B, L, d_model)
        x = x.transpose(-1, -2)  # (B, d_model, L)
        spk1 = x
        all_spikes = []  # 用于存储每层的 spk2

        for layer, norm, dropout, conv in zip(self.s4_layers, self.norms, self.dropouts, self.convs):
            z = x
            if self.prenorm:
                x = norm(x.transpose(-1, -2)).transpose(-1, -2)

            z, spk2 = layer(z, return_spikes=True)
            if return_spikes:
                all_spikes.append(spk2.detach().cpu())  # 保存脉冲

            z = dropout(z)
            x = conv(torch.cat([z, spk1], dim=-2))
            if not self.prenorm:
                x = norm(x.transpose(-1, -2)).transpose(-1, -2)
            spk1 = spk2

        x = x.transpose(-1, -2)
        if return_spikes:
            return x, all_spikes
        return x