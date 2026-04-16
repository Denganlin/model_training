import math
import torch
import torch.nn as nn
from einops import repeat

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

class S4DKernel(nn.Module):
    """Generate convolution kernel from diagonal SSM parameters."""

    def __init__(self, d_model, N=64, dt_min=0.001, dt_max=0.1, lr=None):
        super().__init__()
        H = d_model
        log_dt = torch.rand(H) * (
            math.log(dt_max) - math.log(dt_min)
        ) + math.log(dt_min)

        C = torch.randn(H, N // 2, dtype=torch.cfloat)
        self.C = nn.Parameter(torch.view_as_real(C))
        self.register("log_dt", log_dt, lr)

        log_A_real = torch.log(0.5 * torch.ones(H, N // 2))
        A_imag = math.pi * repeat(torch.arange(N // 2), "n -> h n", h=H)
        self.register("log_A_real", log_A_real, lr)
        self.register("A_imag", A_imag, lr)

    def forward(self, L):
        dt = torch.exp(self.log_dt)
        C = torch.view_as_complex(self.C)
        A = torch.complex(-torch.exp(self.log_A_real), self.A_imag)

        dtA = A * dt.unsqueeze(-1)
        K = dtA.unsqueeze(-1) * torch.arange(L, device=A.device)
        C = C * (torch.exp(dtA) - 1.0) / A
        K = 2 * torch.einsum("hn, hnl -> hl", C, torch.exp(K)).real

        return K

    def register(self, name, tensor, lr=None):
        if lr == 0.0:
            self.register_buffer(name, tensor)
        else:
            self.register_parameter(name, nn.Parameter(tensor))
            optim = {"weight_decay": 0.0}
            if lr is not None:
                optim["lr"] = lr
            setattr(getattr(self, name), "_optim", optim)


class LIFKernel(nn.Module):
    """Generate convolution kernel from diagonal SSM parameters."""

    def __init__(self, d_model, lr=None):
        super().__init__()
        H = d_model
        rou = torch.rand(H) * 0.3 + 0.5
        B = torch.rand(H) * 0.3
        A = torch.rand(H) * 0.8
        self.register("rou", rou, lr)
        self.register("B", B, lr)
        self.register("A", A, lr)

    def truncated_parallel_compute(self, x, p=4):
        L = x.shape[-1]

        rou = self.rou.unsqueeze(-1)
        A = self.A.unsqueeze(-1)
        B = self.B.unsqueeze(-1)

        prefix_x = rou * (1 - B * x)
        base_term = (1 - rou) * A * x

        Q = base_term.clone()
        prefix_prod = torch.ones_like(x)

        for offset in range(1, p + 1):
            if offset >= L:
                break

            prefix_prod = prefix_prod[..., :-1] * prefix_x[..., offset:]
            contrib = prefix_prod * base_term[..., :-offset]
            Q[..., offset:] += contrib

        return Q

    def forward(self, x):
        return self.truncated_parallel_compute(x)

    def register(self, name, tensor, lr=None):
        if lr == 0.0:
            self.register_buffer(name, tensor)
        else:
            self.register_parameter(name, nn.Parameter(tensor))
            optim = {"weight_decay": 0.0}
            if lr is not None:
                optim["lr"] = lr
            setattr(getattr(self, name), "_optim", optim)


class S4D(nn.Module):
    """S4 block without spike (WOS = without spiking/ZeroCross)."""

    def __init__(self, d_model, d_state=8, dropout=0.0, transposed=True, **kernel_args):
        super().__init__()

        self.h = d_model
        self.n = d_state
        self.d_output = self.h
        self.transposed = transposed

        self.D = nn.Parameter(torch.randn(self.h))

        self.kernel = LIFKernel(self.h, **kernel_args)
        self.ks = S4DKernel(self.h, N=64, **kernel_args)

        # self.activation = nn.GELU()
        self.activation = nn.ReLU()

        self.output_linear = nn.Sequential(
            nn.Conv1d(self.h, 2 * self.h, kernel_size=1),
            nn.GLU(dim=-2),
        )

    def forward(self, u, **kwargs):
        if not self.transposed:
            u = u.transpose(-1, -2)
        # print("u shape", u.shape)
        L = u.shape[-1]
        k = self.ks(L=L)

        k_f = torch.fft.rfft(k.float(), n=2 * L)
        u_f = torch.fft.rfft(u.float(), n=2 * L)
        u_ = torch.fft.irfft(u_f * k_f, n=2 * L)[..., :L]
        # print("u shape after fft", u.shape)
        # y = self.kernel(u_ + u * self.D.unsqueeze(-1))
        # print("y shape", y.shape)
        y = u_ + u * self.D.unsqueeze(-1)
        # Removed the ZeroCross spiking nonlinearity. Use smooth activation.
        y = self.activation(y)
        # y = f_ZeroCross(.5-y)
        # No spiking output; keep API compatible by returning a y tensor
        spk = y

        y = self.output_linear(y)
        # print("y shape after output linear", y.shape)
        if not self.transposed:
            y = y.transpose(-1, -2)
        return y, spk


class S4Model(nn.Module):

    def __init__(
        self,
        d_input,
        d_model,
        n_layers,
        dropout=0.2,
        prenorm=False,
    ):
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
            if self.bn:
                self.norms.append(nn.BatchNorm1d(d_model))
            else:
                self.norms.append(nn.LayerNorm(d_model))
            self.dropouts.append(nn.Dropout1d(dropout))
            self.convs.append(nn.Conv1d(d_model * 2, d_model, kernel_size=1))

    def forward(self, x):
        x = self.encoder(x)
        # print("x shape after encoder", x.shape)
        x = x.transpose(-1, -2)
        # print("x shape after transpose", x.shape)
        for layer, norm, dropout, conv in zip(
            self.s4_layers, self.norms, self.dropouts, self.convs
        ):
            z = x
            if self.prenorm:
                if self.bn:
                    x = norm(x)
                else:
                    x = norm(x.transpose(-1, -2)).transpose(-1, -2)

            z, _ = layer(z)
            z = dropout(z)

            # x = conv(torch.cat([z, spk1], dim=-2))
            x = x + z


            if not self.prenorm:
                if self.bn:
                    x = norm(x)
                else:
                    x = norm(x.transpose(-1, -2)).transpose(-1, -2)

        x = x.transpose(-1, -2)

        return x
