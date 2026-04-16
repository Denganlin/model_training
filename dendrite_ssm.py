import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from layer import MobGatedDeltaNet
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

class S4D(nn.Module):
    def __init__(self, d_model, d_state=64, dropout=0.0, transposed=True, **kernel_args):
        super().__init__()

        self.h = d_model
        self.n = d_state
        self.d_output = self.h
        self.transposed = transposed

        self.D = nn.Parameter(torch.randn(self.h))

        # SSM Kernel
        self.kernel = LIFKernel(self.h, **kernel_args)
        self.dendrite = MobGatedDeltaNet(hidden_size=d_model, head_dim=64, num_heads=d_model//64)

        # Pointwise
        self.activation = nn.GELU()
        # dropout_fn = nn.Dropout2d # NOTE: bugged in PyTorch 1.11
        # dropout_fn = DropoutNd
        # self.dropout = dropout_fn(dropout) if dropout > 0.0 else nn.Identity()

        # position-wise output transform to mix features
        self.output_linear = nn.Sequential(
            nn.Conv1d(self.h, 2*self.h, kernel_size=1),
            nn.GLU(dim=-2),
        )

    
    def forward(self, u, **kwargs): # absorbs return_output and transformer src mask
        """ Input and output shape (B, H, L) """
        u = u.transpose(-1, -2)
        u, _, _, _ = self.dendrite(u)
        u = u.transpose(-1, -2)
        # print(u.shape)
        y = self.kernel(u)
        # y = f_ZeroCross(.5-y)
        y = self.activation(y)
        spk = y
        
        y = self.output_linear(y) 
        return y, spk # Return a dummy state to satisfy this repo's interface, but this can be modified
# 85%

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
        # self.bn = True
        self.bn = False

        # Linear encoder (d_input = 1 for grayscale and 3 for RGB)
        self.encoder = nn.Linear(d_input, d_model)

        # Stack S4 layers as residual blocks
        self.s4_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.convs = nn.ModuleList()
        for _ in range(n_layers):
            self.s4_layers.append(
                S4D(d_model, transposed=True, lr=0.001)
            )
            if self.bn:
                self.norms.append(nn.BatchNorm1d(d_model))
            else:
                self.norms.append(nn.LayerNorm(d_model))
            self.dropouts.append(dropout_fn(dropout))
            # self.convs.append(nn.GLU(dim=-2))
            self.convs.append(nn.Conv1d(d_model*2, d_model, kernel_size=1))


    def forward(self, x):
        """
        Input x is shape (B, L, d_input)
        """
        x = self.encoder(x)  # (B, L, d_input) -> (B, L, d_model)
        x = x.transpose(-1, -2)  # (B, L, d_model) -> (B, d_model, L)
        spk1 = x
        for layer, norm, dropout, conv in zip(self.s4_layers, self.norms, self.dropouts,self.convs):
            # Each iteration of this loop will map (B, d_model, L) -> (B, d_model, L)

            z = x
            if self.prenorm:
                # Prenorm
                if self.bn:
                    x = norm(x)
                else:
                    x = norm(x.transpose(-1, -2)).transpose(-1, -2)

            # Apply S4 block: we ignore the state input and output
            z, spk2 = layer(z)

            # Dropout on the output of the S4 block
            z = dropout(z)

            # x = conv(torch.cat([z, spk1], dim=-2))
            x = x + z

            if not self.prenorm:
                # Postnorm
                if self.bn:
                    x = norm(x)
                else:
                    x = norm(x.transpose(-1, -2)).transpose(-1, -2)
            spk1 = spk2

        x = x.transpose(-1, -2)

        return x