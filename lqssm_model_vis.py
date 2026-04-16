import torch 
from torch import nn
from lq_ssm_vis import S4ModelVis

# --- 定义带脉冲输出的 SSMDecoder ---
class SSMDecoderVis(torch.nn.Module):
    def __init__(self, neural_dim, n_units, n_days, n_classes, rnn_dropout=0.0,
                 input_dropout=0.0, n_layers=5, patch_size=0, patch_stride=0):
        super().__init__()
        self.neural_dim = neural_dim
        self.n_units = n_units
        self.n_classes = n_classes
        self.n_layers = n_layers
        self.n_days = n_days
        self.patch_size = patch_size
        self.patch_stride = patch_stride

        self.day_layer_activation = nn.Softsign()
        self.day_weights = nn.ParameterList([nn.Parameter(torch.eye(neural_dim)) for _ in range(n_days)])
        self.day_biases = nn.ParameterList([nn.Parameter(torch.zeros(1, neural_dim)) for _ in range(n_days)])
        self.day_layer_dropout = nn.Dropout(input_dropout)

        self.input_size = neural_dim * (patch_size if patch_size > 0 else 1)
        self.ssm = S4ModelVis(d_input=self.input_size, d_model=n_units, n_layers=n_layers, dropout=rnn_dropout)
        self.out = nn.Linear(n_units, n_classes)

    def forward(self, x, day_idx, return_spikes=False):
        day_weights = torch.stack([self.day_weights[i] for i in day_idx], dim=0)
        day_biases = torch.cat([self.day_biases[i] for i in day_idx], dim=0).unsqueeze(1)
        x = torch.einsum("btd,bdk->btk", x, day_weights) + day_biases
        x = self.day_layer_activation(x)
        if self.patch_size > 0:
            x = x.unsqueeze(1).permute(0, 3, 1, 2)
            x_unfold = x.unfold(3, self.patch_size, self.patch_stride)
            x_unfold = x_unfold.squeeze(2).permute(0, 2, 3, 1)
            x = x_unfold.reshape(x.size(0), x_unfold.size(1), -1)

        if return_spikes:
            output, spikes = self.ssm(x, return_spikes=True)
            logits = self.out(output)
            return logits, spikes
        else:
            output = self.ssm(x)
            return self.out(output)
