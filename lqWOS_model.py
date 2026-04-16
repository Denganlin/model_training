import torch
from torch import nn
from lq_WOS import S4Model

class SSMDecoder(nn.Module):
    '''
    SSMDecoder using the WOS (without ZeroCross) S4 implementation.
    '''
    def __init__(self,
                 neural_dim,
                 n_units,
                 n_days,
                 n_classes,
                 rnn_dropout = 0.0,
                 input_dropout = 0.0,
                 n_layers = 5, 
                 patch_size = 0,
                 patch_stride = 0,
                 ):
        super(SSMDecoder, self).__init__()
        
        self.neural_dim = neural_dim
        self.n_units = n_units
        self.n_classes = n_classes
        self.n_layers = n_layers 
        self.n_days = n_days

        self.rnn_dropout = rnn_dropout
        self.input_dropout = input_dropout
        
        self.patch_size = patch_size
        self.patch_stride = patch_stride

        # Parameters for the day-specific input layers
        self.day_layer_activation = nn.Softsign()

        self.day_weights = nn.ParameterList(
            [nn.Parameter(torch.eye(self.neural_dim)) for _ in range(self.n_days)]
        )
        self.day_biases = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, self.neural_dim)) for _ in range(self.n_days)]
        )

        self.day_layer_dropout = nn.Dropout(input_dropout)
        
        self.input_size = self.neural_dim

        if self.patch_size > 0:
            self.input_size *= self.patch_size
        self.ssm = S4Model(
            d_input = self.input_size,
            d_model = self.n_units,
            n_layers = self.n_layers,
            dropout = self.rnn_dropout)

        self.out = nn.Linear(self.n_units, self.n_classes)
        nn.init.xavier_uniform_(self.out.weight)

    def forward(self, x, day_idx, states = None, return_state = False):
        day_weights = torch.stack([self.day_weights[i] for i in day_idx], dim=0)
        day_biases = torch.cat([self.day_biases[i] for i in day_idx], dim=0).unsqueeze(1)

        # print("day weights shape", day_weights.shape)
        # print("day biases shape", day_biases.shape)

        x = torch.einsum("btd,bdk->btk", x, day_weights) + day_biases
        x = self.day_layer_activation(x)
        # print("x shape after day layer", x.shape)

        # Apply dropout to the ouput of the day specific layer
        if self.input_dropout > 0:
            x = self.day_layer_dropout(x)

        # (Optionally) Perform input concat operation
        if self.patch_size > 0: 
  
            x = x.unsqueeze(1)                      # [batches, 1, timesteps, feature_dim]
            # print("x shape after unsqueeze", x.shape)
            x = x.permute(0, 3, 1, 2)               # [batches, feature_dim, 1, timesteps]
            # print("x shape after permute", x.shape)
            # Extract patches using unfold (sliding window)
            x_unfold = x.unfold(3, self.patch_size, self.patch_stride)  # [batches, feature_dim, 1, num_patches, patch_size]
            # print("x shape after unfold", x_unfold.shape)
            # Remove dummy height dimension and rearrange dimensions
            x_unfold = x_unfold.squeeze(2)           # [batches, feature_dum, num_patches, patch_size]
            # print("x shape after squeeze", x_unfold.shape)
            x_unfold = x_unfold.permute(0, 2, 3, 1)  # [batches, num_patches, patch_size, feature_dim]
            # print("x shape after permute", x_unfold.shape)
            # Flatten last two dimensions (patch_size and features)
            x = x_unfold.reshape(x.size(0), x_unfold.size(1), -1) 
        #     print("x shape after reshape", x.shape)
        # print("--------------------------------------------------------------------")

        output = self.ssm(x)
        # print("output shape", output.shape)

        logits = self.out(output)
        # print("logits shape", logits.shape)
        return logits
