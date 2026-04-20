import torch 
from torch import nn

class GRUDecoder(nn.Module):
    '''
    Defines the GRU decoder

    This class combines day-specific input layers, a GRU, and an output classification layer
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
                 proj_dim=128
                 ):
        '''
        neural_dim  (int)      - number of channels in a single timestep (e.g. 512)
        n_units     (int)      - number of hidden units in each recurrent layer - equal to the size of the hidden state
        n_days      (int)      - number of days in the dataset
        n_classes   (int)      - number of classes 
        rnn_dropout    (float) - percentage of units to droupout during training
        input_dropout (float)  - percentage of input units to dropout during training
        n_layers    (int)      - number of recurrent layers 
        patch_size  (int)      - the number of timesteps to concat on initial input layer - a value of 0 will disable this "input concat" step 
        patch_stride(int)      - the number of timesteps to stride over when concatenating initial input 
        '''
        super(GRUDecoder, self).__init__()
        
        self.neural_dim = neural_dim
        self.n_units = n_units
        self.n_classes = n_classes
        self.n_layers = n_layers 
        self.n_days = n_days

        self.rnn_dropout = rnn_dropout
        # self.input_dropout = input_dropout
        
        self.patch_size = patch_size
        self.patch_stride = patch_stride

        self.shared_input_layer = nn.Linear(neural_dim, neural_dim)
        nn.init.eye_(self.shared_input_layer.weight)
        nn.init.zeros_(self.shared_input_layer.bias)

        self.shared_input_norm = nn.LayerNorm(neural_dim)
        self.input_activation = nn.Softsign()
        self.input_dropout = nn.Dropout(input_dropout)
        
        self.input_size = self.neural_dim
        # If we are using "strided inputs", then the input size of the first recurrent layer will actually be in_size * patch_size
        if self.patch_size > 0:
            self.input_size *= self.patch_size

        self.gru = nn.GRU(
            input_size = self.input_size,
            hidden_size = self.n_units,
            num_layers = self.n_layers,
            dropout = self.rnn_dropout, 
            batch_first = True, # The first dim of our input is the batch dim
            bidirectional = False,
        )

        # Set recurrent units to have orthogonal param init and input layers to have xavier init
        for name, param in self.gru.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            if "bias" in name:
                nn.init.zeros_(param)

        self.contrastive_proj = nn.Sequential(
            nn.Linear(n_units, n_units),
            nn.ReLU(),
            nn.Linear(n_units, proj_dim)
        )
        for module in self.contrastive_proj:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

        # Prediciton head. Weight init to xavier
        self.out = nn.Linear(self.n_units, self.n_classes)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        # Learnable initial hidden states
        # self.h0 = nn.Parameter(nn.init.xavier_uniform_(torch.zeros(1, 1, self.n_units)))
        h0 = nn.init.xavier_uniform_(torch.zeros(1, 1, self.n_units))
        self.register_buffer('h0', h0)

    def _apply_patch_extraction(self, x):
        if self.patch_size <= 0:
            return x

        x = x.unsqueeze(1)
        x = x.permute(0, 3, 1, 2)
        x_unfold = x.unfold(3, self.patch_size, self.patch_stride)
        x_unfold = x_unfold.squeeze(2)
        x_unfold = x_unfold.permute(0, 2, 3, 1)
        return x_unfold.reshape(x_unfold.size(0), x_unfold.size(1), -1)

    def _pool_valid_steps(self, output, input_lens):
        if input_lens is None:
            return output.mean(dim=1)

        input_lens = input_lens.clamp(min=1, max=output.size(1))
        step_ids = torch.arange(output.size(1), device=output.device).unsqueeze(0)
        mask = (step_ids < input_lens.unsqueeze(1)).unsqueeze(-1)
        pooled = (output * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp_min(1)
        return pooled / denom

    def forward(self, x, day_idx, states = None, return_state = False, return_latent=True, input_lens=None):
        '''
        x        (tensor)  - batch of examples (trials) of shape: (batch_size, time_series_length, neural_dim)
        day_idx  (tensor)  - tensor which is a list of day indexs corresponding to the day of each example in the batch x. 
        '''

        del day_idx

        x = self.shared_input_layer(x)
        x = self.shared_input_norm(x)
        x = self.input_activation(x)
        x = self.input_dropout(x)
        x = self._apply_patch_extraction(x)
        
        # Determine initial hidden states
        if states is None:
            states = self.h0.expand(self.n_layers, x.shape[0], self.n_units).contiguous()
        print("state 0 shape", states.shape)

        # Pass input through RNN 
        output, hidden_states = self.gru(x, states)

        print("output shape", output.shape)

        # Compute logits
        logits = self.out(output)

        sentence_emb = self._pool_valid_steps(output, input_lens)
        proj_feat = nn.functional.normalize(self.contrastive_proj(sentence_emb), p=2, dim=1)
        
        print("logits shape", logits.shape)
        print("--------------------------------------------------------------------")
        if return_state and return_latent:
            return logits, hidden_states, proj_feat
        if return_state:
            return logits, hidden_states
        if return_latent:
            return logits, proj_feat
        return logits
        

