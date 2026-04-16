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

        # # Parameters for the day-specific input layers
        # self.day_layer_activation = nn.Softsign() # basically a shallower tanh 

        # # Set weights for day layers to be identity matrices so the model can learn its own day-specific transformations
        # self.day_weights = nn.ParameterList(
        #     [nn.Parameter(torch.eye(self.neural_dim)) for _ in range(self.n_days)]
        # )
        # self.day_biases = nn.ParameterList(
        #     [nn.Parameter(torch.zeros(1, self.neural_dim)) for _ in range(self.n_days)]
        # )

        # self.day_layer_dropout = nn.Dropout(input_dropout)

        self.shared_input_layer = nn.Linear(neural_dim, n_units)
        self.input_dropout = nn.Dropout(input_dropout)
        
        self.input_size = self.n_units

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

        # 增加对比学习投影头 (Projection Head)
        # 对比学习通常不直接在 GRU 输出上做，而是经过一个小 MLP
        self.contrastive_proj = nn.Sequential(
            nn.Linear(n_units, n_units),
            nn.ReLU(),
            nn.Linear(n_units, proj_dim)
        )

        # Prediciton head. Weight init to xavier
        self.out = nn.Linear(self.n_units, self.n_classes)
        nn.init.xavier_uniform_(self.out.weight)

        # Learnable initial hidden states
        # self.h0 = nn.Parameter(nn.init.xavier_uniform_(torch.zeros(1, 1, self.n_units)))
        h0 = nn.init.xavier_uniform_(torch.zeros(1, 1, self.n_units))
        self.register_buffer('h0', h0)

    def forward(self, x, day_idx, states = None, return_state = False, return_latent=False):
        '''
        x        (tensor)  - batch of examples (trials) of shape: (batch_size, time_series_length, neural_dim)
        day_idx  (tensor)  - tensor which is a list of day indexs corresponding to the day of each example in the batch x. 
        '''

        # # Apply day-specific layer to (hopefully) project neural data from the different days to the same latent space
        # day_weights = torch.stack([self.day_weights[i] for i in day_idx], dim=0)
        # day_biases = torch.cat([self.day_biases[i] for i in day_idx], dim=0).unsqueeze(1)

        # print("day weights shape", day_weights.shape)
        # print("day biases shape", day_biases.shape)

        # x = torch.einsum("btd,bdk->btk", x, day_weights) + day_biases
        # x = self.day_layer_activation(x)
        # print("x shape after day layer", x.shape)

        # # Apply dropout to the ouput of the day specific layer
        # if self.input_dropout > 0:
        #     x = self.day_layer_dropout(x)

        # 直接通过共享层
        x = self.shared_input_layer(x)
        x = self.input_dropout(x)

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
            # print("x shape after reshape", x.shape)
        
        # Determine initial hidden states
        if states is None:
            states = self.h0.expand(self.n_layers, x.shape[0], self.n_units).contiguous()
        print("state 0 shape", states.shape)

        # Pass input through RNN 
        output, hidden_states = self.gru(x, states)

        print("output shape", output.shape)

        # Compute logits
        logits = self.out(output)

        # 用于对比学习的特征 (取 GRU 最后一个时间步或者平均池化)
        # 这里建议使用平均池化来代表整句话的特征
        sentence_emb = torch.mean(output, dim=1) 
        proj_feat = self.contrastive_proj(sentence_emb)
        proj_feat = nn.functional.normalize(proj_feat, p=2, dim=1) # 归一化，方便计算余弦相似度
        
        print("logits shape", logits.shape)
        # if return_state:
        #     return logits, hidden_states
        print("--------------------------------------------------------------------")
        return logits, proj_feat
        

