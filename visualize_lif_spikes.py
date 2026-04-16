import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
import argparse

# 改后的模型
from lqssm_model_vis import SSMDecoderVis
from lq_ssm_vis import S4ModelVis

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True, help='Path to a single .hdf5 trial file')
    parser.add_argument('--session_idx', type=int, default=0, help='Index of session in model args')
    parser.add_argument('--trial_idx', type=int, default=0)
    args = parser.parse_args()

    model_args = OmegaConf.load(os.path.join(args.model_path, 'checkpoint/args.yaml'))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device('cpu')
    
    # model
    model = SSMDecoderVis(
        neural_dim=model_args.model.n_input_features,
        n_units=model_args.model.n_units,
        n_days=len(model_args.dataset.sessions),
        n_classes=model_args.dataset.n_classes,
        rnn_dropout=model_args.model.rnn_dropout,
        input_dropout=model_args.model.input_network.input_layer_dropout,
        n_layers=model_args.model.n_layers,
        patch_size=model_args.model.patch_size,
        patch_stride=model_args.model.patch_stride,
    )
    
    # Load weights
    ckpt = torch.load(
        os.path.join(args.model_path, 'checkpoint/best_checkpoint'),
        map_location='cpu',
        weights_only=False  # 关 weights_only
    )
    state_dict = {k.replace('module.', '').replace('_orig_mod.', ''): v for k, v in ckpt['model_state_dict'].items()}
    model.load_state_dict(state_dict)
    model.to(device).eval()

    # Load data
    import h5py
    with h5py.File(args.data_path, 'r') as f:
        key = list(f.keys())[args.trial_idx]
        neural_features = f[key]['input_features'][:]
    x = torch.tensor(neural_features, dtype=torch.float32).unsqueeze(0).to(device)  # (1, T, D)

    # inference with spike
    with torch.no_grad():
        logits, all_spikes = model(x, day_idx=torch.tensor([args.session_idx]).to(device), return_spikes=True)

    # spikes per layer
    n_layers = len(all_spikes)
    fig, axes = plt.subplots(n_layers, 1, figsize=(12, 2 * n_layers), sharex=True)
    if n_layers == 1:
        axes = [axes]

    for i, spk in enumerate(all_spikes):
        spk = spk[0]  # (H, L)
        firing_rate = spk.mean(dim=0).numpy()  # average o channels
        #axes[i].plot(firing_rate, color='black')
        axes[i].imshow(spk.numpy(), aspect='auto', cmap='Greys', interpolation='nearest')
        axes[i].set_ylabel(f'Layer {i+1}\nFiring')
        axes[i].grid(True)

    axes[-1].set_xlabel('Time Step')
    plt.suptitle('LIF Neuron Average Firing per Layer')
    plt.tight_layout()
    plt.savefig(os.path.join(args.model_path, 'lif_firing.png'), dpi=150)
    print(f"Saved firing rate plot to {os.path.join(args.model_path, 'lif_firing.png')}")


    fig, axes = plt.subplots(n_layers, 1, figsize=(12, 2 * n_layers), sharex=True)
    if n_layers == 1:
        axes = [axes]

    for i, spk in enumerate(all_spikes):
        spk = spk[0]  # (H, L)
        firing_rate = spk.mean(dim=0).numpy()  # average o channels
        axes[i].plot(firing_rate, color='black')
        #axes[i].imshow(spk.numpy(), aspect='auto', cmap='Greys', interpolation='nearest')
        axes[i].set_ylabel(f'Layer {i+1}\nFiring Rate')
        axes[i].grid(True)

    axes[-1].set_xlabel('Time Step')
    plt.suptitle('LIF Neuron Average Firing Rate per Layer')
    plt.tight_layout()
    plt.savefig(os.path.join(args.model_path, 'lif_firing_rates.png'), dpi=150)
    print(f"Saved firing rate plot to {os.path.join(args.model_path, 'lif_firing_rates.png')}")

    # total spike count per layer
    for i, spk in enumerate(all_spikes):
        total_spikes = spk.sum().item()
        avg_per_neuron = spk.mean().item()
        print(f"Layer {i+1}: Total spikes = {total_spikes:.0f}, Avg /neuron /timestep = {avg_per_neuron:.4f}")

if __name__ == '__main__':
    main()