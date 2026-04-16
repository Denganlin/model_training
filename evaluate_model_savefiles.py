import matplotlib.pyplot as plt
import numpy as np
import os
import torch
import numpy as np
import pandas as pd
import redis
from omegaconf import OmegaConf
import time
from tqdm import tqdm
import editdistance
import argparse

from rnn_model import GRUDecoder
from evaluate_model_helpers import *

# argument parser for command line arguments
parser = argparse.ArgumentParser(description='Evaluate a pretrained RNN model on the copy task dataset.')
parser.add_argument('--model_path', type=str, default='./trained_models/baseline_rnn',
                    help='Path to the pretrained model directory (relative to the current working directory).')
# parser.add_argument('--model_path', type=str, default='./trained_models/baseline_rnn_test_reverse',
#                     help='Path to the pretrained model directory (relative to the current working directory).')
parser.add_argument('--data_dir', type=str, default='../data/hdf5_data_final',
                    help='Path to the dataset directory (relative to the current working directory).')
parser.add_argument('--eval_type', type=str, default='val', choices=['val', 'test'],
                    help='Evaluation type: "val" for validation set, "test" for test set. '
                         'If "test", ground truth is not available.')
parser.add_argument('--csv_path', type=str, default='../data/t15_copyTaskData_description.csv',
                    help='Path to the CSV file with metadata about the dataset (relative to the current working directory).')
parser.add_argument('--gpu_number', type=int, default=1,
                    help='GPU number to use for RNN model inference. Set to -1 to use CPU.')
args = parser.parse_args()

# paths to model and data directories
# Note: these paths are relative to the current working directory
model_path = args.model_path
data_dir = args.data_dir

# define evaluation type
eval_type = args.eval_type  # can be 'val' or 'test'. if 'test', ground truth is not available

# load csv file
b2txt_csv_df = pd.read_csv(args.csv_path)

# load model args
model_args = OmegaConf.load(os.path.join(model_path, 'checkpoint/args.yaml'))

# set up gpu device
gpu_number = args.gpu_number
if torch.cuda.is_available() and gpu_number >= 0:
    if gpu_number >= torch.cuda.device_count():
        raise ValueError(f'GPU number {gpu_number} is out of range. Available GPUs: {torch.cuda.device_count()}')
    device = f'cuda:{gpu_number}'
    device = torch.device(device)
    print(f'Using {device} for model inference.')
else:
    if gpu_number >= 0:
        print(f'GPU number {gpu_number} requested but not available.')
    print('Using CPU for model inference.')
    device = torch.device('cpu')

# define model
model = GRUDecoder(
    neural_dim = model_args['model']['n_input_features'],
    n_units = model_args['model']['n_units'], 
    n_days = len(model_args['dataset']['sessions']),
    n_classes = model_args['dataset']['n_classes'],
    rnn_dropout = model_args['model']['rnn_dropout'],
    input_dropout = model_args['model']['input_network']['input_layer_dropout'],
    n_layers = model_args['model']['n_layers'],
    patch_size = model_args['model']['patch_size'],
    patch_stride = model_args['model']['patch_stride'],
)

# load model weights
checkpoint = torch.load(os.path.join(model_path, 'checkpoint/best_checkpoint'), weights_only=False)
# rename keys to not start with "module." (happens if model was saved with DataParallel)
for key in list(checkpoint['model_state_dict'].keys()):
    checkpoint['model_state_dict'][key.replace("module.", "")] = checkpoint['model_state_dict'].pop(key)
    checkpoint['model_state_dict'][key.replace("_orig_mod.", "")] = checkpoint['model_state_dict'].pop(key)
model.load_state_dict(checkpoint['model_state_dict'])  

# add model to device
model.to(device) 

# set model to eval mode
model.eval()

# load data for each session
test_data = {}
total_test_trials = 0
for session in model_args['dataset']['sessions']:
    files = [f for f in os.listdir(os.path.join(data_dir, session)) if f.endswith('.hdf5')]
    if f'data_{eval_type}.hdf5' in files:
        eval_file = os.path.join(data_dir, session, f'data_{eval_type}.hdf5')

        data = load_h5py_file(eval_file, b2txt_csv_df)
        test_data[session] = data

        total_test_trials += len(test_data[session]["neural_features"])
        print(f'Loaded {len(test_data[session]["neural_features"])} {eval_type} trials for session {session}.')
print(f'Total number of {eval_type} trials: {total_test_trials}')
print()

with tqdm(total=total_test_trials,
          desc='Predicting phoneme sequences',
          unit='trial') as pbar:

    for session, data in test_data.items():

        data['logits'] = []
        input_layer = model_args['dataset']['sessions'].index(session)

        for trial in range(len(data['neural_features'])):
            neural_input = data['neural_features'][trial]
            neural_input = np.expand_dims(neural_input, axis=0)
            neural_input = torch.tensor(
                neural_input,
                device=device,
                dtype=torch.bfloat16
            )
            # neural_input = torch.flip(neural_input, [1])
            logits = runSingleDecodingStep(
                neural_input,
                input_layer,
                model,
                model_args,
                device
            )
            # logits = np.flip(logits, axis=1)
            data['logits'].append(logits)
            pbar.update(1)

pbar.close()

def plot_phoneme_heatmap(
    logits,
    phoneme_map,
    title=None,
    save_path=None,
    vmax=None,
):
    """
    logits: (T, P) numpy array or torch tensor
    """
    if hasattr(logits, "detach"):
        logits = logits.detach().cpu().numpy()

    probs = np.exp(logits) / np.sum(np.exp(logits), axis=-1, keepdims=True)

    phoneme_labels = [phoneme_map[i] for i in range(len(phoneme_map))]

    plt.figure(figsize=(12, 4))
    plt.imshow(
        probs.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        vmax=vmax,
    )
    plt.colorbar(label="Probability")
    plt.yticks(range(len(phoneme_labels)), phoneme_labels)
    plt.xlabel("Time frame")
    plt.ylabel("Phoneme")
    if title is not None:
        plt.title(title)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200)
        plt.close()
    else:
        plt.show()

def decode_ctc_logits(logits, blank_id=0):
    """
    logits: (T, P)
    returns: list[int]
    """
    pred = np.argmax(logits, axis=-1)

    # remove blanks
    pred = [p for p in pred if p != blank_id]

    # remove consecutive duplicates
    pred = [pred[i] for i in range(len(pred)) if i == 0 or pred[i] != pred[i - 1]]

    return pred

import os
import pickle

def decode_and_collect_results(test_data, eval_type, LOGIT_TO_PHONEME):
    """
    Returns a serializable dictionary with:
      - logits (per trial)
      - decoded phoneme sequences
      - ground-truth labels (if available)
    """

    results = {}

    for session, data in test_data.items():
        session_results = []

        for trial in range(len(data['logits'])):
            # logits: (1, T, P) -> (T, P)
            logits = data['logits'][trial][0]
            logits_np = logits.astype(np.float32)  # ensure pickle-safe & compact

            # ---- CTC-style decoding (unchanged logic) ----
            pred_seq = np.argmax(logits_np, axis=-1)
            pred_seq = [int(p) for p in pred_seq if p != 0]
            pred_seq = [
                pred_seq[i]
                for i in range(len(pred_seq))
                if i == 0 or pred_seq[i] != pred_seq[i - 1]
            ]
            pred_phonemes = [LOGIT_TO_PHONEME[p] for p in pred_seq]

            trial_record = {
                "session": session,
                "block_num": int(data['block_num'][trial]),
                "trial_num": int(data['trial_num'][trial]),

                # 🔑 NEW: save logits
                "logits": logits_np,          # shape (T, P)

                # decoded output
                "predicted_phonemes": pred_phonemes,
            }

            if eval_type == "val":
                true_ids = data['seq_class_ids'][trial][:data['seq_len'][trial]]
                true_phonemes = [LOGIT_TO_PHONEME[p] for p in true_ids]

                trial_record.update({
                    "sentence_label": data['sentence_label'][trial],
                    "true_phonemes": true_phonemes,
                })

            session_results.append(trial_record)

        results[session] = session_results

    return results
def save_results(results, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved decoded results to: {save_path}")

def save_trial_visualization(
    trial_result,
    phoneme_map,
    save_dir,
):
    os.makedirs(save_dir, exist_ok=True)

    logits = trial_result["logits"]

    title = (
        f"Session {trial_result['session']} | "
        f"Block {trial_result['block_num']} | "
        f"Trial {trial_result['trial_num']}"
    )

    if "sentence_label" in trial_result:
        title += f"\nGT: {trial_result['sentence_label']}"

    save_path = os.path.join(
        save_dir,
        f"{trial_result['session']}_b{trial_result['block_num']}_t{trial_result['trial_num']}.png"
    )

    plot_phoneme_heatmap(
        logits,
        phoneme_map,
        title=title,
        save_path=save_path,
    )


results = decode_and_collect_results(
    test_data,
    eval_type,
    LOGIT_TO_PHONEME
)

save_results(
    results,
    save_path="gru_baseline/decoded_sentences.pkl"
)
# save_results(
#     results,
#     save_path="gru_baseline_reverse/decoded_sentences.pkl"
# )

