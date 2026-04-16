"""
生成N-best候选音素序列和文本转录
类似于 generate_10_candidate_5gram.ipynb 的功能，但使用新的数据集格式
"""

import os
import h5py
import pickle
import numpy as np
import torch
import redis
import time
from tqdm import tqdm
import argparse

from rnn_model import GRUDecoder
from evaluate_model_helpers import (
    LOGIT_TO_PHONEME,
    _extract_transcription,
    rearrange_speech_logits_pt,
    runSingleDecodingStep,
    reset_remote_language_model,
    send_logits_to_remote_lm,
    finalize_remote_lm,
    get_current_redis_time_ms,
)
from omegaconf import OmegaConf


def k_best_sum(matrix, k):
    """
    从概率矩阵中找出top-k最优路径
    从 generate_10_candidate_5gram.ipynb 复制
    """
    n_rows, n_cols = matrix.shape
    
    row = matrix[0]
    top_k_indices = np.argsort(row)[-k:][::-1]
    top_k_tuples = [(-row[i], [i]) for i in top_k_indices]
    
    for i in range(1, n_rows):
        row = matrix[i]
        top_k_indices = np.argsort(row)[-k:][::-1]
        old_tuples = top_k_tuples
        top_k_tuples = []
        for index in top_k_indices:
            for t in old_tuples:
                top_k_tuples.append((t[0] - row[index], t[1] + [index]))
        top_k_tuples = sorted(top_k_tuples, key=lambda x: x[0])[:k]
    
    best_indices = [t[1] for t in top_k_tuples]
    result = np.array(best_indices)
    
    return result


def load_hdf5_data(data_dir, eval_type='test'):
    """
    加载HDF5数据集
    
    Args:
        data_dir: 数据集根目录，如 r"D:/hdf5_data_final"
        eval_type: 'train', 'val', 或 'test'
    
    Returns:
        test_data: 字典，键为session名称，值为数据字典
    """
    test_data = {}
    total_trials = 0
    
    # 遍历所有session目录
    sessions = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    sessions = sorted(sessions)  # 按名称排序
    
    for session in sessions:
        session_dir = os.path.join(data_dir, session)
        eval_file = os.path.join(session_dir, f'data_{eval_type}.hdf5')
        
        if not os.path.exists(eval_file):
            continue
        
        print(f'Loading {session}...')
        
        data = {
            'neural_features': [],
            'seq_class_ids': [],
            'transcriptions': [],
            'trial_names': [],
        }
        
        with h5py.File(eval_file, 'r') as f:
            trial_keys = sorted([k for k in f.keys() if k.startswith('trial_')])
            
            for trial_key in trial_keys:
                trial_group = f[trial_key]
                
                # 加载神经特征
                neural_features = trial_group['input_features'][:]
                data['neural_features'].append(neural_features)
                
                # 加载音素序列（如果存在）
                if 'seq_class_ids' in trial_group:
                    seq_class_ids = trial_group['seq_class_ids'][:]
                    data['seq_class_ids'].append(seq_class_ids)
                else:
                    data['seq_class_ids'].append(None)
                
                # 加载转录文本（如果存在）
                if 'transcription' in trial_group:
                    transcription = trial_group['transcription'][:]
                    transcription_str = _extract_transcription(transcription)
                    data['transcriptions'].append(transcription_str)
                else:
                    data['transcriptions'].append(None)
                
                data['trial_names'].append(trial_key)
        
        test_data[session] = data
        total_trials += len(data['neural_features'])
        print(f'  Loaded {len(data["neural_features"])} trials')
    
    print(f'\nTotal trials: {total_trials}')
    return test_data, sessions


def main():
    parser = argparse.ArgumentParser(description='Generate N-best predictions using pretrained RNN + 3gram LM')
    parser.add_argument('--model_path', type=str,default='trained_models/baseline_rnn',
                        help='Path to the pretrained model directory')
    parser.add_argument('--data_dir', type=str, default='../data/hdf5_data_final',
                        help='Path to the HDF5 dataset directory')
    parser.add_argument('--eval_type', type=str, default='test', choices=['train', 'val', 'test'],
                        help='Evaluation dataset type')
    parser.add_argument('--output_dir', type=str, default='./nbest_output',
                        help='Output directory for pickle files')
    parser.add_argument('--gpu_number', type=int, default=0, choices=[0,1,2,3,4,5,6,7],
                        help='GPU number to use (-1 for CPU)')
    parser.add_argument('--n_best', type=int, default=10,
                        help='Number of best candidates to generate')
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置设备
    if torch.cuda.is_available() and args.gpu_number >= 0:
        device = torch.device(f'cuda:{args.gpu_number}')
        print(f'Using {device}')
    else:
        device = torch.device('cpu')
        print('Using CPU')
    
    # 加载模型配置
    print('\n=== Loading Model ===')
    model_args = OmegaConf.load(os.path.join(args.model_path, 'checkpoint/args.yaml'))
    
    # 定义模型
    model = GRUDecoder(
        neural_dim=model_args['model']['n_input_features'],
        n_units=model_args['model']['n_units'], 
        n_days=len(model_args['dataset']['sessions']),
        n_classes=model_args['dataset']['n_classes'],
        rnn_dropout=model_args['model']['rnn_dropout'],
        input_dropout=model_args['model']['input_network']['input_layer_dropout'],
        n_layers=model_args['model']['n_layers'],
        patch_size=model_args['model']['patch_size'],
        patch_stride=model_args['model']['patch_stride'],
    )
    
    # 加载模型权重
    checkpoint = torch.load(os.path.join(args.model_path, 'checkpoint/best_checkpoint'), 
                           weights_only=False)
    for key in list(checkpoint['model_state_dict'].keys()):
        checkpoint['model_state_dict'][key.replace("module.", "")] = checkpoint['model_state_dict'].pop(key)
        checkpoint['model_state_dict'][key.replace("_orig_mod.", "")] = checkpoint['model_state_dict'].pop(key)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print('Model loaded successfully')
    
    # 加载数据集
    print('\n=== Loading Dataset ===')
    test_data, sessions = load_hdf5_data(args.data_dir, args.eval_type)
    
    # 创建session到input_layer的映射
    session_to_layer = {}
    for session in sessions:
        if session in model_args['dataset']['sessions']:
            session_to_layer[session] = model_args['dataset']['sessions'].index(session)
        else:
            print(f'Warning: Session {session} not in model training sessions, using layer 0')
            session_to_layer[session] = 0
    
    # 第一步：生成logits
    print('\n=== Generating Logits ===')
    total_trials = sum(len(data['neural_features']) for data in test_data.values())
    
    with torch.no_grad():
        with tqdm(total=total_trials, desc='RNN Forward Pass', unit='trial') as pbar:
            for session, data in test_data.items():
                data['logits'] = []
                input_layer = session_to_layer[session]
                
                for trial_idx in range(len(data['neural_features'])):
                    neural_input = data['neural_features'][trial_idx]
                    neural_input = np.expand_dims(neural_input, axis=0)
                    neural_input = torch.tensor(neural_input, device=device, dtype=torch.bfloat16)
                    
                    # 运行解码
                    logits = runSingleDecodingStep(neural_input, input_layer, model, model_args, device)
                    data['logits'].append(logits)
                    
                    pbar.update(1)
    
    # 第二步：生成N-best音素序列
    print('\n=== Generating N-best Phoneme Sequences ===')
    nbestPhonemes = []
    
    with tqdm(total=total_trials, desc='Phoneme Decoding', unit='trial') as pbar:
        for session, data in test_data.items():
            for trial_idx in range(len(data['logits'])):
                logits = data['logits'][trial_idx][0]  # shape: [time_steps, n_classes]
                
                # 使用k_best_sum找top-k路径
                decodedSeqs = k_best_sum(logits, args.n_best)
                
                nbestP = []
                for decodedSeq in decodedSeqs:
                    # 去除连续重复
                    decodedSeq = torch.unique_consecutive(torch.tensor(decodedSeq), dim=-1)
                    decodedSeq = decodedSeq.cpu().detach().numpy()
                    # 去除blank (0)
                    decodedSeq = np.array([i for i in decodedSeq if i != 0])
                    
                    # 转换为音素字符串
                    phoneme_list = [LOGIT_TO_PHONEME[i] for i in decodedSeq if i < len(LOGIT_TO_PHONEME)]
                    phoneme_string = " ".join(phoneme_list)
                    nbestP.append(phoneme_string)
                
                nbestPhonemes.append(nbestP)
                pbar.update(1)
    
    # 第三步：使用语言模型生成N-best文本转录
    print('\n=== Generating N-best Transcriptions (Language Model) ===')
    print('Connecting to Redis language model...')
    
    r = redis.Redis(host='localhost', port=6379, db=0)
    r.flushall()
    
    # 定义Redis流
    remote_lm_input_stream = 'remote_lm_input'
    remote_lm_output_partial_stream = 'remote_lm_output_partial'
    remote_lm_output_final_stream = 'remote_lm_output_final'
    
    # 初始化时间戳
    remote_lm_output_partial_lastEntrySeen = get_current_redis_time_ms(r)
    remote_lm_output_final_lastEntrySeen = get_current_redis_time_ms(r)
    remote_lm_done_resetting_lastEntrySeen = get_current_redis_time_ms(r)
    
    nbestTranscriptions = []
    
    with tqdm(total=total_trials, desc='Language Model Decoding', unit='trial') as pbar:
        for session, data in test_data.items():
            for trial_idx in range(len(data['logits'])):
                # 重排logits: [BLANK, phonemes, SIL] -> [BLANK, SIL, phonemes]
                logits = rearrange_speech_logits_pt(data['logits'][trial_idx])[0]
                
                # 重置语言模型
                remote_lm_done_resetting_lastEntrySeen = reset_remote_language_model(
                    r, remote_lm_done_resetting_lastEntrySeen
                )
                
                # 发送logits到语言模型
                remote_lm_output_partial_lastEntrySeen, decoded = send_logits_to_remote_lm(
                    r,
                    remote_lm_input_stream,
                    remote_lm_output_partial_stream,
                    remote_lm_output_partial_lastEntrySeen,
                    logits,
                )
                
                # 最终化语言模型输出
                remote_lm_output_final_lastEntrySeen, lm_out = finalize_remote_lm(
                    r,
                    remote_lm_output_final_stream,
                    remote_lm_output_final_lastEntrySeen,
                )
                
                # 获取候选句子
                candidate_sentences = lm_out['candidate_sentences']
                # 只取前N个
                candidate_sentences = candidate_sentences[:args.n_best]
                # 如果不足N个，用空字符串填充
                while len(candidate_sentences) < args.n_best:
                    candidate_sentences.append('')
                
                nbestTranscriptions.append(candidate_sentences)
                pbar.update(1)
    
    # 保存结果
    print('\n=== Saving Results ===')

    # 1. 保存N-best音素预测
    phoneme_output = os.path.join(args.output_dir, f'nbestPhonemes_{args.eval_type}.pkl')
    with open(phoneme_output, 'wb') as f:
        pickle.dump(nbestPhonemes, f)
    print(f'Saved: {phoneme_output}')

    # 2. 如果有文本预测，也保存
    if 'nbestTranscriptions' in locals():
        transcription_output = os.path.join(args.output_dir, f'nbestTranscriptions_{args.eval_type}.pkl')
        with open(transcription_output, 'wb') as f:
            pickle.dump(nbestTranscriptions, f)
        print(f'Saved: {transcription_output}')

    # 3. 收集ground truth数据
    true_sentences = []
    true_phonemes = []
    metadata = {
        'sessions': [],
        'trial_names': [],
    }

    for session, data in test_data.items():
        for trial_idx in range(len(data['trial_names'])):
            metadata['sessions'].append(session)
            metadata['trial_names'].append(data['trial_names'][trial_idx])
            
            # 真实句子
            true_sentence = data['transcriptions'][trial_idx] if data['transcriptions'][trial_idx] else ''
            true_sentences.append(true_sentence)
            
            # 真实音素
            if data['seq_class_ids'][trial_idx] is not None:
                gt_phonemes = [LOGIT_TO_PHONEME[i] for i in data['seq_class_ids'][trial_idx] 
                            if i > 0 and i < len(LOGIT_TO_PHONEME)]
                gt_phoneme_str = " ".join(gt_phonemes)
                true_phonemes.append(gt_phoneme_str)
            else:
                true_phonemes.append('')

    # 4. 保存真实句子
    true_sentence_output = os.path.join(args.output_dir, f'true_sentences_{args.eval_type}.pkl')
    with open(true_sentence_output, 'wb') as f:
        pickle.dump(true_sentences, f)
    print(f'Saved: {true_sentence_output}')

    # 5. 保存真实音素
    true_phoneme_output = os.path.join(args.output_dir, f'true_phonemes_{args.eval_type}.pkl')
    with open(true_phoneme_output, 'wb') as f:
        pickle.dump(true_phonemes, f)
    print(f'Saved: {true_phoneme_output}')

    # 6. 保存元数据
    metadata_output = os.path.join(args.output_dir, f'metadata_{args.eval_type}.pkl')
    with open(metadata_output, 'wb') as f:
        pickle.dump(metadata, f)
    print(f'Saved: {metadata_output}')

    print('\n=== Summary ===')
    print(f'Total trials: {len(true_sentences)}')
    print(f'Ground truth:')
    print(f'  - With transcription: {sum(1 for s in true_sentences if s)}')
    print(f'  - With phonemes: {sum(1 for p in true_phonemes if p)}')
    print(f'Output directory: {args.output_dir}')
    print('Done !')


if __name__ == '__main__':
    main()