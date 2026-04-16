import os
import torch
from torch.utils.data import Dataset 
import h5py
import numpy as np
from torch.nn.utils.rnn import pad_sequence
import math 

class BrainToTextDataset(Dataset):
    '''
    Dataset for brain-to-text data
    
    Returns an entire batch of data instead of a single example
    '''

    def __init__(
            self, 
            trial_indicies,
            n_batches,
            split = 'train', 
            batch_size = 64, 
            days_per_batch = 1, 
            random_seed = -1,
            must_include_days = None,
            feature_subset = None
            ): 
        '''
        trial_indicies:  (dict)      - dictionary with day numbers as keys and lists of trial indices as values
        n_batches:       (int)       - number of random training batches to create
        split:           (string)    - string specifying if this is a train or test dataset
        batch_size:      (int)       - number of examples to include in batch returned from __getitem_()
        days_per_batch:  (int)       - how many unique days can exist in a batch; this is important for making sure that updates 
                                       to individual day layers in the GRU are not excesively noisy. Validation data will always have 1 day per batch
        random_seed:     (int)       - seed to set for randomly assigning trials to a batch. If set to -1, trial assignment will be random
        must_include_days ([int])    - list of days that must be included in every batch
        feature_subset  ([int])      - list of neural feature indicies that should be the only features included in the neural data 
         '''
        
        # Set random seed for reproducibility
        if random_seed != -1:
            np.random.seed(random_seed)
            torch.manual_seed(random_seed)

        self.split = split

        # Ensure the split is valid
        if self.split not in ['train', 'test']:
            raise ValueError(f'split must be either "train" or "test". Received {self.split}')
        
        self.days_per_batch = days_per_batch

        self.batch_size = batch_size

        self.n_batches = n_batches

        self.days = {}
        self.n_trials = 0 
        self.trial_indicies = trial_indicies
        self.n_days = len(trial_indicies.keys())

        self.feature_subset = feature_subset

        # Calculate total number of trials in the dataset
        for d in trial_indicies:
            self.n_trials += len(trial_indicies[d]['trials'])

        if must_include_days is not None and len(must_include_days) > days_per_batch:
            raise ValueError(f'must_include_days must be less than or equal to days_per_batch. Received {must_include_days} and days_per_batch {days_per_batch}')
        
        if must_include_days is not None and len(must_include_days) > self.n_days and split != 'train':
            raise ValueError(f'must_include_days is not valid for test data. Received {must_include_days} and but only {self.n_days} in the dataset')
        
        if must_include_days is not None:
            # Map must_include_days to correct indicies if they are negative
            for i, d in enumerate(must_include_days):
                if d < 0: 
                    must_include_days[i] = self.n_days + d

        self.must_include_days = must_include_days    

        # Ensure that the days_per_batch is not greater than the number of days in the dataset. Raise error
        if self.split == 'train' and self.days_per_batch > self.n_days:
            raise ValueError(f'Requested days_per_batch: {days_per_batch} is greater than available days {self.n_days}.') 
        
        if self.split == 'train':
            self.sentence_to_trials = self._build_sentence_map()  
            self.batch_index = self.create_batch_index_train()
        else: 
            self.sentence_to_trials = {}
            self.batch_index = self.create_batch_index_test()
            self.n_batches = len(self.batch_index) # The validation data has a fixed amount of data 
    
    def _build_sentence_map(self):
        """建立 句子内容 -> [(day, trial_idx), ...] 的映射"""
        sentence_map = {}
        for day, info in self.trial_indicies.items():
            session_path = info['session_path']

            # 【调试代码】：打印绝对路径，确认文件是否存在
            abs_path = os.path.abspath(session_path)
            if not os.path.exists(abs_path):
                print(f"!!! 找不到文件: {abs_path}")

            with h5py.File(session_path, 'r') as h5:
                for idx in info['trials']:
                    # 读取 transcription 并转为 tuple (可哈希) 作为 key
                    text = tuple(h5[f'trial_{idx:04d}']['transcription'][:])
                    if text not in sentence_map:
                        sentence_map[text] = []
                    sentence_map[text].append((day, idx))
        return sentence_map
    
    def __len__(self):
        ''' 
        How many batches are in this dataset. 
        Because training data is sampled randomly, there is no fixed dataset length, 
        however this method is required for DataLoader to work 
        '''
        # return self.n_batches
        return len(self.batch_index)
    
    # def __getitem__(self, idx):
    #     ''' 
    #     Gets an entire batch of data from the dataset, not just a single item
    #     '''
    #     batch = {
    #         'input_features' : [],
    #         'seq_class_ids' : [],
    #         'n_time_steps' : [],
    #         'phone_seq_lens' : [],
    #         'day_indicies' : [],
    #         'transcriptions' : [],
    #         'block_nums' : [],
    #         'trial_nums' : [],
    #     }

    #     index = self.batch_index[idx]

    #     # Iterate through each day in the index
    #     for d in index.keys():

    #         # Open the hdf5 file for that day
    #         with h5py.File(self.trial_indicies[d]['session_path'], 'r') as f:

    #             # For each trial in the selected trials in that day
    #             for t in index[d]:
                    
    #                 try: 
    #                     g = f[f'trial_{t:04d}']

    #                     # Remove features is neccessary 
    #                     input_features = torch.from_numpy(g['input_features'][:]) # neural data
    #                     if self.feature_subset:
    #                         input_features = input_features[:,self.feature_subset]

    #                     batch['input_features'].append(input_features)

    #                     batch['seq_class_ids'].append(torch.from_numpy(g['seq_class_ids'][:]))  # phoneme labels
    #                     batch['transcriptions'].append(torch.from_numpy(g['transcription'][:])) # character level transcriptions
    #                     batch['n_time_steps'].append(g.attrs['n_time_steps']) # number of time steps in the trial - required since we are padding
    #                     batch['phone_seq_lens'].append(g.attrs['seq_len']) # number of phonemes in the label - required since we are padding
    #                     batch['day_indicies'].append(int(d)) # day index of each trial - required for the day specific layers 
    #                     batch['block_nums'].append(g.attrs['block_num'])
    #                     batch['trial_nums'].append(g.attrs['trial_num'])
                    
    #                 except Exception as e:
    #                     print(f'Error loading trial {t} from session {self.trial_indicies[d]["session_path"]}: {e}')
    #                     continue

    #     # Pad data to form a cohesive batch
    #     batch['input_features'] = pad_sequence(batch['input_features'], batch_first = True, padding_value = 0)
    #     batch['seq_class_ids'] = pad_sequence(batch['seq_class_ids'], batch_first = True, padding_value = 0)

    #     batch['n_time_steps'] = torch.tensor(batch['n_time_steps']) 
    #     batch['phone_seq_lens'] = torch.tensor(batch['phone_seq_lens'])
    #     batch['day_indicies'] = torch.tensor(batch['day_indicies'])
    #     batch['transcriptions'] = torch.stack(batch['transcriptions'])
    #     batch['block_nums'] = torch.tensor(batch['block_nums'])
    #     batch['trial_nums'] = torch.tensor(batch['trial_nums'])

    #     return batch

    def get_single_index_tuple(self, index):
        """
        将 DataLoader 传来的单个整数索引映射回 (day_index, trial_index)
        """
        curr_idx = 0
        # 遍历字典的 keys (day_idx)，并通过 key 访问对应的 trials 列表
        for day_idx in sorted(self.trial_indicies.keys()):
            # 获取这一天实际包含的 trial 列表
            trials_list = self.trial_indicies[day_idx]['trials']
            session_count = len(trials_list)

            if index < curr_idx + session_count:
                # 返回 (天数索引, 该天 trials 列表中的第几个 trial)
                local_idx = index - curr_idx
                return (day_idx, trials_list[local_idx])
            
            curr_idx += session_count
        
        raise IndexError(f"Index {index} out of range")

    def __getitem__(self, index):
        """
        index 此时是一个列表，例如: [(day_idx, trial_idx), (day_idx, trial_idx), ...]
        """
        # 如果 index 是一个整数（DataLoader 默认行为），说明采样逻辑没对齐
        # 我们强制要求 index 必须是我们在 batch_index 里定义的那个元组列表
        if isinstance(index, int):
            # 这是一个容错逻辑：如果只传了一个索引，我们找到对应的元组
            # 但在对比学习中，通常不应该走到这一步
            actual_indices = [self.get_single_index_tuple(index)]
        else:
            actual_indices = index
        
        # 1. 准备存放 Batch 数据的容器
        input_features = []
        seq_class_ids = []
        n_time_steps = []
        phone_seq_lens = []
        day_indicies = []
        transcriptions = []
        block_nums = []
        trial_nums = []

        # 2. 【核心修改】：遍历列表中的每一个 (day, trial_idx) 元组
        # 原代码可能是 for d in index.keys(): ...
        for day, trial_idx in actual_indices:
            # 获取该天的数据文件路径
            session_path = self.trial_indicies[day]['session_path']
            
            with h5py.File(session_path, 'r') as h5:
                # 读取具体的 trial 数据
                trial_data = h5[f'trial_{trial_idx:04d}']
                
                # 提取特征、标签、长度等信息
                # 注意：这里的 key 名（如 'input_features'）需与你的 HDF5 文件保持一致
                feats = torch.from_numpy(trial_data['input_features'][:])
                labels = torch.from_numpy(trial_data['seq_class_ids'][:])
                
                input_features.append(feats)
                seq_class_ids.append(labels)
                n_time_steps.append(feats.shape[0])
                phone_seq_lens.append(labels.shape[0])
                day_indicies.append(day)
                # transcription 用于对比学习的 ground truth 校验
                transcriptions.append(torch.from_numpy(trial_data['transcription'][:]))

        # 3. 对 batch 内的数据进行 padding
        # 这一步非常重要，因为不同 trial 的时间步长度不同
        input_features_padded = pad_sequence(input_features, batch_first=True)
        seq_class_ids_padded = pad_sequence(seq_class_ids, batch_first=True)

        # 4. 返回字典格式的 Batch
        return {
            'input_features': input_features_padded,
            'seq_class_ids': seq_class_ids_padded,
            'n_time_steps': torch.tensor(n_time_steps),
            'phone_seq_lens': torch.tensor(phone_seq_lens),
            'day_indicies': torch.tensor(day_indicies),
            'transcriptions': pad_sequence(transcriptions, batch_first=True),
            'block_nums': torch.tensor(block_nums),
            'trial_nums': torch.tensor(trial_nums)  
        }
    

    # def create_batch_index_train(self):
    #     '''
    #     Create an index that maps a batch_number to batch_size number of trials

    #     Each batch will have days_per_batch unique days of data, with the number of trials for each day evenly split between the days 
    #     (or as even as possible if batch_size is not divisible by days_per_batch)
    #     '''

    #     batch_index = {}

    #     # Precompute the days that are not in must_include_days
    #     if self.must_include_days is not None:
    #         non_must_include_days = [d for d in self.trial_indicies.keys() if d not in self.must_include_days]

    #     for batch_idx in range(self.n_batches):
    #         batch = {}

    #         # Which days will be used for this batch. Picked randomly without replacement
    #         # TODO: In the future we may want to consider sampling days in proportion to the number of trials in each day 

    #         # If must_include_days is not empty, we will use those days and then randomly sample the rest
    #         if self.must_include_days is not None and len(self.must_include_days) > 0:

    #             days = np.concatenate((self.must_include_days, np.random.choice(non_must_include_days, size = self.days_per_batch - len(self.must_include_days), replace = False)))
            
    #         # Otherwise we will select random days without replacement
    #         else: 
    #             days = np.random.choice(list(self.trial_indicies.keys()), size = self.days_per_batch, replace = False)
            
    #         # How many trials will be sampled from each day
    #         num_trials = math.ceil(self.batch_size / self.days_per_batch) # Use ceiling to make sure we get at least batch_size trials

    #         for d in days:

    #             # Trials are sampled with replacement, so if a day has less than (self.batch_size / days_per_batch trials) trials, it won't be a problem
    #             trial_idxs = np.random.choice(self.trial_indicies[d]['trials'], size = num_trials, replace = True)
    #             batch[d] = trial_idxs

    #         # Remove extra trials
    #         extra_trials = (num_trials * len(days)) - self.batch_size

    #         # While we still have extra trials, remove the last trial from a random day
    #         while extra_trials > 0: 
    #             d = np.random.choice(days)
    #             batch[d] = batch[d][:-1]
    #             extra_trials -= 1

    #         batch_index[batch_idx] = batch

    #     return batch_index

    def create_batch_index_train(self):
        """修改采样逻辑：确保 Batch 内包含跨天正例"""
        batch_indices = []
        # 我们假设 batch_size 是偶数，每对正例由同一句话的不同天组成
        num_pairs = self.batch_size // 2 

        # 将 keys 转换成一个固定的列表
        sentence_list = list(self.sentence_to_trials.keys())
        num_sentences = len(sentence_list)
        
        for _ in range(self.n_batches):
            current_batch = []
            # 随机选 num_pairs 个句子
            chosen_indices = np.random.choice(num_sentences, num_pairs, replace=True)
            
            for idx in chosen_indices:
                text = sentence_list[idx]
                all_occurrences = self.sentence_to_trials[text]
                if len(all_occurrences) >= 2:
                    # 选两个不同的发生实例（尽量选不同天的）
                    pair_idx = np.random.choice(len(all_occurrences), 2, replace=False)
                    current_batch.append(all_occurrences[pair_idx[0]])
                    current_batch.append(all_occurrences[pair_idx[1]])
                else:
                    # 如果这句子只有一次，就随便补一个其他的（虽然这样正例就少了）
                    current_batch.append(all_occurrences[0])
                    # 补一个随机的
                    random_day = np.random.choice(list(self.trial_indicies.keys()))
                    random_idx = np.random.choice(self.trial_indicies[random_day]['trials'])
                    current_batch.append((random_day, random_idx))
            
            batch_indices.append(current_batch)
        return batch_indices
    
    # def create_batch_index_test(self):
    #     '''
    #     Create an index that is all validation/testing data in batches of up to self.batch_size

    #     If a day does not have at least self.batch_size trials, then the batch size will be less than self.batch_size

    #     This index will ensures that every trial in the validation set is seen once and only once
    #     '''
    #     batch_index = {}
    #     batch_idx = 0
        
    #     for d in self.trial_indicies.keys():

    #         # Calculate how many batches we need for this day
    #         num_trials = len(self.trial_indicies[d]['trials'])
    #         num_batches = (num_trials + self.batch_size - 1) // self.batch_size 
            
    #         # Create batches for this day
    #         for i in range(num_batches):
    #             start_idx = i * self.batch_size
    #             end_idx = min((i + 1) * self.batch_size, num_trials)
                
    #             # Get the trial indices for this batch
    #             batch_trials = self.trial_indicies[d]['trials'][start_idx:end_idx]
                
    #             # Add to batch_index
    #             batch_index[batch_idx] = {d : batch_trials}
    #             batch_idx += 1
        
    #     return batch_index
    def create_batch_index_test(self):
        batch_indices = []
        for d in sorted(self.trial_indicies.keys()):
            trials = self.trial_indicies[d]['trials']
            # 按 batch_size 切分这一天的 trials
            for i in range(0, len(trials), self.batch_size):
                batch_segment = trials[i : i + self.batch_size]
                # 转换为 [(day, t1), (day, t2), ...] 的列表格式
                batch_indices.append([(d, t) for t in batch_segment])
        return batch_indices
        
def train_test_split_indicies(file_paths, test_percentage = 0.1, seed = -1, bad_trials_dict = None):
    '''
    Split data from file_paths into train and test splits 
    Returns two dictionaries that detail which trials in each day will be a part of that split:
    Example: 
        {
            0: trials[1,2,3], session_path: 'path'
            1: trials[2,5,6], session_path: 'path'
        }

    Args:
        file_paths (list): List of file paths to the hdf5 files containing the data
        test_percentage (float): Percentage of trials to use for testing. 0 will use all trials for training, 1 will use all trials for testing
        seed (int): Seed for reproducibility. If set to -1, the split will be random
        bad_trials_dict (dict): Dictionary of trials to exclude from the dataset. Formatted as:
            {
                'session_name_1': {block_num_1: [trial_nums], block_num_2: [trial_nums], ...},
                'session_name_2': {block_num_1: [trial_nums], block_num_2: [trial_nums], ...},
                ...
            }
    '''
    # Set seed for reporoducibility
    if seed != -1:
        np.random.seed(seed)

    # Get trials in each day
    trials_per_day = {}
    for i, path in enumerate(file_paths):
        session = [s for s in path.split('/') if (s.startswith('t15.20') or s.startswith('t12.20'))][0]

        good_trial_indices = []

        if os.path.exists(path):
            with h5py.File(path, 'r') as f:
                num_trials = len(list(f.keys()))
                for t in range(num_trials):
                    key = f'trial_{t:04d}'
                    
                    block_num = f[key].attrs['block_num']
                    trial_num = f[key].attrs['trial_num']

                    if (
                        bad_trials_dict is not None
                        and session in bad_trials_dict
                        and str(block_num) in bad_trials_dict[session]
                        and trial_num in bad_trials_dict[session][str(block_num)]
                    ):
                        # print(f'Bad trial: {session}_{block_num}_{trial_num}')
                        continue

                    good_trial_indices.append(t)

        trials_per_day[i] = {'num_trials': len(good_trial_indices), 'trial_indices': good_trial_indices, 'session_path': path}

    # Pick test_percentage of trials from each day for testing and (1 - test_percentage) for training
    train_trials = {}
    test_trials = {}

    for day in trials_per_day.keys():

        num_trials = trials_per_day[day]['num_trials']

        # Generate all trial indices for this day (assuming 0-indexed)
        all_trial_indices = trials_per_day[day]['trial_indices']

        # If test_percentage is 0 or 1, we can just assign all trials to either train or test
        if test_percentage == 0:
            train_trials[day] = {'trials' : all_trial_indices, 'session_path' : trials_per_day[day]['session_path']}
            test_trials[day] = {'trials' : [], 'session_path' : trials_per_day[day]['session_path']}
            continue
        
        elif test_percentage == 1:
            train_trials[day] = {'trials' : [], 'session_path' : trials_per_day[day]['session_path']}
            test_trials[day] = {'trials' : all_trial_indices, 'session_path' : trials_per_day[day]['session_path']}
            continue    

        else:
            # Calculate how many trials to use for testing
            num_test = max(1, int(num_trials * test_percentage))
            
            # Randomly select indices for testing
            test_indices = np.random.choice(all_trial_indices, size=num_test, replace=False).tolist()
            
            # Remaining indices go to training
            train_indices = [idx for idx in all_trial_indices if idx not in test_indices]
            
            # Store the split indices
            train_trials[day] = {'trials' : train_indices, 'session_path' : trials_per_day[day]['session_path']}
            test_trials[day] = {'trials' : test_indices, 'session_path' : trials_per_day[day]['session_path']}
    
    return train_trials, test_trials