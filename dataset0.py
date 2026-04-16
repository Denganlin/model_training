import os
import torch
from torch.utils.data import Dataset 
import h5py
import numpy as np
from torch.nn.utils.rnn import pad_sequence
import math 

class BrainToTextDatasetConstractive(Dataset):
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
            self.batch_index = self.create_batch_index_train()
        else: 
            self.batch_index = self.create_batch_index_test()
            self.n_batches = len(self.batch_index.keys()) # The validation data has a fixed amount of data 

        self.sentence_to_trials = self._build_sentence_map()
    
    def __len__(self):
        ''' 
        How many batches are in this dataset. 
        Because training data is sampled randomly, there is no fixed dataset length, 
        however this method is required for DataLoader to work 
        '''
        return self.n_batches
    
    def _build_sentence_map(self):
        """
        建立一个字典：{ 句子内容(hash): { 天1: [trial_ids], 天2: [trial_ids] } }
        """
        sentence_map = {}
        for d in self.trial_indicies:
            with h5py.File(self.trial_indicies[d]['session_path'], 'r') as f:
                for t in self.trial_indicies[d]['trials']:
                    # 获取该 trial 的转录文本作为唯一标识
                    transcription = tuple(f[f'trial_{t:04d}']['transcription'][:].tolist())
                    if transcription not in sentence_map:
                        sentence_map[transcription] = {}
                    if d not in sentence_map[transcription]:
                        sentence_map[transcription][d] = []
                    sentence_map[transcription][d].append(t)
        return sentence_map
    
    def _empty_batch(self):
        return {
            'input_features': [],
            'seq_class_ids': [],
            'n_time_steps': [],
            'phone_seq_lens': [],
            'day_indicies': [],
            'transcriptions': [],
            'block_nums': [],
            'trial_nums': [],
        }
    def _load_trial(self, f, t, d):
        """
        f: 打开的 h5py 文件对象
        t: trial 索引
        d: 天索引 (day_index)
        """
        g = f[f'trial_{t:04d}']
        input_features = torch.from_numpy(g['input_features'][:])
        
        # 如果设置了特征子集，进行筛选
        if self.feature_subset:
            input_features = input_features[:, self.feature_subset]
            
        return {
            'input_features': input_features,
            'seq_class_ids': torch.from_numpy(g['seq_class_ids'][:]),
            'transcription': torch.from_numpy(g['transcription'][:]),
            'n_time_steps': g.attrs['n_time_steps'],
            'phone_seq_lens': g.attrs['seq_len'],
            'day_index': int(d),
            'block_num': g.attrs['block_num'],
            'trial_num': g.attrs['trial_num']
        }
    def _add_to_batch(self, batch_dict, trial_data):
        batch_dict['input_features'].append(trial_data['input_features'])
        batch_dict['seq_class_ids'].append(trial_data['seq_class_ids'])
        batch_dict['transcriptions'].append(trial_data['transcription'])
        batch_dict['n_time_steps'].append(trial_data['n_time_steps'])
        batch_dict['phone_seq_lens'].append(trial_data['phone_seq_lens'])
        batch_dict['day_indicies'].append(trial_data['day_index'])
        batch_dict['block_nums'].append(trial_data['block_num'])
        batch_dict['trial_nums'].append(trial_data['trial_num'])
    def _finalize_batch(self, batch):
        # 对神经信号和标签进行补齐，使之长短一致
        batch['input_features'] = pad_sequence(batch['input_features'], batch_first=True, padding_value=0)
        batch['seq_class_ids'] = pad_sequence(batch['seq_class_ids'], batch_first=True, padding_value=0)
        # 转换其他列表为 Tensor
        batch['n_time_steps'] = torch.tensor(batch['n_time_steps']) 
        batch['phone_seq_lens'] = torch.tensor(batch['phone_seq_lens'])
        batch['day_indicies'] = torch.tensor(batch['day_indicies'])
        batch['transcriptions'] = torch.stack(batch['transcriptions'])
        batch['block_nums'] = torch.tensor(batch['block_nums'])
        batch['trial_nums'] = torch.tensor(batch['trial_nums'])
        return batch
    
    def __getitem__(self, idx):
        ''' 
        Gets an entire batch of data from the dataset, not just a single item
        '''
        batch_a = self._empty_batch()
        batch_b = self._empty_batch()

        index = self.batch_index[idx]

        # # Iterate through each day in the index
        # for d in index.keys():

        #     # Open the hdf5 file for that day
        #     with h5py.File(self.trial_indicies[d]['session_path'], 'r') as f:

        #         # For each trial in the selected trials in that day
        #         for t in index[d]:
                    
        #             try: 
        #                 g = f[f'trial_{t:04d}']

        #                 # Remove features is neccessary 
        #                 input_features = torch.from_numpy(g['input_features'][:]) # neural data
        #                 if self.feature_subset:
        #                     input_features = input_features[:,self.feature_subset]

        #                 batch['input_features'].append(input_features)

        #                 batch['seq_class_ids'].append(torch.from_numpy(g['seq_class_ids'][:]))  # phoneme labels
        #                 batch['transcriptions'].append(torch.from_numpy(g['transcription'][:])) # character level transcriptions
        #                 batch['n_time_steps'].append(g.attrs['n_time_steps']) # number of time steps in the trial - required since we are padding
        #                 batch['phone_seq_lens'].append(g.attrs['seq_len']) # number of phonemes in the label - required since we are padding
        #                 batch['day_indicies'].append(int(d)) # day index of each trial - required for the day specific layers 
        #                 batch['block_nums'].append(g.attrs['block_num'])
        #                 batch['trial_nums'].append(g.attrs['trial_num'])
                    
        #             except Exception as e:
        #                 print(f'Error loading trial {t} from session {self.trial_indicies[d]["session_path"]}: {e}')
        #                 continue

        # # Pad data to form a cohesive batch
        # batch['input_features'] = pad_sequence(batch['input_features'], batch_first = True, padding_value = 0)
        # batch['seq_class_ids'] = pad_sequence(batch['seq_class_ids'], batch_first = True, padding_value = 0)

        # batch['n_time_steps'] = torch.tensor(batch['n_time_steps']) 
        # batch['phone_seq_lens'] = torch.tensor(batch['phone_seq_lens'])
        # batch['day_indicies'] = torch.tensor(batch['day_indicies'])
        # batch['transcriptions'] = torch.stack(batch['transcriptions'])
        # batch['block_nums'] = torch.tensor(batch['block_nums'])
        # batch['trial_nums'] = torch.tensor(batch['trial_nums'])

        # return batch

        for d_a, trials_a in index.items():
            with h5py.File(self.trial_indicies[d_a]['session_path'], 'r') as f:
                for t_a in trials_a:
                    # 1. 提取样本 A 的数据
                    data_a = self._load_trial(f, t_a, d_a)
                    self._add_to_batch(batch_a, data_a)
                    
                    # 2. 寻找正例样本 B (跨天寻找相同句子)
                    trans = tuple(data_a['transcription'].tolist())
                    possible_days = list(self.sentence_to_trials[trans].keys())
                    
                    # 尽量选和 d_a 不同的一天
                    other_days = [d for d in possible_days if d != d_a]
                    d_b = np.random.choice(other_days) if other_days else d_a
                    t_b = np.random.choice(self.sentence_to_trials[trans][d_b])
                    
                    # 3. 提取样本 B 的数据
                    with h5py.File(self.trial_indicies[d_b]['session_path'], 'r') as f_b:
                        data_b = self._load_trial(f_b, t_b, d_b)
                        self._add_to_batch(batch_b, data_b)

        # 最后对 batch_a 和 batch_b 分别进行 pad_sequence（逻辑同你原代码）
        batch_a = self._finalize_batch(batch_a)
        batch_b = self._finalize_batch(batch_b)

        if self.split == 'train':
            return batch_a, batch_b
        else:
            return batch_a
    

    def create_batch_index_train(self):
        '''
        Create an index that maps a batch_number to batch_size number of trials

        Each batch will have days_per_batch unique days of data, with the number of trials for each day evenly split between the days 
        (or as even as possible if batch_size is not divisible by days_per_batch)
        '''

        batch_index = {}

        # Precompute the days that are not in must_include_days
        if self.must_include_days is not None:
            non_must_include_days = [d for d in self.trial_indicies.keys() if d not in self.must_include_days]

        for batch_idx in range(self.n_batches):
            batch = {}

            # Which days will be used for this batch. Picked randomly without replacement
            # TODO: In the future we may want to consider sampling days in proportion to the number of trials in each day 

            # If must_include_days is not empty, we will use those days and then randomly sample the rest
            if self.must_include_days is not None and len(self.must_include_days) > 0:

                days = np.concatenate((self.must_include_days, np.random.choice(non_must_include_days, size = self.days_per_batch - len(self.must_include_days), replace = False)))
            
            # Otherwise we will select random days without replacement
            else: 
                days = np.random.choice(list(self.trial_indicies.keys()), size = self.days_per_batch, replace = False)
            
            # How many trials will be sampled from each day
            num_trials = math.ceil(self.batch_size / self.days_per_batch) # Use ceiling to make sure we get at least batch_size trials

            for d in days:

                # Trials are sampled with replacement, so if a day has less than (self.batch_size / days_per_batch trials) trials, it won't be a problem
                trial_idxs = np.random.choice(self.trial_indicies[d]['trials'], size = num_trials, replace = True)
                batch[d] = trial_idxs

            # Remove extra trials
            extra_trials = (num_trials * len(days)) - self.batch_size

            # While we still have extra trials, remove the last trial from a random day
            while extra_trials > 0: 
                d = np.random.choice(days)
                batch[d] = batch[d][:-1]
                extra_trials -= 1

            batch_index[batch_idx] = batch

        return batch_index
    
    def create_batch_index_test(self):
        '''
        Create an index that is all validation/testing data in batches of up to self.batch_size

        If a day does not have at least self.batch_size trials, then the batch size will be less than self.batch_size

        This index will ensures that every trial in the validation set is seen once and only once
        '''
        batch_index = {}
        batch_idx = 0
        
        for d in self.trial_indicies.keys():

            # Calculate how many batches we need for this day
            num_trials = len(self.trial_indicies[d]['trials'])
            num_batches = (num_trials + self.batch_size - 1) // self.batch_size 
            
            # Create batches for this day
            for i in range(num_batches):
                start_idx = i * self.batch_size
                end_idx = min((i + 1) * self.batch_size, num_trials)
                
                # Get the trial indices for this batch
                batch_trials = self.trial_indicies[d]['trials'][start_idx:end_idx]
                
                # Add to batch_index
                batch_index[batch_idx] = {d : batch_trials}
                batch_idx += 1
        
        return batch_index
        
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