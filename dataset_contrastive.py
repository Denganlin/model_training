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
            feature_subset = None,
            contrastive_pair_ratio=0.5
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
        self.contrastive_pair_ratio = float(contrastive_pair_ratio)

        # Calculate total number of trials in the dataset
        for d in trial_indicies:
            self.n_trials += len(trial_indicies[d]['trials'])

        self.all_trials = []
        for day, info in trial_indicies.items():
            for trial_idx in info["trials"]:
                self.all_trials.append((int(day), int(trial_idx)))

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
            self.sentence_to_id = {
                sentence: idx for idx, sentence in enumerate(self.sentence_to_trials.keys())
            }
            self.cross_day_sentences = [
                sentence
                for sentence, occurrences in self.sentence_to_trials.items()
                if len({day for day, _ in occurrences}) >= 2
            ]
            if len(self.cross_day_sentences) == 0:
                raise ValueError("No sentences have occurrences on at least two distinct days.")
            self.batch_index = self.create_batch_index_train()
        else: 
            self.sentence_to_trials = {}
            self.sentence_to_id = {}
            self.cross_day_sentences = []
            self.batch_index = self.create_batch_index_test()
            self.n_batches = len(self.batch_index) # The validation data has a fixed amount of data 
    
    def _build_sentence_map(self):
        """建立 句子内容 -> [(day, trial_idx), ...] 的映射"""
        sentence_map = {}
        for day, info in self.trial_indicies.items():
            session_path = info['session_path']
            with h5py.File(session_path, 'r') as h5:
                for idx in info['trials']:
                    # 读取 transcription 并转为 tuple (可哈希) 作为 key
                    text = tuple(h5[f'trial_{idx:04d}']['transcription'][:].tolist())
                    if text not in sentence_map:
                        sentence_map[text] = []
                    sentence_map[text].append((day, idx))
        return sentence_map

    def _sample_cross_day_pair(self, sentence):
        day_to_trials = {}
        for day, trial_idx in self.sentence_to_trials[sentence]:
            day_to_trials.setdefault(day, []).append(trial_idx)

        available_days = list(day_to_trials.keys())
        if len(available_days) < 2:
            raise ValueError(f"Sentence {sentence} does not have two distinct days.")

        sampled_days = np.random.choice(available_days, size=2, replace=False)
        pair = []
        for day in sampled_days:
            trial_idx = int(np.random.choice(day_to_trials[day]))
            pair.append((int(day), trial_idx))
        return pair
    
    def __len__(self):
        ''' 
        How many batches are in this dataset. 
        Because training data is sampled randomly, there is no fixed dataset length, 
        however this method is required for DataLoader to work 
        '''
        # return self.n_batches
        return len(self.batch_index)

    def __getitem__(self, idx):
        actual_indices = self.batch_index[idx]

        batch = {
            "input_features": [],
            "seq_class_ids": [],
            "n_time_steps": [],
            "phone_seq_lens": [],
            "day_indicies": [],
            "transcriptions": [],
            "sentence_ids": [],
            "block_nums": [],
            "trial_nums": [],
        }

        for day, trial_idx in actual_indices:
            session_path = self.trial_indicies[day]["session_path"]
            with h5py.File(session_path, "r") as h5_file:
                trial = h5_file[f"trial_{trial_idx:04d}"]

                input_features = torch.from_numpy(trial["input_features"][:])
                if self.feature_subset:
                    input_features = input_features[:, self.feature_subset]

                seq_class_ids = torch.from_numpy(trial["seq_class_ids"][:])
                transcription = torch.from_numpy(trial["transcription"][:])
                sentence_key = tuple(transcription.tolist())

                batch["input_features"].append(input_features)
                batch["seq_class_ids"].append(seq_class_ids)
                batch["n_time_steps"].append(int(trial.attrs.get("n_time_steps", input_features.shape[0])))
                batch["phone_seq_lens"].append(int(trial.attrs.get("seq_len", seq_class_ids.shape[0])))
                batch["day_indicies"].append(int(day))
                batch["transcriptions"].append(transcription)
                batch["sentence_ids"].append(int(self.sentence_to_id.get(sentence_key, -1)))
                batch["block_nums"].append(int(trial.attrs.get("block_num", -1)))
                batch["trial_nums"].append(int(trial.attrs.get("trial_num", trial_idx)))

        batch["input_features"] = pad_sequence(
            batch["input_features"], batch_first=True, padding_value=0
        )
        batch["seq_class_ids"] = pad_sequence(
            batch["seq_class_ids"], batch_first=True, padding_value=0
        )
        batch["n_time_steps"] = torch.tensor(batch["n_time_steps"], dtype=torch.int32)
        batch["phone_seq_lens"] = torch.tensor(batch["phone_seq_lens"], dtype=torch.int32)
        batch["day_indicies"] = torch.tensor(batch["day_indicies"], dtype=torch.int64)
        batch["transcriptions"] = pad_sequence(
            batch["transcriptions"], batch_first=True, padding_value=0
        )
        batch["sentence_ids"] = torch.tensor(batch["sentence_ids"], dtype=torch.int64)
        batch["block_nums"] = torch.tensor(batch["block_nums"], dtype=torch.int64)
        batch["trial_nums"] = torch.tensor(batch["trial_nums"], dtype=torch.int64)

        return batch
    

    def create_batch_index_train(self):
        batch_indices = []
        pair_examples = int(round(self.batch_size * self.contrastive_pair_ratio))
        pair_examples = min(self.batch_size, max(0, pair_examples))
        pair_examples -= pair_examples % 2
        n_pairs = pair_examples // 2

        for _ in range(self.n_batches):
            current_batch = []
            if n_pairs > 0:
                sampled_sentence_indices = np.random.choice(
                    len(self.cross_day_sentences), size=n_pairs, replace=True
                )

                for sentence_idx in sampled_sentence_indices:
                        sentence = self.cross_day_sentences[sentence_idx]
                        current_batch.extend(self._sample_cross_day_pair(sentence))

            remaining = self.batch_size - len(current_batch)
            if remaining > 0:
                sampled_trial_indices = np.random.choice(len(self.all_trials), size=remaining, replace=True)
                for trial_list_idx in sampled_trial_indices:
                    current_batch.append(self.all_trials[int(trial_list_idx)])

            np.random.shuffle(current_batch)
            batch_indices.append(current_batch[: self.batch_size])

        return batch_indices
    
    def create_batch_index_test(self):
        batch_indices = []
        for d in sorted(self.trial_indicies.keys()):
            trials = self.trial_indicies[d]['trials']
            for i in range(0, len(trials), self.batch_size):
                batch_segment = trials[i : i + self.batch_size]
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