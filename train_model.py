from omegaconf import OmegaConf
# from rnn_trainer import BrainToTextDecoder_Trainer
# from lqssm_trainer import BrainToTextSSMDecoder_Trainer
# from denssm_trainer import BrainToTextDenDecoder_Trainer
# from rnn_trainer_reverse import BrainToTextDecoder_reverse_Trainer
from rnn_trainer_contrastive import BrainToTextDecoder_contrastive_Trainer
# from lqWOS_trainer import BrainToTextWOSDecoder_Trainer

args = OmegaConf.load('rnn_args.yaml')
trainer = BrainToTextDecoder_contrastive_Trainer(args)
# trainer = BrainToTextDecoder_reverse_Trainer(args)
# trainer = BrainToTextDecoder_Trainer(args)

# args = OmegaConf.load('lqWOS_args.yaml')
# trainer = BrainToTextWOSDecoder_Trainer(args)

# args = OmegaConf.load('lqssm_args.yaml')
# trainer = BrainToTextSSMDecoder_Trainer(args)

# args = OmegaConf.load('denssm_args.yaml')
# trainer = BrainToTextDenDecoder_Trainer(args)

metrics = trainer.train()