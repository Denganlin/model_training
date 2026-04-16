#!/bin/bash

python evaluate_model.py --eval_type=val --model_path=./trained_models/baseline_rnn_test_fixh0 --gpu_number=1 >./eval_OPT_base_rnn_fixh0_val.log 2>&1

python evaluate_liq_ssm_model.py --model_path=./trained_models/liq_ssm1204_256_noclip --gpu_number=1 --eval_type=val >./eval_OPT_liq_ssm_noclip_val.log 2>&1

# python evaluate_denssm_model.py --eval_type=val >./eval_SB_dendssm_val.log 2>&1