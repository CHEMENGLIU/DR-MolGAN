
# Allow direct execution from any working directory.
from pathlib import Path as _Path
import sys as _sys
_sys.dont_write_bytecode = True
_repository = next(p for p in _Path(__file__).resolve().parents if (p / 'runtime.py').is_file())
_sys.path.insert(0, str(_repository))
from runtime import ROOT as REPO, output_path

#!/usr/bin/env python
from pathlib import Path
import argparse
import json
import os
import random

import numpy as np
import torch
from torch.backends import cudnn

from solver import Solver

def str2bool(value):
    return str(value).lower() in ('true', '1', 'yes', 'y')


def main(config):
    if config.model_save_dir is None:
        config.model_save_dir = (str(REPO/'outputs/gan_training/checkpoints') if config.mode == 'train'
                                 else str(REPO/'pretrained/DR-MolGAN'))
    config.mol_data_dir = str((REPO / config.mol_data_dir).resolve()) if not Path(config.mol_data_dir).is_absolute() else config.mol_data_dir
    config.model_save_dir = str((REPO / config.model_save_dir).resolve()) if not Path(config.model_save_dir).is_absolute() else config.model_save_dir
    task_folder = 'gan_training' if config.mode == 'train' else 'gan'
    config.log_dir = str(output_path(__file__, config.log_dir, default=task_folder+'/logs'))
    config.result_dir = str(output_path(__file__, config.result_dir, default=task_folder))
    if config.mode == 'train':
        config.model_save_dir = str(output_path(__file__, config.model_save_dir))
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


    for path in (config.log_dir, config.model_save_dir, config.result_dir):
        os.makedirs(path, exist_ok=True)
    with open(os.path.join(config.result_dir, 'run_config.json'), 'w', encoding='utf-8') as handle:
        json.dump(vars(config), handle, indent=2, ensure_ascii=False)

    solver = Solver(config)
    if config.mode == 'train':
        solver.train()
    else:
        solver.test()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train or sample MolGAN with property rewards.')
    parser.add_argument('--mode', default='test', choices=['train', 'test'])
    parser.add_argument('--mol_data_dir', default='./data_processing/outputs/amine_data.sparsedataset')
    parser.add_argument('--z_dim', type=int, default=16)
    parser.add_argument('--g_conv_dim', default=[128, 256, 512])
    parser.add_argument('--d_conv_dim', default=[[128, 64], 128, [128, 64]])
    parser.add_argument('--lambda_gp', type=float, default=10.0)
    parser.add_argument('--post_method', default='hard_gumbel',
                        choices=['softmax', 'soft_gumbel', 'hard_gumbel'])
    parser.add_argument('--metric', default='synthetic_accessibility')
    parser.add_argument('--reward_loss_weight', type=float, default=0.2)
    parser.add_argument('--reward_warmup_start', type=int, default=10000,
                        help='Training step before which property guidance has zero weight.')
    parser.add_argument('--reward_warmup_end', type=int, default=20000,
                        help='Training step at which property guidance reaches reward_loss_weight.')
    parser.add_argument('--diversity_loss_weight', type=float, default=0.1,
                        help='Weight of differentiable within-batch node/edge diversity loss.')
    parser.add_argument('--value_loss_weight', type=float, default=1.0)
    parser.add_argument('--connectivity_alpha', type=float, default=2.0)
    parser.add_argument('--duplicate_cache_size', type=int, default=50000,
                        help='Number of recent valid generated SMILES used for duplicate monitoring; 0 disables it.')
    parser.add_argument('--duplicate_penalty_power', type=float, default=0.5,
                        help='Exponent p in the monitoring-only duplicate weight (1 + previous_count)^(-p).')
    parser.add_argument('--duplicate_penalty_start', type=int, default=10000,
                        help='Training step before which monitoring-only duplicate weights are neutral.')
    parser.add_argument('--duplicate_penalty_warmup', type=int, default=10000,
                        help='Steps used to linearly increase duplicate penalty strength to full power.')


    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_iters', type=int, default=50000)
    parser.add_argument('--num_iters_decay', type=int, default=10000)
    parser.add_argument('--g_lr', type=float, default=0.0001)
    parser.add_argument('--d_lr', type=float, default=0.0001)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--n_critic', type=int, default=3)
    parser.add_argument('--beta1', type=float, default=0.5)
    parser.add_argument('--beta2', type=float, default=0.999)
    parser.add_argument('--resume_iters', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--test_iters', type=int, default=30000)
    parser.add_argument('--num_samples', type=int, default=10000)
    parser.add_argument('--generate_batch_size', type=int, default=32)
    parser.add_argument('--target_unique_molecules', type=int, default=5000)
    parser.add_argument('--target_valid_molecules', type=int, default=0)
    parser.add_argument('--max_generated_samples', type=int, default=200000)
    parser.add_argument('--progress_interval', type=int, default=50)

    parser.add_argument('--use_tensorboard', type=str2bool, default=True)
    parser.add_argument('--log_dir', default=None)
    parser.add_argument('--model_save_dir', default=None)
    parser.add_argument('--result_dir', default=None)
    parser.add_argument('--log_step', type=int, default=500)
    parser.add_argument('--model_save_step', type=int, default=5000)
    parser.add_argument('--checkpoint_steps', type=int, nargs='*', default=None)
    parser.add_argument('--lr_update_step', type=int, default=5000)

    config = parser.parse_args()
    print(config)
    main(config)
