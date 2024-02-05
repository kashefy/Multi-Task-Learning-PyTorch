#
# Authors: Simon Vandenhende
# Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)

import argparse
import json
import cv2
import os
import sys
import torch

from utils.config import create_config
from utils.common_config import get_transformations, \
    get_val_dataset, get_val_dataloader, \
    get_analysis_dataset, get_analysis_dataloader, \
    get_analysistrial_dataset, \
    get_optimizer, get_model, adjust_learning_rate, \
    get_criterion
from utils.logger import Logger
from train.train_utils import train_vanilla
from evaluation.evaluate_utils import validate_results, save_model_predictions, \
    eval_all_results
from activations.activation_utils import save_model_activations

from termcolor import colored

# Parser
parser = argparse.ArgumentParser(description='Save activation files from checkpoint')
parser.add_argument('--config_env',
                    required=True,
                    help='Config file for the environment')
parser.add_argument('--config_exp',
                    required=True,
                    help='Config file for the experiment')
parser.add_argument('--fpath_module_names',
                    dest='fpath_module_names',
                    required=True,
                    help='File with module names')
parser.add_argument('--subdir_out',
                    dest='subdir_out',
                    required=True,
                    help='Set name of subdirectory')
parser.add_argument('--checkpoint_key',
                    dest='checkpoint_key',
                    default='checkpoint',
                    help='Set key of checkpoint')
parser.add_argument('--do_skip_jaccards',
                    action='store_true',
                    dest='do_skip_jaccards',
                    help='Skip saving jaccard keys')
parser.add_argument('--do_evaluation',
                    action='store_true',
                    dest='do_evaluation',
                    help='Skip evaluation step.')
args = parser.parse_args()


def main():
    # Retrieve config file
    cv2.setNumThreads(0)
    p = create_config(args.config_env, args.config_exp)
    # Amend savedir
    if args.subdir_out is not None:
        p['save_dir'] = os.path.join(p['save_dir'], args.subdir_out)

    with open(args.fpath_module_names, 'r') as f:
        module_names = [mn.rstrip('\n').strip() for mn in f.readlines()]
        module_names = [mn for mn in module_names if len(mn) > 0]
    sys.stdout = Logger(os.path.join(p['output_dir'], 'log_file.txt'))
    print(colored(p, 'red'))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device set to: ', 'cuda' if torch.cuda.is_available() else 'cpu')

    # Get model
    print(colored('Retrieve model', 'blue'))
    model = get_model(p)
    model = torch.nn.DataParallel(model)
    model = model.to(device)

    # Get criterion
    print(colored('Get loss', 'blue'))
    criterion = get_criterion(p)
    criterion.to(device)
    print(criterion)

    # CUDNN
    print(colored('Set CuDNN benchmark', 'blue'))
    torch.backends.cudnn.benchmark = True

    # Optimizer
    print(colored('Retrieve optimizer', 'blue'))
    optimizer = get_optimizer(p, model)
    print(optimizer)

    # Dataset
    print(colored('Retrieve dataset', 'blue'))

    # Transforms 
    _, val_transforms = get_transformations(p)
    # train_dataset = get_train_dataset(p, train_transforms)
    val_dataset = get_val_dataset(p, val_transforms)
    true_val_dataset = get_val_dataset(p, None)  # True validation dataset without reshape
    if 'analysistrial_db_name' in p.keys():
        analysis_dataset = get_analysistrial_dataset(p, val_transforms)  # reuse val_transforms for analysis
    else:
        analysis_dataset = get_analysis_dataset(p, val_transforms)  # reuse val_transforms for analysis
    # train_dataloader = get_train_dataloader(p, train_dataset)
    val_dataloader = get_val_dataloader(p, val_dataset)
    analysis_dataloader = get_analysis_dataloader(p, analysis_dataset)
    # print('Train samples %d - Val samples %d' % (len(train_dataset), len(val_dataset)))
    print('Val samples %d' % len(val_dataset))
    # print('Train transformations:')
    # print(train_transforms)
    print('Val and analysis transformations:')
    print(val_transforms)
    print('Analysis samples %d' % (len(analysis_dataset)))

    # Resume from checkpoint
    print("checkpoint_key", args.checkpoint_key)
    print(colored('Load from checkpoint {}'.format(p[args.checkpoint_key]), 'blue'))
    checkpoint = torch.load(p[args.checkpoint_key], map_location='cpu')
    # print('checkpoint keys', checkpoint.keys())
    # optimizer.load_state_dict(checkpoint['optimizer'])

    model.load_state_dict(checkpoint.get('model', checkpoint))
    best_epoch = checkpoint.get('epoch', -8351)
    print('Checkpoint is from epoch', best_epoch)
    # best_result = checkpoint['best_result']
    # print('best_result:', best_result)

    # Save current module names
    with open(os.path.join(p['output_dir'], 'module_names.txt'), 'w') as fmod:
        for layer, _ in model.named_modules():
            fmod.write(layer + '\n')

    # Perform evaluation
    print('Perform evaluation step?', args.do_evaluation)
    if args.do_evaluation:
        print('Evaluate model from checkpoint')
        save_model_predictions(p, val_dataloader, model)
        curr_result = eval_all_results(p)
        print('curr_result.keys()', curr_result.keys())
        curr_result_subset = {}
        for task_key in curr_result.keys():
            if 'multi' in task_key:
                curr_result_subset[task_key] = {task_key: curr_result[task_key]}
            else:
                curr_result_subset[task_key] = \
                    {k: curr_result[task_key][k] for k in curr_result[task_key].keys() if
                     not (args.do_skip_jaccards and 'jaccard' in k)}

        base_name = p['val_db_name'] + '_' + 'test' + '_check'
        with open(os.path.join(p['save_dir'], base_name + '.json'), 'w') as f:
            json.dump({best_epoch: curr_result_subset}, f)


    print('Save activations from checkpoint')
    save_model_activations(p,
                           analysis_dataloader,
                           model,
                           module_names,
                           best_epoch,
                           do_save_fnames=True)


if __name__ == "__main__":
    main()
