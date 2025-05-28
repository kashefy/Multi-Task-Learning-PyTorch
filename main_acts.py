#
# Authors: Simon Vandenhende
# Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)

import argparse
import json
import cv2
import os
import sys
from datetime import datetime
import torch
print("torch hub:", torch.hub.get_dir(), '.')
from utils.config import create_config
from utils.common_config import get_train_dataset, get_transformations, \
    get_val_dataset, get_train_dataloader, get_val_dataloader, \
    get_analysis_dataset, get_analysis_dataloader, \
    get_optimizer, get_model, adjust_learning_rate, \
    get_criterion
from utils.logger import Logger
from train.train_utils import train_vanilla
from evaluation.evaluate_utils import validate_results, save_model_predictions, \
    eval_all_results
from activations.activation_utils import save_model_activations

from termcolor import colored

# Parser
parser = argparse.ArgumentParser(description='Vanilla Training')
parser.add_argument('--config_env',
                    help='Config file for the environment')
parser.add_argument('--config_exp',
                    help='Config file for the experiment')
parser.add_argument('--fpath_module_names',
                    dest='fpath_module_names',
                    default=None,
                    help='File with module names')
parser.add_argument('--num_epochs',
                    dest='num_epochs',
                    type=int,
                    default=0,
                    help='Set number of epochs.')
parser.add_argument('--save_activations_freq',
                    dest='save_activations_freq',
                    type=int,
                    default=10,
                    help='Freuency of saving analysis activations')
parser.add_argument('--use_checkpoint_init',
                    action='store_true',
                    dest='use_checkpoint_init',
                    help='Load from initial checkpoint')
parser.add_argument('--do_skip_jaccards',
                    action='store_true',
                    dest='do_skip_jaccards',
                    help='Skip saving jaccard keys')
parser.add_argument('--source_weights',
                    default=None,
                    dest='source_weights',
                    help='Path to weights')
parser.add_argument('--do_eval_every_10_epochs',
                    action='store_true',
                    dest='eval_every_10_epochs',
                    help='Run evaluation every 10 epochs.')
args = parser.parse_args()


def main():
    # Retrieve config file
    cv2.setNumThreads(0)
    p = create_config(args.config_env, args.config_exp)
    # Override num epochs with arg
    print("p['epochs']=", p['epochs'], 'args.num_epochs=', args.num_epochs)
    p['epochs'] = max(p['epochs'], args.num_epochs)
    print("Training set to", p['epochs'])
    p['eval_every_10_epochs'] = args.eval_every_10_epochs

    if args.fpath_module_names is None:
        print('No module names provided. No saving of activations.')
        module_names = []
    else:
        with open(args.fpath_module_names, 'r') as f:
            module_names = [mn.rstrip('\n') for mn in f.readlines()]

    sys.stdout = Logger(os.path.join(p['output_dir'], 'log_file.txt'))
    print(colored(p, 'red'))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device set to: ', 'cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        [print(torch.cuda.get_device_properties(i).name) for i in range(torch.cuda.device_count())]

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
    train_transforms, val_transforms = get_transformations(p)
    train_dataset = get_train_dataset(p, train_transforms)
    val_dataset = get_val_dataset(p, val_transforms)
    true_val_dataset = get_val_dataset(p, None)  # True validation dataset without reshape
    train_dataloader = get_train_dataloader(p, train_dataset)
    val_dataloader = get_val_dataloader(p, val_dataset)
    print('Train samples %d - Val samples %d' % (len(train_dataset), len(val_dataset)))
    print('Train transformations:')
    print(train_transforms)
    print('Val transformations:')
    print(val_transforms)
    if len(module_names) > 0:
        analysis_dataset = get_analysis_dataset(p, val_transforms)  # reuse val_transforms for analysis
        analysis_dataloader = get_analysis_dataloader(p, analysis_dataset)
        print('Analysis samples %d' % (len(analysis_dataset)))
    else:
        print('Analysis disabled.')

    if args.source_weights:
        print(colored('Initializing weights using {}'.format(args.source_weights), 'blue'))
        checkpoint = torch.load(args.source_weights, map_location='cpu')
        weights_dict = checkpoint.get('model', checkpoint)
        # filter unnecessary keys
        model_dict = model.state_dict()
        weights_dict = {k: v for k, v in weights_dict.items() if
                        (k in model_dict) and (model_dict[k].shape == weights_dict[k].shape)}

        model_keys = set(model_dict.keys())
        checkpoint_keys = set(checkpoint["state_dict"].keys())

        print("Missing layers (Not in checkpoint):", model_keys - checkpoint_keys)
        print("Unexpected layers (In checkpoint but not in model):", checkpoint_keys - model_keys)

        model.load_state_dict(weights_dict, strict=False)

    # Resume from checkpoint
    if args.use_checkpoint_init:
        print(colored('Start from initial checkpoint {}'.format(p['checkpoint_init']), 'blue'))
        checkpoint = torch.load(p['checkpoint_init'], map_location='cpu')
        optimizer.load_state_dict(checkpoint['optimizer'])
        model.load_state_dict(checkpoint['model'])
        start_epoch = checkpoint['epoch']
        best_result = checkpoint['best_result']
    elif os.path.exists(p['checkpoint']):
        print(colored('Restart from checkpoint {}'.format(p['checkpoint']), 'blue'))
        checkpoint = torch.load(p['checkpoint'], map_location='cpu')
        optimizer.load_state_dict(checkpoint['optimizer'])
        model.load_state_dict(checkpoint['model'])
        start_epoch = checkpoint['epoch']
        print("checkpoint is from epoch=", start_epoch)
        best_result = checkpoint['best_result']

    else:
        print(colored('No checkpoint file at {}'.format(p['checkpoint']), 'blue'))
        start_epoch = 0
        if len(module_names) > 0:
            save_model_activations(p, analysis_dataloader, model, module_names, -1)
        save_model_predictions(p, val_dataloader, model)
        best_result = eval_all_results(p)

    # Checkpoint
    print('Initial Checkpoint ...')
    if start_epoch == 0:
        torch.save({'optimizer': optimizer.state_dict(), 'model': model.state_dict(),
                    'epoch': start_epoch, 'best_result': best_result}, p['checkpoint_init'])

    # Save current module names
    with open(os.path.join(p['output_dir'], 'module_names.txt'), 'w') as fmod:
        for layer, _ in model.named_modules():
            fmod.write(layer + '\n')

    if p.get('do_freeze_backbone', False):
        print('Freeze backbone...')
        for name, param in model.layer_name.parameters():  # Replace 'layer_name' with actual layer
            if 'backbone' in name:
                param.requires_grad = False
            print(name, param.requires_grad)
    else:
        print('Further optimize backbone')

    # Main loop
    print(colored('Starting main loop', 'blue'))

    dt_start = datetime.now()

    for epoch in range(start_epoch, p['epochs']):
        print(colored('Epoch %d/%d' % (epoch + 1, p['epochs']), 'yellow'))
        print(colored('-' * 10, 'yellow'))

        # Adjust lr
        lr = adjust_learning_rate(p, optimizer, epoch)
        print('Adjusted learning rate to {:.5f}'.format(lr))

        # Train 
        print('Train ...')
        eval_train = train_vanilla(p, train_dataloader, model, criterion, optimizer, epoch)

        # Evaluate
        # Check if we need to perform eval first
        if p.get('eval_final_10_epochs_only',
                 True):  # To speed up -> Avoid eval every epoch, and only test during final 10 epochs.
            if epoch + 1 > p['epochs'] - 10:
                eval_bool = True
            else:
                eval_bool = False
        elif p.get('eval_every_10_epochs',
                   False):
            if epoch % 10 == 0:
                eval_bool = True
            else:
                eval_bool = False
        else:
            eval_bool = True

        # Perform evaluation
        if eval_bool:
            print('Evaluate ...')
            save_model_predictions(p, val_dataloader, model)
            curr_result = eval_all_results(p)
            print('curr_result.keys()', curr_result.keys())

            curr_result_subset = {}
            for task_key in curr_result.keys():
                if 'multi' in task_key:
                    curr_result_subset[task_key] = {task_key: curr_result[task_key]}
                else:
                    print('curr_result[', task_key, '].keys():', curr_result[task_key].keys())
                    curr_result_subset[task_key] = \
                        {k: curr_result[task_key][k] for k in curr_result[task_key].keys() if
                         not (args.do_skip_jaccards and 'jaccard' in k) and 'rec' not in k}

            print('args.do_skip_jaccards', args.do_skip_jaccards)
            print('curr_result_subset:')
            print(curr_result_subset.keys())
            print(curr_result_subset)

            base_name = p['val_db_name'] + '_' + 'val' + '_per-epoch'
            # base_name = p['val_db_name'] + '_' + 'test' + '_epoch-%06d' % epoch
            if os.path.isfile(os.path.join(p['save_dir'], base_name + '.json')):
                with open(os.path.join(p['save_dir'], base_name + '.json'), 'r') as f:
                    curr_result_subset_hist = json.load(f)
            else:
                curr_result_subset_hist = {}
            curr_result_subset_hist[epoch] = curr_result_subset
            with open(os.path.join(p['save_dir'], base_name + '.json'), 'w') as f:
                json.dump(curr_result_subset_hist, f)

            improves, best_result = validate_results(p, curr_result, best_result)
            if improves:
                print('Save new best model at epoch', epoch)
                torch.save(model.state_dict(), p['best_model'])

        if epoch % args.save_activations_freq == 0 and len(module_names) > 0:
            save_model_activations(p, analysis_dataloader, model, module_names, epoch)

        # Checkpoint
        print('Checkpoint at epoch', epoch, '...')
        torch.save({'optimizer': optimizer.state_dict(), 'model': model.state_dict(),
                    'epoch': epoch + 1, 'best_result': best_result}, p['checkpoint'])

    dt_end = datetime.now()
    dt_delta = dt_end - dt_start

    # Evaluate best model at the end
    print(colored('Evaluating best model at the end', 'blue'))
    model.load_state_dict(torch.load(p['checkpoint'])['model'])
    save_model_predictions(p, val_dataloader, model)
    eval_stats = eval_all_results(p)
    print(p['epochs']-start_epoch, 'epochs in', dt_delta, '=', dt_delta.total_seconds(), 'seconds. Throughput:', float(p['epochs']-start_epoch)/dt_delta.total_seconds()*3600, 'epoch/hr')

if __name__ == "__main__":
    main()
