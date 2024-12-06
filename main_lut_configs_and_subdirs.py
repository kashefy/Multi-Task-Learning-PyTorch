
import argparse
import json
import os
from pathlib import Path
import sys
import pandas as pd
import yaml

# from utils.config import create_config

def get_config_map(fp_cfg, dir_work):
    with open(fp_cfg, 'r') as h:
        cfg = yaml.safe_load(h)
        cfg_setup = cfg['setup']
        if 'multi' in cfg_setup:
            model_name = '_'.join([cfg_setup, cfg['model'], cfg['suffix']])
        else:
            model_name = '_'.join([cfg_setup, cfg['suffix']])
        train_db_name = cfg['train_db_name']
        backbone = cfg['backbone']

    # save_dir = os.path.join(env_root_dir, train_db_name, backbone, model_name)
    # print('save_dir', save_dir)
    # flist_irdm = [str(f) for f in Path(save_dir).glob('**/input_rdm*.npy')]
    # print("Found", len(flist_irdm), 'input_rdm files.')
    save_dir_sub = os.path.join(train_db_name, backbone, model_name)
    print('save_dir_sub', save_dir_sub)
    flist_irdm = [str(f) for f in Path(dir_work).glob('**/*%s*/**/input_rdm*.npy' % save_dir_sub)]
    print("Found", len(flist_irdm), 'input_rdm files.')
    flist_best_checkpoint = [str(f) for f in Path(dir_work).glob('**/*%s*/best_model.pth.tar' % save_dir_sub)]
    if len(flist_best_checkpoint) > 1:
        print('Found', len(flist_best_checkpoint), 'under', save_dir_sub)
    has_best_model_checkpoint = len(flist_best_checkpoint) == 1

    return {'save_dir_sub': save_dir_sub,
           'config_exp': fp_cfg,
           'backbone': backbone,
           'train_db_name': train_db_name,
           'num_irdm': len(flist_irdm),
           'has_best_model_checkpoint': has_best_model_checkpoint,
            }

# Parser
parser = argparse.ArgumentParser(description='Save activation files from checkpoint')
parser.add_argument('--dir_work',
                    required=True,
                    help='Working directory for searches')
# parser.add_argument('--config_env',
#                     required=True,
#                     help='Config file for the environment')
parser.add_argument('--config_exp',
                    required=True,
                    help='Config file for the experiment')
parser.add_argument('--dir_out',
                    required=True,
                    help='Config file for the experiment')
args = parser.parse_args()


def main():
    # Retrieve config file
    # p = create_config(args.config_env, args.config_exp)
    # Amend savedir
    # print('save_dir', p['save_dir'])
    if not os.path.isdir(args.dir_out):
        os.mkdir(args.dir_out)
    #
    # with open(args.config_env, 'r') as h:
    #     env = yaml.safe_load(h)
    #     env_root_dir = env['root_dir']


    dinfo = get_config_map(args.config_exp, args.dir_work)
    df = pd.DataFrame(dinfo, index=[0])
    fp_out = os.path.join(args.dir_out, 'cfg_savedir_map.csv')
    df.to_csv(fp_out, index=False, header=True)

    sys.exit(0)




if __name__ == "__main__":
    main()
