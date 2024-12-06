
import argparse
import json
import os
from pathlib import Path
import sys
import pandas as pd
import yaml

# from utils.config import create_config

# Parser
parser = argparse.ArgumentParser(description='Save activation files from checkpoint')
parser.add_argument('--config_env',
                    required=True,
                    help='Config file for the environment')
parser.add_argument('--config_exp',
                    required=True,
                    help='Config file for the experiment')
args = parser.parse_args()


def main():
    # Retrieve config file
    # p = create_config(args.config_env, args.config_exp)
    # Amend savedir
    # print('save_dir', p['save_dir'])

    with open(args.config_env, 'r') as h:
        env = yaml.load(h)
        env_root = env['root']

    with open(args.config_exp, 'r') as h:
        cfg = yaml.load(h)
        suffix = cfg['suffix']
        train_db_name = cfg['train_db_name']
        if train_db_name == 'PASCALContext':
            train_db_name_short = 'pascal'
        backbone = cfg['backbone']

    save_dir = os.path.join(env_root, train_db_name_short, backbone, suffix)
    flist_irdm = [str(f) for f in Path(save_dir).glob('**/input_rdm*.npy')]
    print("Found", len(flist_irdm), 'input_rdm files.')

    df = pd.DataFrame({'save_dir': save_dir,
                       'config_exp': args.config_exp,
                       'backbone': backbone,
                       'train_db_name_short': train_db_name_short,
                       'num_irdm': len(flist_irdm),
                       },
                       index=[0])


    sys.exit(0)




if __name__ == "__main__":
    main()
