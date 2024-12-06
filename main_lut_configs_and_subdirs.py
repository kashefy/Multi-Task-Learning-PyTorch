
import argparse
import json
import os
from pathlib import Path
import sys
import pandas as pd

from utils.config import create_config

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
    p = create_config(args.config_env, args.config_exp)
    # Amend savedir
    print('save_dir', p['save_dir'])

    flist_irdm = [str(f) for f in Path(p['save_dir']).glob('**/input_rdm*.npy')]
    print("Found", len(flist_irdm), 'input_rdm files.')

    df = pd.DataFrame({'save_dir': p['save_dir'],
                       'config_exp': args.config_exp,
                       'num_irdm': len(flist_irdm),
                       },
                       index=[0])


    sys.exit(0)




if __name__ == "__main__":
    main()
