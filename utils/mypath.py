
# This code is referenced from 
# https://github.com/facebookresearch/astmt/
# 
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
# 
# License: Attribution-NonCommercial 4.0 International

import os
from socket import getfqdn

PROJECT_ROOT_DIR = os.path.dirname(os.path.abspath(__file__)).split('/')[0]


class MyPath(object):
    """
    User-specific path configuration.
    """
    @staticmethod
    def db_root_dir(database=''):
        db_root = '/path/to/databases/'
        hostname = getfqdn()
        if hostname.startswith('adhara'):
            db_root = '/mnt/raid/ni/kashefy/data/'
        elif hostname.startswith('eltanin'):
            db_root = '/mnt/raid/ni/kashefy/data/'
        elif hostname.startswith('homam'):
            db_root = '/mnt/raid/ni/kashefy/data/'
        elif 'hpc' in hostname:
            db_root = '/beegfs/scratch/kashefy/data/'
        elif hostname.startswith('node'):
            db_root = '/work/kashef/data/'
        elif hostname.startswith('img'):
            db_root = '/mydata/'
        else:
            db_root = '/home/kashefy/data/'

        db_names = {'PASCAL_MT', 'NYUD_MT'}

        if database in db_names:
            return os.path.join(db_root, database)
        
        elif not database:
            return db_root
        
        else:
            raise NotImplementedError

    @staticmethod
    def seism_root():
        seism_root_dir = '/path/to/seism/'
        hostname = getfqdn()
        if hostname.startswith('adhara'):
            seism_root_dir = '/mnt/raid/ni/kashefy/models/mtlpytorch/seism/'
        elif hostname.startswith('eltanin'):
            seism_root_dir = '/mnt/raid/ni/kashefy/models/mtlpytorch/seism/'
        elif hostname.startswith('homam'):
            seism_root_dir = '/mnt/raid/ni/kashefy/models/mtlpytorch/seism/'
        elif 'hpc' in hostname:
            seism_root_dir = '/beegfs/scratch/kashefy/models/mtlpytorch/seism/'
        elif hostname.startswith('node'):
            seism_root_dir = '/work/kashef/models/mtlpytorch/seism/'
        elif hostname.startswith('img'):
            seism_root_dir = '/mysrc/seism/'
        return seism_root_dir
