#
# Authors: Simon Vandenhende
# Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)

import os
import cv2
import imageio
import numpy as np
import json
import torch
import scipy.io as sio
from utils.utils import get_output, mkdir_if_missing

class ActivationSaver:
    def __init__(self, params):
        self.layer_name = params['layer_name']
        self.save_subdir = params['save_subdir']
        self.epoch = params['epoch']
        
    def to_file(self, acts):
        batch_itr = 0
        fpath_act = os.path.join(self.save_subdir, 'activations_epoch-%06d_batch-%03d.npz' % (self.epoch, batch_itr))
        while os.path.isfile(fpath_act):
            batch_itr += 1
        print("Saving to ", fpath_act)
        np.save(act)
                
@torch.no_grad()
def save_model_activations(p, val_loader, model, module_names, epoch):
    """ Save model predictions for all tasks """

    save_activations_dir = os.path.join(p['save_dir'], 'activations')
    print('Save model activations to {}'.format(save_activations_dir))
    mkdir_if_missing(save_activations_dir)
    model.eval()
    
    ### TODO
    
    dict_mods = {mod_name: {'save_subdir': os.path.join(save_activations_dir, mod_name)} for mod_name in module_names}
    for mod in dict_mods.values():
        mkdir_if_missing(mod['save_subdir'])
    print(dict_mods)
    for layer_name, mod in model.named_modules():
        if layer_name in dict_mods:
            print(dict_mods[layer_name])
    
    for layer_name, m in model.named_modules():
        layer_name = layer_name.lstrip('module.')
        if layer_name in dict_mods:
            print('Getting activations for layer->', layer_name)       
            
            activations = list()
            dict_mods[layer_name]['activations'] = activations
            
            
            
            #arguments: model, input, output. every time that an output is computed, this hook is called and the lambda is executed
            handle = m.register_forward_hook(lambda m, in_, out_: save_layer_activations(out_.cpu().data.numpy().squeeze())) 
            
            dict_mods[layer_name]['handle'] = handle
            
    num_imgs = 0
    fnames = []
    for ii, sample in enumerate(val_loader):      
        inputs, meta = sample['image'].cuda(non_blocking=True), sample['meta']
        img_size = (inputs.size(2), inputs.size(3))
        # print(ii, img_size)
        output = model(inputs)
        num_imgs += 1
        fnames_batch = []
        for jj in range(int(inputs.size()[0])):
            fname = meta['image'][jj]
            fnames_batch.append(fname)
        fnames.append(fnames_batch)
    print('num_imgs', num_imgs)
        
    for layer_name in dict_mods.keys():
        activations = dict_mods[layer_name]['activations']
        save_subdir = dict_mods[layer_name]['save_subdir']
        
        fpath_acts = os.path.join(save_subdir, 'activations_epoch-%06d.npz' % epoch)
        print("Save Activation -> {}".format(fpath_acts))
        np.savez(fpath_acts,
             activations=activations,
             fnames=fnames,
             )
             
        # cleanup
        handle = dict_mods[layer_name]['handle']
        
        del(activations)
        handle.remove() #remove hook   
