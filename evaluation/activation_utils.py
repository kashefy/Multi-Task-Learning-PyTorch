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
        self.handle = None
        self.activations = []

    def append(self, acts):
        self.activations.append(acts)

    def dump_batch_to_file(self, batch_itr):
        fpath_act = os.path.join(self.save_subdir, 'activations_epoch-%06d_batch-%03d.npz' % (self.epoch, batch_itr))
        print("Saving %d activations to %s." % (len(self.activations), fpath_act))
        np.save(fpath_act, self.activations)

    def dump_to_file(self):
        fpath_act = os.path.join(self.save_subdir, 'activations_epoch-%06d.npz' % (self.epoch,))
        print("Saving %d activations to %s." % (len(self.activations), fpath_act))
        np.save(fpath_act, self.activations)
        
    def to_file(self, acts):
        batch_itr = 0
        fname_tmpl = 'activations_epoch-%06d_batch-%03d.npz'
        fpath_act = os.path.join(self.save_subdir, fname_tmpl % (self.epoch, batch_itr))
        print(batch_itr)
        while os.path.isfile(fpath_act):
            batch_itr += 1
            fpath_act = os.path.join(self.save_subdir, fname_tmpl % (self.epoch, batch_itr))
        # print(batch_itr)
        # print("Saving to .", acts.shape, fpath_act)
        print("Saving to .", fpath_act)
        np.save(fpath_act, acts)

    def set_handle_to_file(self, m):
        self.lamb = lambda m, in_, out_: self.to_file(out_.cpu().data.numpy().squeeze())
        return self.lamb

    def set_handle_append(self, m):
        self.lamb = lambda m, in_, out_: self.append(out_.cpu().data.numpy().squeeze())
        return self.lamb

    def set_hook(self, hook):
        self.hook = hook

    def cleanup(self):
        del self.hook
        del self.activations
        self.activations = []

    def __del__(self):
        self.cleanup()
                
@torch.no_grad()
def save_model_activations(p, dat_loader, model, module_names, epoch):
    """ Save model predictions for all tasks """

    save_activations_dir = os.path.join(p['save_dir'], 'activations')
    print('Save model activations at epoch {} to {}'.format(epoch, save_activations_dir))
    mkdir_if_missing(save_activations_dir)
    model.eval()

    act_savers_dict = {}
    for mod_name in module_names:
        as_obj = ActivationSaver({'layer_name': mod_name,
                                  'save_subdir': os.path.join(save_activations_dir, mod_name),
                                  'epoch': epoch})
        mkdir_if_missing(as_obj.save_subdir)
        act_savers_dict[mod_name] = as_obj
    
    # for layer_name, m in model.named_modules():
    #     layer_name = layer_name.lstrip('module.')
    #     if layer_name in act_savers_dict:
    #         print('Getting activations for layer: %s' % layer_name)
    #         as_obj = act_savers_dict[layer_name]
    #         # arguments:
    #         # model, input, output.
    #         # every time that an output is computed, this hook is called and the lambda is executed
    #         # as_obj.set_hook(m.register_forward_hook(as_obj.set_handle_to_file(m)))
    #         as_obj.set_hook(m.register_forward_hook(as_obj.set_handle_append(m)))
            
    num_imgs = 0
    fn_all_batches = []
    for ii, sample in enumerate(dat_loader):
        print('batch', ii)
        if ii > 3:
            break
        for layer_name, m in model.named_modules():
            layer_name = layer_name.lstrip('module.')
            if layer_name in act_savers_dict:
                print('Getting activations for layer: %s' % layer_name)
                as_obj = act_savers_dict[layer_name]
                # arguments: model, input, output.
                # every time that an output is computed, this hook is called and the lambda is executed
                # as_obj.set_hook(m.register_forward_hook(as_obj.set_handle_to_file(m)))
                as_obj.set_hook(m.register_forward_hook(as_obj.set_handle_append(m)))

        inputs, meta = sample['image'].cuda(non_blocking=True), sample['meta']
        img_size = (inputs.size(2), inputs.size(3))
        output = model(inputs)

        for key, value in act_savers_dict.items():
            value.dump_batch_to_file(ii)
            print("Cleaning up for %s at epoch=%d, batch=%d" % (key, value.epoch, ii))
            value.cleanup()

        print("Done saving activations for epoch=%d" % epoch)

        num_imgs += 1

        if epoch < 1:
            fn_batch = []
            for jj in range(int(inputs.size()[0])):
                fname = meta['image'][jj]
                fn_batch.append(fname)
                fpath_fn_batch = os.path.join(save_activations_dir, 'fnames_epoch-%06d_batch-%04d.txt' % (epoch, ii))
            with open(fpath_fn_batch, 'w') as h_fn_batch:
                for fn_el in fn_batch:
                    h_fn_batch.write(fn_el + "\n")
            fn_all_batches.append(fn_batch)
    print('num_imgs', num_imgs)

    # for key, value in act_savers_dict.items():
    #     value.dump_to_file()
    #     print("Cleaning up for %s at epoch=%d" % (key, value.epoch))
    #     del value

    print("Done saving activations for epoch=%d" % epoch)
