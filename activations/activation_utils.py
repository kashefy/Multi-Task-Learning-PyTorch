#
# Authors: Simon Vandenhende
# Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)

import os
import torch
from utils.utils import get_output, mkdir_if_missing
from activations.activation_saver import ActivationSaver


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
    
    for layer_name, m in model.named_modules():
        layer_name = layer_name.lstrip('module.')
        if layer_name in act_savers_dict:
            # print('Getting activations for layer: %s' % layer_name)
            as_obj = act_savers_dict[layer_name]
            # arguments:
            # model, input, output.
            # every time that an output is computed, this hook is called and the lambda is executed
            as_obj.set_hook(m.register_forward_hook(as_obj.set_handle_to_file(m)))
            # as_obj.set_hook(m.register_forward_hook(as_obj.set_handle_append(m)))

    num_batches = 0
    for ii, sample in enumerate(dat_loader):
        num_batches +=1
    print('num_batches', num_batches)
    num_batches = 0
    fn_all_batches = []
    for ii, sample in enumerate(dat_loader):
        # if ii > 3:
        #     break

        # for layer_name, m in model.named_modules():
        #     layer_name = layer_name.lstrip('module.')
        #     if layer_name in act_savers_dict:
        #         print('Getting activations for layer: %s' % layer_name)
        #         as_obj = act_savers_dict[layer_name]
                # arguments: model, input, output.
                # every time that an output is computed, this hook is called and the lambda is executed
                # as_obj.set_hook(m.register_forward_hook(as_obj.set_handle_to_file(m)))
                # as_obj.set_hook(m.register_forward_hook(as_obj.set_handle_append(m)))

        inputs, meta = sample['image'].cuda(non_blocking=True), sample['meta']
        img_size = (inputs.size(2), inputs.size(3))
        output = model(inputs)

        # for key, value in act_savers_dict.items():
            # value.dump_batch_to_file(ii)
            # print("Cleaning up for %s at epoch=%d, batch=%d" % (key, value.epoch, ii))
            # value.cleanup()
            # value.itr += 1

        # print("Done saving activations for epoch=%d, batch=%d" % (epoch, ii))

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
        num_batches += 1

    for key, value in act_savers_dict.items():
        # value.dump_to_file()
        # print("Cleaning up for %s at epoch=%d" % (key, value.epoch))
        del value

    print("Done saving activations at epoch=%d" % (epoch,))
