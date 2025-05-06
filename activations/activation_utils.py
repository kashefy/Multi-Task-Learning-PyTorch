#
# Authors: Simon Vandenhende
# Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)

import os
import torch
from utils.utils import get_output, mkdir_if_missing
from activations.activation_saver import ActivationSaver


def save_filenames(fnames, fpath_dst):
    with open(fpath_dst, 'w') as h:
        for el in fnames:
            h.write(el + "\n")


@torch.no_grad()
def save_model_activations(p, dat_loader, model, module_names, epoch, do_save_fnames=True):
    """ Save model predictions for all tasks """

    save_activations_dir = os.path.join(p['save_dir'], 'activations')
    print('Save model activations at epoch {} to {}'.format(epoch, save_activations_dir))
    mkdir_if_missing(save_activations_dir)
    model.eval()

    act_savers_dict = {}
    for mod_name in module_names:
        as_obj = ActivationSaver({'layer_name': mod_name,
                                  'save_subdir': os.path.join(save_activations_dir, mod_name),
                                  'epoch': epoch,
                                  'flatten': p.get('analysis_flatten', False)})
        act_savers_dict[mod_name] = as_obj

    print('Save model description to {}'.format(epoch, save_activations_dir))
    fp_print_model = os.path.join(p['save_dir'], 'print_model.txt')
    with open(fp_print_model, 'w') as f:
        f.write(str(model))

    count_hooks = 0
    for layer_name, m in model.named_modules():
        layer_name = layer_name.lstrip('module.')
        # print(layer_name, m)
        if layer_name in act_savers_dict:
            print('Getting activations for layer: %s' % layer_name)
            as_obj = act_savers_dict[layer_name]
            mkdir_if_missing(as_obj.save_subdir)
            # arguments:
            # model, input, output.
            # every time that an output is computed, this hook is called and the lambda is executed
            # as_obj.set_hook(m.register_forward_hook(as_obj.get_lambda_to_file(m)))
            # as_obj.set_hook(m.register_forward_hook(as_obj.get_lambda_append(m)))
            as_obj.set_hook(m.register_forward_hook(as_obj.get_lambda_to_h5(m)))
            count_hooks += 1

    print("No. of activation savers:", len(act_savers_dict))
    print("No. of forward hooks:", count_hooks)

    num_batches = 0
    fn_samples = []

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for ii, sample in enumerate(dat_loader):
        # if ii > 3:
        #     break
        inputs, meta = sample['image'].to(device, non_blocking=True), sample['meta']
        img_size = (inputs.size(2), inputs.size(3))
        output = model(inputs)
        # print("Done saving activations for epoch=%d, batch=%d" % (epoch, ii))

        if epoch < 1 or do_save_fnames:
            # fn_batch = []
            # for jj in range(int(inputs.size()[0])):
            # fn_batch.append(meta['image'][jj])
            # fpath_fn_batch = os.path.join(save_activations_dir, 'fnames_epoch-%06d_batch-%04d.txt' % (epoch, ii))
            # save_filenames(fn_batch, fpath_fn_batch)
            fn_samples.extend([meta['image'][jj] for jj in range(int(inputs.size()[0]))])
        num_batches += 1

    if epoch < 1 or do_save_fnames:
        fpath_fn_samples = os.path.join(save_activations_dir, 'fnames_epoch-%06d.txt' % epoch)
        save_filenames(fn_samples, fpath_fn_samples)
    # print('num_batches', num_batches)

    for key, value in act_savers_dict.items():
        # value.dump_to_file()
        # print("Cleaning up for %s at epoch=%d" % (key, value.epoch))
        value.cleanup()

    print("Done saving activations at epoch=%d" % (epoch,), 'to', save_activations_dir)
