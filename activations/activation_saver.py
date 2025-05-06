import os
import numpy as np
import tables as tb
# import h5py


class ActivationSaver:

    def __init__(self, params):
        self.layer_name = params['layer_name']
        self.save_subdir = params['save_subdir']
        self.epoch = params['epoch']
        self.handle = None
        self.activations = []
        self.batch_count = 0
        self.flatten = params.get('flatten', False)

    def append(self, acts):
        self.activations.append(acts)

    def dump_batch_to_file(self, batch_itr):
        fpath_act = os.path.join(self.save_subdir, 'activations_epoch-%06d_batch-%03d.npy' % (self.epoch, batch_itr))
        # print("Saving %d activations to %s." % (len(self.activations), fpath_act))
        np.save(fpath_act, self.activations)

    def dump_to_file(self):
        fpath_act = os.path.join(self.save_subdir, 'activations_epoch-%06d.npy' % (self.epoch,))
        # print("Saving %d activations to %s." % (len(self.activations), fpath_act))
        np.save(fpath_act, self.activations)

    def to_file(self, acts):
        # print(self.layer_name, 'batch_count', self.batch_count)
        fname_tmpl = 'activations_epoch-%06d_batch-%03d.npy'
        fpath_act = os.path.join(self.save_subdir, fname_tmpl % (self.epoch, self.batch_count))
        # print("Saving %s to %s." % (acts.shape, fpath_act))
        np.save(fpath_act, acts)
        self.batch_count += 1

    def to_h5(self, values):
        if isinstance(values, list):
            flat = None
            for el in values:
                el = el.cpu().data.numpy()
                print('el.shape', el.shape)
                if self.flatten:
                    el = el.reshape(el.shape[0], -1)
                if flat is None:
                    flat = el
                else:
                    flat = np.concatenate((flat, el), axis=1)
            if flat is not None:
                values = flat
                print(values.shape)
        else:
            values = values.cpu().data.numpy().squeeze()

        # print(self.layer_name, 'batch_count', self.batch_count)
        array_name = 'values'
        fpath_act = os.path.join(self.save_subdir, 'activations_epoch-%06d.h5' % self.epoch)
        # print("Saving %s to %s." % (acts.shape, fpath_act))
        if self.batch_count == 0:
            # using pytables
            with tb.File(fpath_act, "w") as f:
                f.create_earray(f.root, array_name,
                                atom=tb.Atom.from_dtype(values.dtype),
                                obj=values,
                                title="layer activation values")
            # using h5py
            # with h5py.File(fpath_act, 'w') as hf:
            #     max_shape = list(values.shape)
            #     max_shape[0] = None
            #     hf.create_dataset(array_name,
            #                       data=values,
            #                       compression="gzip",
            #                       chunks=True,
            #                       maxshape=max_shape)
        else:
            # using pytables
            try:
                with tb.File(fpath_act, "a") as f:
                    arr = getattr(f.root, array_name)
                    if arr.ndim == values.ndim + 1:
                        values = np.expand_dims(values, axis=0)
                    # print('arr.shape', self.layer_name, arr.ndim, values.ndim, arr[:].shape, values.shape)
                    arr.append(values)
            except ValueError as ve:
                print("Error while appending to layer %s:" % self.layer_name, ve)
                # print('values.shape', values.shape)
                # print('values.shape2', values.shape)
                raise ve
                # using h5py
                # with h5py.File(fpath_act, 'a') as hf:
                #     hf[array_name].resize((hf[array_name].shape[0] + values.shape[0]), axis=0)
                #     hf[array_name][-values.shape[0]:] = values
        self.batch_count += 1

    def get_lambda_to_file(self, m):
        return lambda m, in_, out_: self.to_file(out_.cpu().data.numpy().squeeze())

    def get_lambda_append(self, m):
        return lambda m, in_, out_: self.append(out_.cpu().data.numpy().squeeze())

    def get_lambda_to_h5(self, m):
        return lambda m, in_, out_: self.to_h5(out_)
        # return lambda m, in_, out_: self.to_h5(out_.cpu().data.numpy().squeeze())

    def set_hook(self, handle):
        self.handle = handle

    def cleanup(self):
        # print("cleanup", self.layer_name)
        if self.handle is not None:
            # print("cleanup hook after ", self.batch_count)
            self.handle.remove()
            del self.handle
            self.handle = None
        del self.activations
        self.activations = []

    def __del__(self):
        self.cleanup()
