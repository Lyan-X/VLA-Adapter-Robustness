# -*- coding: utf-8 -*-
"""Goal 02 photometric transforms, applied in the RLDS TensorFlow image pipeline."""
import hashlib
import json
import os
from pathlib import Path


def photometric_parameters(seed, mode, camera_index=0, timestep=0):
    import tensorflow as tf
    seed = tf.random.experimental.stateless_fold_in(tf.cast(seed, tf.int32), 21739)
    if mode == 'C2':
        seed = tf.random.experimental.stateless_fold_in(seed, tf.cast(camera_index, tf.int32))
        seed = tf.random.experimental.stateless_fold_in(seed, tf.cast(timestep, tf.int32))
    elif mode != 'C1':
        raise ValueError(mode)
    u = tf.random.stateless_uniform([5], seed=seed, dtype=tf.float32)
    return (u[0] < .8, .8 + .4*u[1], .8 + .4*u[2], .85 + .3*u[3], -.03 + .06*u[4])


def apply_photometric(image, parameters):
    import tensorflow as tf
    enabled, brightness, contrast, saturation, hue = parameters
    dtype = image.dtype
    def transform():
        x = tf.image.convert_image_dtype(image, tf.float32)
        x = tf.clip_by_value(x * brightness, 0., 1.)
        x = tf.clip_by_value(tf.image.adjust_contrast(x, contrast), 0., 1.)
        x = tf.clip_by_value(tf.image.adjust_saturation(x, saturation), 0., 1.)
        x = tf.clip_by_value(tf.image.adjust_hue(x, hue), 0., 1.)
        return tf.image.convert_image_dtype(x, dtype, saturate=True)
    return tf.cond(enabled, transform, lambda: image)


def install(mode):
    """Leave C0 upstream intact and replace only its photometric operations for C1/C2."""
    if mode not in ('C0', 'C1', 'C2'):
        raise ValueError(mode)
    import tensorflow as tf
    import dlimp as dl
    from prismatic.vla.datasets.rlds import obs_transforms
    from prismatic.vla.datasets.datasets import RLDSBatchTransform

    original_augment = obs_transforms.augment
    if mode != 'C0':
        def augment(obs, seed, augment_kwargs):
            if 'augment_order' not in augment_kwargs or 'random_resized_crop' not in augment_kwargs:
                raise RuntimeError('Expected upstream geometric crop configuration')
            names = {key[6:] for key in obs if key.startswith('image_')}
            stable_names = sorted(names)
            for i, name in enumerate(names):
                key = 'image_' + name
                image = obs[key]
                crop_seed = seed + i
                params = photometric_parameters(seed, mode, stable_names.index(name), obs.get('timestep', 0))
                def transform(image=image, crop_seed=crop_seed, params=params):
                    cropped = dl.transforms.augment_image(
                        image, seed=crop_seed, augment_order=['random_resized_crop'],
                        random_resized_crop=augment_kwargs['random_resized_crop'])
                    return apply_photometric(cropped, params)
                obs[key] = tf.cond(obs['pad_mask_dict'][key], transform, lambda image=image: image)
            return obs
        obs_transforms.augment = augment
    else:
        obs_transforms.augment = original_augment

    order_path = os.environ.get('VLA_SAMPLE_ORDER_LOG')
    if order_path:
        original_call = RLDSBatchTransform.__call__
        order_stream = Path(order_path).open('x', encoding='utf-8', buffering=1)
        count = [0]
        def track(self, batch):
            if count[0] < 400:
                import numpy as np
                h = hashlib.sha256()
                for value in (batch['dataset_name'], batch['task']['language_instruction']):
                    h.update(value if isinstance(value, bytes) else str(value).encode('utf-8'))
                for value in (batch['action'], batch['observation'].get('proprio')):
                    if value is not None:
                        a = np.ascontiguousarray(value)
                        h.update(str(a.shape).encode())
                        h.update(a.tobytes())
                order_stream.write(json.dumps({'sample_index': count[0], 'sample_sha256': h.hexdigest()}) + '\n')
                count[0] += 1
                if count[0] == 400:
                    order_stream.close()
            return original_call(self, batch)
        RLDSBatchTransform.__call__ = track
