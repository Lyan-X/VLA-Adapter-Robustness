# -*- coding: utf-8 -*-
"""Goal 02 photometric transforms, applied in the RLDS TensorFlow image pipeline."""
import hashlib
import json
import os
from pathlib import Path


def rng_digest():
    """Read existing RNG states without drawing from any stream."""
    import pickle
    import random
    import numpy as np
    import torch
    h = hashlib.sha256()
    for obj in (random.getstate(), np.random.get_state()):
        h.update(pickle.dumps(obj, protocol=4))
    h.update(torch.get_rng_state().numpy().tobytes())
    if torch.cuda.is_initialized():
        for state in torch.cuda.get_rng_state_all():
            h.update(state.cpu().numpy().tobytes())
    return h.hexdigest()


def photometric_parameters(seed, mode, camera_index=0, timestep=0):
    import tensorflow as tf
    if mode == 'G':
        shared = photometric_parameters(seed, 'C1', 0, 0)
        independent = photometric_parameters(seed, 'C2', camera_index, timestep)
        return (shared[0], *independent[1:])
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
    if mode not in ('C0', 'C1', 'G', 'C2'):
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
                # Log actual stateless draws, without changing the random stream.
                gate = tf.compat.v1.Print(
                    params[0], [seed, tf.constant(stable_names.index(name)), *params],
                    message='VLA_AUG_SAMPLE ', first_n=400)
                params = (gate, *params[1:])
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
        # Record the upstream stateless seed and operation seeds without changing draws.
        original_image_augment = dl.transforms.augment_image
        def audited_image_augment(image, seed=None, **kwargs):
            if seed is not None:
                current = seed
                op_seeds = []
                for _ in kwargs["augment_order"]:
                    current = tf.random.stateless_uniform(
                        [2], current, maxval=tf.dtypes.int32.max, dtype=tf.int32)
                    op_seeds.append(current)
                seed = tf.compat.v1.Print(
                    seed, [seed, tf.stack(op_seeds), tf.constant(json.dumps(kwargs, default=str))],
                    message="VLA_C0_AUG_SAMPLE ", first_n=400, summarize=-1)
            return original_image_augment(image, seed=seed, **kwargs)
        dl.transforms.augment_image = audited_image_augment

    order_path = os.environ.get('VLA_SAMPLE_ORDER_LOG')
    if order_path:
        original_call = RLDSBatchTransform.__call__
        order_stream = Path(order_path).open('x', encoding='utf-8', buffering=1)
        audit_stream = Path(os.environ["VLA_SAMPLE_CHECKPOINT_LOG"]).open("x", encoding="utf-8", buffering=1)
        count = [0]
        def track(self, batch):
            index = count[0]
            count[0] += 1
            update = 3001 + index // 16
            if index < 400 or update in (5000, 8000, 10000):
                import numpy as np
                h = hashlib.sha256()
                for value in (batch["dataset_name"], batch["task"]["language_instruction"]):
                    h.update(value if isinstance(value, bytes) else str(value).encode("utf-8"))
                for value in (batch["action"], batch["observation"].get("proprio")):
                    if value is not None:
                        a = np.ascontiguousarray(value)
                        h.update(str(a.shape).encode())
                        h.update(a.tobytes())
                sample_hash = h.hexdigest()
                if index < 400:
                    order_stream.write(json.dumps({"sample_index": index, "sample_sha256": sample_hash}) + "\n")
                    if index == 399:
                        order_stream.close()
                images = {}
                for key, value in sorted(batch["observation"].items()):
                    if key.startswith("image_"):
                        a = np.ascontiguousarray(value)
                        images[key] = hashlib.sha256(a.tobytes()).hexdigest()
                timestep = batch["observation"].get("timestep")
                audit_stream.write(json.dumps({
                    "sample_index": index, "optimizer_update": update,
                    "sample_sha256": sample_hash, "image_sha256": images,
                    "timestep": None if timestep is None else int(np.asarray(timestep).reshape(-1)[0]),
                    "rng_sha256": rng_digest()
                }) + "\n")
            return original_call(self, batch)
        RLDSBatchTransform.__call__ = track
