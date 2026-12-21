"""Exercise the exact stateless transforms on CPU and a real Spatial RLDS sample."""
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image, ImageDraw
from goal03_augmentation import apply_photometric, photometric_parameters

tf.config.set_visible_devices([], "GPU")
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
ROOT = Path(os.environ["VLA_RLDS_DIR"])


@tf.function
def sample():
    def one(i):
        seed = tf.stack([tf.constant(291, tf.int32), i])
        groups = []
        for mode in ("C1", "G", "C2"):
            for camera in (0, 1):
                p = photometric_parameters(seed, mode, camera, 0)
                groups.append(tf.stack([tf.cast(x, tf.float32) for x in p]))
        return tf.stack(groups)
    return tf.map_fn(one, tf.range(10000), fn_output_signature=tf.TensorSpec((6, 5), tf.float32))


def main():
    out = Path(sys.argv[1])
    data = sample().numpy()
    assert np.array_equal(data, sample().numpy())
    c1a, c1b, ga, gb, c2a, c2b = (data[:, i, :] for i in range(6))
    assert np.array_equal(c1a, c1b)
    assert np.array_equal(ga[:, 0], c1a[:, 0]) and np.array_equal(gb[:, 0], c1a[:, 0])
    assert np.array_equal(ga[:, 1:], c2a[:, 1:]) and np.array_equal(gb[:, 1:], c2b[:, 1:])
    assert np.any(ga[:, 1:] != gb[:, 1:])
    low = np.array([.8, .8, .85, -.03])
    high = np.array([1.2, 1.2, 1.15, .03])
    assert np.all(data[:, :, 1:] >= low - 1e-6) and np.all(data[:, :, 1:] <= high + 1e-6)
    frequencies = {}
    for mode, a, b, expected in (("C1", c1a, c1b, [.8, 0, .2]),
                                  ("G", ga, gb, [.8, 0, .2]),
                                  ("C2", c2a, c2b, [.64, .32, .04])):
        aa, bb = a[:, 0].astype(bool), b[:, 0].astype(bool)
        freq = np.array([(aa & bb).mean(), (aa ^ bb).mean(), (~aa & ~bb).mean()])
        assert np.max(np.abs(freq - expected)) < .02
        frequencies[mode] = {"both": float(freq[0]), "one": float(freq[1]), "neither": float(freq[2]),
                             "parameter_means": a[:, 1:].mean(axis=0).tolist()}
    builder = tfds.builder_from_directory(str(ROOT))
    opts = tf.data.Options()
    opts.threading.private_threadpool_size = 2
    episode = next(iter(builder.as_dataset(split="train", shuffle_files=False).with_options(opts)))
    step = next(iter(episode["steps"].take(1)))
    imgs = [step["observation"][name].numpy() for name in ("image", "wrist_image")]
    action = step["action"].numpy().copy()
    state = step["observation"]["state"].numpy().copy()
    assert all(im.shape == (256, 256, 3) and im.dtype == np.uint8 for im in imgs)
    assert action.shape == (7,) and state.shape == (8,)
    assert np.isfinite(action).all() and np.isfinite(state).all()
    for i in range(100):
        seed = tf.constant([291, i], tf.int32)
        if all(bool(photometric_parameters(seed, m, c)[0].numpy())
               for m in ("C1", "G", "C2") for c in (0, 1)):
            break
    else:
        raise RuntimeError("No preview seed")
    canvas = Image.new("RGB", (512, 1144), "white")
    draw = ImageDraw.Draw(canvas)
    for row, mode in enumerate(("Original", "C1", "G", "C2")):
        for camera in (0, 1):
            image = imgs[camera] if mode == "Original" else apply_photometric(
                tf.constant(imgs[camera]), photometric_parameters(seed, mode, camera)).numpy()
            assert image.shape == imgs[camera].shape and image.dtype == np.uint8
            x, y = camera * 256, row * 286
            draw.text((x + 5, y + 5), f"{mode} camera {camera}", fill="black")
            canvas.paste(Image.fromarray(image), (x, y + 25))
    canvas.save(out / "augmentation_preview.png")
    with (out / "augmentation_audit.json").open("x", encoding="utf-8") as f:
        json.dump({"status": "PASS", "draws": len(data), "frequencies": frequencies,
                   "real_sample_shapes": [list(x.shape) for x in imgs],
                   "action_shape": list(action.shape), "state_shape": list(state.shape),
                   "preview_seed": [291, i], "time_dimension": "one real input frame",
                   "checks": ["reproducible", "shared gate", "independent colors", "range", "real RGB"]},
                  f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
