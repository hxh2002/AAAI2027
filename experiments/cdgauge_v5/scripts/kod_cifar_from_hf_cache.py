"""Materialise CIFAR-10 in torchvision's batch layout from the local HF cache.

The upstream ``get_data`` calls ``torchvision.datasets.CIFAR10(download=True)``,
which would fetch a 170 MB tarball from Toronto.  On this host that link runs at
tens of KB/s, while the same dataset already sits in the HuggingFace cache as
Arrow shards.  This script decodes the lossless PNG payloads back to the
canonical ``(N, 3, 32, 32)`` uint8 layout and writes ``cifar-10-batches-py``.

It is a data-materialisation step only: no pixel is resampled, and the produced
files are hashed so the run manifest can pin them.  It does not claim byte
identity with the Toronto tarball; if that archive is later downloaded, the
arrays can be compared directly.
"""

import hashlib
import io
import pickle
from pathlib import Path

import numpy as np
import pyarrow.ipc as ipc
from PIL import Image

CACHE = Path.home()/('.cache/huggingface/datasets/uoft-cs___cifar10/plain_text/0.0.0'
             '/0b2714987fa478483af9968de7c934580d0bb9a2')
OUT = Path('external/kod_data/cifar-10-batches-py')
LABELS = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']


def load(path):
    reader = ipc.open_file(path) if path.read_bytes()[:6] == b'ARROW1' else ipc.open_stream(path)
    table = reader.read_all()
    features = table.column('img').to_pylist()
    labels = table.column('label').to_pylist()
    pixels = np.empty((table.num_rows, 3, 32, 32), dtype=np.uint8)
    for index, feature in enumerate(features):
        image = Image.open(io.BytesIO(feature['bytes'])).convert('RGB')
        if image.size != (32, 32):
            raise ValueError(f'unexpected image size {image.size}')
        pixels[index] = np.asarray(image).transpose(2, 0, 1)
    return pixels, labels


def write_batch(path, pixels, labels, batch_label):
    payload = {
        'batch_label': batch_label,
        'labels': list(labels),
        'data': pixels.reshape(len(pixels), -1),
        'filenames': [f'{batch_label}_{index}.png' for index in range(len(pixels))],
    }
    with open(path, 'wb') as handle:
        pickle.dump(payload, handle, protocol=4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train_pixels, train_labels = load(CACHE / 'cifar10-train.arrow')
    test_pixels, test_labels = load(CACHE / 'cifar10-test.arrow')
    if train_pixels.shape[0] != 50000 or test_pixels.shape[0] != 10000:
        raise ValueError('unexpected split sizes')
    for split, labels in (('train', train_labels), ('test', test_labels)):
        counts = np.bincount(np.asarray(labels), minlength=10)
        if counts.tolist() != ([5000] * 10 if split == 'train' else [1000] * 10):
            raise ValueError(f'{split} is not class balanced: {counts.tolist()}')

    for index in range(5):
        chunk = slice(index * 10000, (index + 1) * 10000)
        write_batch(OUT / f'data_batch_{index + 1}', train_pixels[chunk], train_labels[chunk],
                    f'training batch {index + 1} of 5')
    write_batch(OUT / 'test_batch', test_pixels, test_labels, 'testing batch 1 of 1')
    with open(OUT / 'batches.meta', 'wb') as handle:
        pickle.dump({'label_names': LABELS, 'num_cases_per_batch': 10000, 'num_vis': 3072},
                    handle, protocol=4)

    for path in sorted(OUT.iterdir()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f'{path.name}\t{path.stat().st_size}\t{digest}')
    print('pixel_sha256', hashlib.sha256(train_pixels.tobytes()).hexdigest())


if __name__ == '__main__':
    main()
