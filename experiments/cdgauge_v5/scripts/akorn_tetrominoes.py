"""Convert the DeepMind tetrominoes TFRecord into the ``.npz`` layout AKOrN reads.

Upstream performs this step with TensorFlow (``data/convert_tfrecord_to_np.py``).
Installing ``tensorflow-cpu`` would force a numpy downgrade in the audit
environment, so this script implements only the slice of TFRecord/Example
decoding that the tetrominoes loader actually needs: the two fixed-width byte
features ``image`` and ``mask``.  TensorFlow is never imported and the CRC32C
checksums are skipped; record boundaries are validated by exact length reads.

Split sizes and the ``[1:33, 1:33]`` crop copy the upstream converter so the
resulting ``.npz`` files are drop-in replacements.
"""
from __future__ import annotations

import argparse
import gzip
import struct
from pathlib import Path

import numpy as np

IMAGE_SHAPE = (35, 35, 3)
NUM_MASKS = 4
SPLIT_SIZES = {'eval': 64, 'test': 320, 'val': 10000, 'train': 60000}


def varint(buf: bytes, index: int):
    value = shift = 0
    while True:
        byte = buf[index]
        index += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, index
        shift += 7


def fields(buf: bytes):
    index, size = 0, len(buf)
    while index < size:
        key, index = varint(buf, index)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, index = varint(buf, index)
        elif wire in (1, 5):
            width = 8 if wire == 1 else 4
            value = buf[index:index + width]
            index += width
        elif wire == 2:
            length, index = varint(buf, index)
            value = buf[index:index + length]
            index += length
        else:
            raise ValueError(f'unsupported protobuf wire type {wire}')
        yield number, wire, value


def read_records(path: Path):
    with gzip.open(path, 'rb') as handle:
        while True:
            header = handle.read(8)
            if not header:
                return
            if len(header) != 8:
                raise ValueError('truncated TFRecord length header')
            length = struct.unpack('<Q', header)[0]
            handle.read(4)  # masked crc32c of the length, not verified
            payload = handle.read(length)
            if len(payload) != length:
                raise ValueError('truncated TFRecord payload')
            handle.read(4)  # masked crc32c of the payload, not verified
            yield payload


def byte_features(example: bytes):
    """Extract ``bytes_list`` entries from a tf.train.Example message."""
    found = {}
    for number, wire, features in fields(example):
        if number != 1 or wire != 2:
            continue
        for entry_number, entry_wire, entry in fields(features):
            if entry_number != 1 or entry_wire != 2:
                continue
            key, feature = None, None
            for field, field_wire, value in fields(entry):
                if field == 1 and field_wire == 2:
                    key = value.decode('utf-8')
                elif field == 2 and field_wire == 2:
                    feature = value
            if key is None or feature is None:
                continue
            for field, field_wire, value in fields(feature):
                if field != 1 or field_wire != 2:  # Feature.bytes_list
                    continue
                chunks = found.setdefault(key, [])
                for item, item_wire, blob in fields(value):
                    if item == 1 and item_wire == 2:  # BytesList.value
                        chunks.append(blob)
    return {key: b''.join(chunks) for key, chunks in found.items()}


def decode(example: bytes):
    features = byte_features(example)
    image = np.frombuffer(features['image'], dtype=np.uint8).reshape(IMAGE_SHAPE)
    mask = np.frombuffer(features['mask'], dtype=np.uint8).reshape(NUM_MASKS, *IMAGE_SHAPE[:2])
    image = image[1:33, 1:33]
    mask = mask[:, 1:33, 1:33]
    label = np.zeros(mask.shape[1:], dtype=np.uint8)
    for index in range(NUM_MASKS):
        label[mask[index] == 255] = index
    return image.transpose(2, 0, 1).astype(np.float32) / 255.0, label


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--source', required=True, help='tetrominoes_train.tfrecords')
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args(argv)

    total = sum(SPLIT_SIZES.values())
    images, labels = [], []
    for record in read_records(Path(args.source)):
        image, label = decode(record)
        images.append(image)
        labels.append(label)
        if len(images) % 5000 == 0:
            print(f'decoded {len(images)}', flush=True)
        if len(images) >= total:
            break
    if not images:
        raise RuntimeError('no records decoded')

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    images = np.stack(images)
    labels = np.stack(labels)
    cursor = 0
    for split, size in SPLIT_SIZES.items():
        take = min(size, len(images) - cursor)
        np.savez_compressed(output / f'tetrominoes_{split}.npz',
                            images=np.squeeze(images[cursor:cursor + take]),
                            labels=np.squeeze(labels[cursor:cursor + take]))
        print(f'{split}: {take} images -> {output / f"tetrominoes_{split}.npz"}', flush=True)
        cursor += take
    print(f'total decoded: {len(images)}')


if __name__ == '__main__':
    main()
