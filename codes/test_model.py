import argparse
import gzip
import os
from struct import unpack

import mynn as nn
import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))


def _mnist_file(name):
    return os.path.join(CODE_DIR, 'dataset', 'MNIST', name)


def load_test_data():
    test_images_path = _mnist_file('t10k-images-idx3-ubyte.gz')
    test_labels_path = _mnist_file('t10k-labels-idx1-ubyte.gz')

    with gzip.open(test_images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28 * 28)

    with gzip.open(test_labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        test_labs = np.frombuffer(f.read(), dtype=np.uint8)

    test_imgs = test_imgs.astype(np.float32) / np.float32(255.0)
    return test_imgs, test_labs


def main():
    parser = argparse.ArgumentParser(description='Evaluate saved model on MNIST test set')
    parser.add_argument('--model', choices=['mlp', 'cnn'], default='mlp')
    parser.add_argument(
        '--path',
        default=os.path.join(CODE_DIR, 'best_models', 'mlp_baseline', 'best_model.pickle'),
    )
    args = parser.parse_args()

    if args.model == 'mlp':
        model = nn.models.Model_MLP()
    else:
        model = nn.models.Model_CNN()

    model.load_model(args.path)
    model.eval()

    test_imgs, test_labs = load_test_data()
    logits = model(test_imgs)
    acc = nn.metric.accuracy(logits, test_labs)
    print(f"Test accuracy ({args.model}, {args.path}): {acc:.5f}")


if __name__ == '__main__':
    main()
