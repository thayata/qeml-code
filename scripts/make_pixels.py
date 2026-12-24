"""Recreate the 14x14 input images used in the experiment from the original MNIST files.

Image IDs 0-59,999 are the MNIST training set and 60,000-69,999 the test set, in the
order distributed by torchvision. Each 28x28 image (gray values scaled to [0, 1]) is
average-pooled over 2x2 blocks.

usage: python make_pixels.py [MNIST_ROOT]   ->  pixels.npz (image_id, label, pixels)
"""
import sys
import numpy as np
import torch
import torchvision
import torchvision.transforms as T

root = sys.argv[1] if len(sys.argv) > 1 else "./data"
pool = torch.nn.AvgPool2d(kernel_size=2, stride=2)
X, y = [], []
for train in (True, False):
    ds = torchvision.datasets.MNIST(root=root, train=train, download=True, transform=T.ToTensor())
    for img, lab in ds:
        X.append(pool(img).squeeze().numpy()); y.append(lab)
np.savez_compressed("pixels.npz", image_id=np.arange(len(y), dtype=np.int32),
                    label=np.array(y, np.int8), pixels=np.array(X, np.float32))
