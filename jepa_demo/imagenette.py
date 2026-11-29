"""Imagenette-160 (10-class ImageNet subset): download, extract, load as uint8 arrays."""
import os
import tarfile
import urllib.request

import numpy as np
from PIL import Image, ImageOps

URL = 'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz'
# sorted wnid order == ImageFolder class order
CLASSES = ('tench', 'English springer', 'cassette player', 'chain saw', 'church',
           'French horn', 'garbage truck', 'gas pump', 'golf ball', 'parachute')


def download(root):
    """Returns the extracted folder <root>/imagenette2-160 (contains train/ and val/)."""
    folder = os.path.join(root, 'imagenette2-160')
    if not os.path.isdir(os.path.join(folder, 'train')):
        os.makedirs(root, exist_ok=True)
        tgz = os.path.join(root, 'imagenette2-160.tgz')
        if not os.path.exists(tgz):
            urllib.request.urlretrieve(URL, tgz)
        with tarfile.open(tgz) as t:
            try:
                t.extractall(root, filter='data')
            except TypeError:       # Python without the extraction-filter argument
                t.extractall(root)
    return folder


def load_split(folder, split, size=128):
    """Resize the short side to `size`, center-crop to size x size. Returns x[N,S,S,3] uint8, y[N]."""
    d = os.path.join(folder, split)
    xs, ys = [], []
    # only real class folders / image files (the archive may contain hidden files like .DS_Store)
    wnids = sorted(w for w in os.listdir(d) if os.path.isdir(os.path.join(d, w)))
    for lab, wnid in enumerate(wnids):
        for fn in sorted(os.listdir(os.path.join(d, wnid))):
            if fn.startswith('.') or not fn.lower().endswith(('.jpeg', '.jpg', '.png')):
                continue
            img = Image.open(os.path.join(d, wnid, fn)).convert('RGB')
            xs.append(np.asarray(ImageOps.fit(img, (size, size), Image.BICUBIC)))
            ys.append(lab)
    return np.stack(xs), np.array(ys, dtype=np.int64)
