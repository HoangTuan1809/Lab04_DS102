import os
import numpy as np
from PIL import Image
from tqdm import tqdm

IMG_SIZE = (256, 256)
CLASSES = {"NORMAL": -1, "PNEUMONIA": 1}
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chest_xray")


def list_images(split_dir):
    items = []
    for name, label in CLASSES.items():
        folder = os.path.join(split_dir, name)
        for fname in sorted(os.listdir(folder)):
            if fname.startswith(".") or not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            items.append((os.path.join(folder, fname), label))
    return items


def load_split(split, root=ROOT):
    size = IMG_SIZE[0]
    x_path = os.path.join(root, f"cache_{split}_{size}_X.npy")
    y_path = os.path.join(root, f"cache_{split}_{size}_y.npy")

    if not os.path.exists(y_path):
        items = list_images(os.path.join(root, split))
        d = IMG_SIZE[0] * IMG_SIZE[1]
        X = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float32, shape=(len(items), d))
        y = np.empty(len(items), dtype=np.int32)
        for k, (path, label) in enumerate(tqdm(items, desc=f"Đọc ảnh {split}")):
            with Image.open(path) as im:
                img = np.asarray(im.convert("L").resize(IMG_SIZE), dtype=np.float32)
            X[k] = img.ravel() / 255.0
            y[k] = label
        X.flush()
        del X
        np.save(y_path, y)

    return np.load(x_path, mmap_mode="r"), np.load(y_path)