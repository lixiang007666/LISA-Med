import os

from torch.utils import data
import numpy as np
from PIL import Image
from dataloaders.normalize import normalize_image_to_0_1


def _resolve_tif_path(rel_path: str) -> str:
    if rel_path.endswith('.tif') and not rel_path.endswith('-1.tif'):
        return rel_path[:-4] + '-1.tif'
    return rel_path


class OPTIC_dataset(data.Dataset):
    def __init__(self, root, img_list, label_list=None, target_size=512, batch_size=None, img_normalize=True):
        super().__init__()
        self.root = root
        self.img_list = list(img_list)
        self.label_list = list(label_list) if label_list is not None else None
        self.len = len(self.img_list)
        self.target_size = (target_size, target_size)
        self.img_normalize = img_normalize

    def __len__(self):
        return self.len

    def __getitem__(self, item):
        img_file = os.path.join(self.root, self.img_list[item])
        img = Image.open(img_file)
        img = img.resize(self.target_size)
        img_npy = np.array(img).transpose(2, 0, 1).astype(np.float32)
        if self.img_normalize:
            img_npy = normalize_image_to_0_1(img_npy)

        label_rel = None if self.label_list is None else self.label_list[item]
        if label_rel is None or (isinstance(label_rel, float) and np.isnan(label_rel)):
            return img_npy, None, img_file

        label_file = os.path.join(self.root, _resolve_tif_path(str(label_rel)))
        label = Image.open(label_file).convert('L')
        label = label.resize(self.target_size, resample=Image.NEAREST)
        label_npy = np.array(label)

        mask = np.zeros_like(label_npy)
        mask[label_npy < 255] = 1
        mask[label_npy == 0] = 2
        return img_npy, mask[np.newaxis], img_file
