import numpy as np


def normalize_image(img_npy):
    """
    :param img_npy: b, c, h, w
    """
    for b in range(img_npy.shape[0]):
        for c in range(img_npy.shape[1]):
            std = img_npy[b, c].std()
            denom = std if std > 0 else 1.0
            img_npy[b, c] = (img_npy[b, c] - img_npy[b, c].mean()) / denom
    return img_npy


def normalize_image_to_0_1(img):
    if len(img.shape) == 4:
        for b in range(img.shape[0]):
            span = img[b].max() - img[b].min()
            img[b] = (img[b] - img[b].min()) / span if span > 0 else np.zeros_like(img[b])
    else:
        span = img.max() - img.min()
        img = (img - img.min()) / span if span > 0 else np.zeros_like(img)
    return img


def normalize_image_to_m1_1(img):
    span = img.max() - img.min()
    if span <= 0:
        return np.zeros_like(img)
    return -1 + 2 * (img - img.min()) / span
