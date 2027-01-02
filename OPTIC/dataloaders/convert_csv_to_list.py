import os
import pandas as pd


def convert_labeled_list(root, csv_list):
    img_list = list()
    label_list = list()
    has_labels = False
    for csv_file in csv_list:
        data = pd.read_csv(os.path.join(root, csv_file))
        img_list += data['image'].tolist()
        if 'mask' in data.columns:
            masks = data['mask'].tolist()
            has_labels = has_labels or any(pd.notna(m) for m in masks)
            label_list += [m if pd.notna(m) else None for m in masks]
        else:
            label_list += [None] * len(data)
    return img_list, (label_list if has_labels else None)
