import os

import numpy as np

from . import imutils
from .common import BaseChangeDataset


class DamageAssessmentDataset(BaseChangeDataset):
    def _resolve_paths(self, item_name):
        item_name = item_name.strip()

        if not item_name:
            raise ValueError("Empty item_name found in data list")

        pre_img_name = f"{item_name}_pre_disaster.png"
        post_img_name = f"{item_name}_post_disaster.png"

        pre_mask_name = f"{item_name}_pre_disaster_target.png"
        post_mask_name = f"{item_name}_post_disaster_target.png"

        return (
            os.path.join(self.dataset_path, "images", pre_img_name),
            os.path.join(self.dataset_path, "images", post_img_name),
            os.path.join(self.dataset_path, "masks", pre_mask_name),
            os.path.join(self.dataset_path, "masks", post_mask_name),
        )

    def _load_mask(self, path):
        mask = self.loader(path)

        # 兼容单通道 [H, W] 与多通道 [H, W, C] 标签图
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        elif mask.ndim == 2:
            pass
        else:
            raise ValueError(
                f"Unsupported mask shape={mask.shape}, path={path}"
            )

        return mask

    def _transform(self, pre_img, post_img, loc_label, clf_label):
        if self.is_train:
            pre_img, post_img, loc_label, clf_label = imutils.random_crop_bda(
                pre_img, post_img, loc_label, clf_label, self.crop_size
            )
            pre_img, post_img, loc_label, clf_label = imutils.random_fliplr_bda(
                pre_img, post_img, loc_label, clf_label
            )
            pre_img, post_img, loc_label, clf_label = imutils.random_flipud_bda(
                pre_img, post_img, loc_label, clf_label
            )
            pre_img, post_img, loc_label, clf_label = imutils.random_rot_bda(
                pre_img, post_img, loc_label, clf_label
            )
            clf_label = clf_label.copy()
            clf_label[clf_label == 0] = 255

        pre_img = imutils.to_channel_first(imutils.normalize_img(pre_img))
        post_img = imutils.to_channel_first(imutils.normalize_img(post_img))
        return pre_img, post_img, np.asarray(loc_label), np.asarray(clf_label)

    def __getitem__(self, index):
        item_name = self.data_list[index]
        pre_path, post_path, loc_label_path, clf_label_path = self._resolve_paths(item_name)

        pre_img = self.loader(pre_path)
        post_img = self.loader(post_path)
        loc_label = self._load_mask(loc_label_path)
        clf_label = self._load_mask(clf_label_path)

        pre_img, post_img, loc_label, clf_label = self._transform(pre_img, post_img, loc_label, clf_label)
        return pre_img, post_img, loc_label, clf_label, item_name
