# util/ISIC_loader.py
"""
Finalized dataset loader for ISIC-style dataset.

Expected folder layout:
skin_malignancy_dataset/
    Images/
      IMG_0001.jpg
      ...
    Masks/
      IMG_0001_mask.png
      ...
    ground_truth.csv  (or labels.csv) with columns: filename,label,label_name

Returns a dict per item with keys:
 - 'image'         -> Tensor(float32) [C,H,W] in [0,1]
 - 'mask'          -> Tensor(long or float) [C,H,W] (single-channel usually)
 - 'image_pix2pix' -> Tensor(float32) [C,H,W] (same as 'image' but intended for pix2pix pipeline)
 - 'mask_pix2pix'  -> Tensor(float32) [C,H,W] (single channel mask used as input to pix2pix netG)
 - 'label'         -> Tensor(float32) scalar 0.0 or 1.0
 - 'label_name'    -> string 'benign' or 'malignant'
"""
import logging
from os import listdir
from os.path import splitext
from pathlib import Path
import csv

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# The user code expects a CarvanaDataset alias
class BasicDataset(Dataset):
    def __init__(self, images_dir: str, masks_dir: str, scale: float = 1.0, mask_suffix: str = ''):
        """
        images_dir: path to folder with images
        masks_dir:  path to folder with masks
        scale:      resize factor (keeps 1.0 by default)
        mask_suffix: optional suffix appended to mask filename (e.g. '_segmentation' or '_lesion')
        """
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        assert 0 < scale <= 1, 'Scale must be between 0 and 1'
        self.scale = scale
        self.mask_suffix = mask_suffix

        # collect image ids (base filenames without extension)
        self.ids = [splitext(f)[0] for f in listdir(images_dir) if not f.startswith('.')]

        # attempt to find labels CSV (labels.csv or ground_truth.csv)
        self.labels_dict = {}
        self.labels_name = {}
        csv_candidates = [
            self.images_dir / 'labels.csv',
            self.masks_dir / 'labels.csv',
            self.images_dir.parent / 'labels.csv',
            self.masks_dir.parent / 'labels.csv',
            self.images_dir / 'ground_truth.csv',
            self.masks_dir / 'ground_truth.csv',
            self.images_dir.parent / 'ground_truth.csv',
            self.masks_dir.parent / 'ground_truth.csv'
        ]
        csv_path = None
        for c in csv_candidates:
            if c.exists():
                csv_path = c
                break

        if csv_path is not None:
            logging.info(f'Loading labels from {csv_path}')
            with open(csv_path, newline='') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    # accept filename or image or id as column name
                    fname = row.get('filename') or row.get('image') or row.get('id') or ''
                    if not fname:
                        continue
                    base = splitext(fname)[0]
                    lbl_raw = row.get('label', 0)
                    try:
                        lbl = int(lbl_raw)
                    except Exception:
                        try:
                            lbl = int(float(lbl_raw))
                        except Exception:
                            lbl = 0
                    lbl_name = row.get('label_name', 'benign' if lbl == 0 else 'malignant')
                    self.labels_dict[base] = lbl
                    self.labels_name[base] = lbl_name

        if not self.ids:
            raise RuntimeError(f'No input file found in {images_dir}, make sure you put your images there')
        logging.info(f'Creating dataset with {len(self.ids)} examples')

    def __len__(self):
        return len(self.ids)

    @staticmethod
    def _pil_loader(path):
        """Load an image and convert to RGB unless it's a mask (grayscale)."""
        img = Image.open(path)
        return img

    @staticmethod
    def _preprocess_img(pil_img, size=None, is_mask=False):
        """
        Convert PIL image -> numpy array -> normalized tensor in [0,1]
        If is_mask True: returns single-channel array (H,W) or (1,H,W)
        """
        if size is not None:
            if is_mask:
                pil_img = pil_img.resize(size, resample=Image.NEAREST)
            else:
                pil_img = pil_img.resize(size, resample=Image.BICUBIC)

        arr = np.asarray(pil_img)
        if is_mask:
            # ensure single channel
            if arr.ndim == 3:
                # take first channel or convert to grayscale
                arr = arr[..., 0]
            arr = np.expand_dims(arr, axis=0)  # (1,H,W)
            arr = arr.astype(np.float32) / 255.0
        else:
            if arr.ndim == 2:
                # grayscale -> replicate channels
                arr = np.stack([arr, arr, arr], axis=-1)
            # to CHW
            arr = arr.transpose((2, 0, 1))
            arr = arr.astype(np.float32) / 255.0

        return arr

    def __getitem__(self, idx):
        name = self.ids[idx]

        # find single matching image file and mask file
        img_files = list(self.images_dir.glob(name + '.*'))
        mask_files = list(self.masks_dir.glob(name + self.mask_suffix + '.*'))

        if len(img_files) == 0:
            img_files = list(self.images_dir.glob(name + '.*'))  # retry
        if len(img_files) != 1:
            raise RuntimeError(f'Either no image or multiple images found for the ID {name}: {img_files}')
        if len(mask_files) != 1:
            # fallback: try mask without suffix
            mask_files = list(self.masks_dir.glob(name + '.*'))
            if len(mask_files) != 1:
                raise RuntimeError(f'Either no mask or multiple masks found for the ID {name}: {mask_files}')

        img_path = img_files[0]
        mask_path = mask_files[0]

        # load PILs
        pil_img = self._pil_loader(img_path)
        pil_mask = self._pil_loader(mask_path)

        # canonical resize to 256x256 (match pix2pix training size used elsewhere)
        target_size = (256, 256)
        img_arr = self._preprocess_img(pil_img, size=target_size, is_mask=False)          # (3,H,W) float32
        mask_arr = self._preprocess_img(pil_mask, size=target_size, is_mask=True)         # (1,H,W) float32

        # produce pix2pix versions (same as above; user code uses image_pix2pix and mask_pix2pix)
        image_pix_arr = img_arr.copy()
        mask_pix_arr = mask_arr.copy()

        # convert to tensors
        image_tensor = torch.as_tensor(image_pix_arr).float().contiguous()          # [3,H,W], float32 [0,1]
        mask_tensor = torch.as_tensor(mask_arr).float().contiguous()               # [1,H,W], float32 [0,1]

        # Also return image and mask in original expected names (some code uses 'image'/'mask')
        image_for_model = torch.as_tensor(img_arr).float().contiguous()
        mask_for_model = torch.as_tensor(mask_arr).long().contiguous()  # keep long for segmentation code compatibility

        # label lookup
        label = float(self.labels_dict.get(name, 0))
        label_name = self.labels_name.get(name, 'benign' if label == 0.0 else 'malignant')

        return {
            'image': image_for_model,                  # float tensor [3,H,W] in [0,1]
            'mask': mask_for_model,                    # long tensor [1,H,W] (segmentation compatibility)
            'image_pix2pix': image_tensor,             # float tensor [3,H,W] in [0,1] (for pix2pix)
            'mask_pix2pix': mask_tensor,               # float tensor [1,H,W] in [0,1] (for pix2pix generator input)
            'label': torch.tensor(label, dtype=torch.float32),  # scalar float 0/1
            'label_name': label_name,
        }

class CarvanaDataset(BasicDataset):
    """Alias used in the original repo (CarvanaDataset)"""
    def __init__(self, images_dir, masks_dir, scale=1.0, mask_suffix=''):
        super().__init__(images_dir, masks_dir, scale=scale, mask_suffix=mask_suffix)
