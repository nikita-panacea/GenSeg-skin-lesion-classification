#!/usr/bin/env python3
# running_files/test_isic.py
"""
Inference script for DenseNet classifier when only Images/ + ground_truth.csv are available.

If a Masks/ folder exists under --dataroot it will use the original CarvanaDataset.
If Masks/ is missing, the script will use an ImageOnlyDataset that does not require mask files.
"""
import os
import sys
import argparse
import time
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, Dataset

from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix

sys.path.append('.')

from models_pix2pix.densenet_classifier import DenseNetClassifier
# We'll try to import the original loader, but fallback is fine
try:
    from util.ISIC_loader import CarvanaDataset as BasicDataset
    _have_basic = True
except Exception:
    BasicDataset = None
    _have_basic = False

# -------------------------
# ImageOnlyDataset (works with Images/ + ground_truth.csv only)
# -------------------------
class ImageOnlyDataset(Dataset):
    """
    Minimal dataset for inference when only Images/ + ground_truth.csv exist.
    Returns same keys as BasicDataset to be compatible with evaluation code.
    """
    def __init__(self, images_dir: str, scale: float = 1.0, mask_suffix: str = ''):
        self.images_dir = Path(images_dir)
        assert self.images_dir.exists(), f'Images dir not found: {images_dir}'
        assert 0 < scale <= 1, 'Scale must be between 0 and 1'
        self.scale = scale
        self.mask_suffix = mask_suffix

        # collect image ids (base filenames without extension)
        self.ids = [os.path.splitext(f)[0] for f in os.listdir(images_dir) if not f.startswith('.')]

        # load labels from typical locations (same search order as BasicDataset)
        self.labels_dict = {}
        self.labels_name = {}
        csv_candidates = [
            self.images_dir / 'labels.csv',
            self.images_dir.parent / 'labels.csv',
            self.images_dir / 'ground_truth.csv',
            self.images_dir.parent / 'ground_truth.csv'
        ]
        csv_path = None
        for c in csv_candidates:
            if c.exists():
                csv_path = c
                break

        if csv_path is not None:
            with open(csv_path, newline='') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    fname = row.get('filename') or row.get('image') or row.get('id') or ''
                    if not fname:
                        continue
                    base = os.path.splitext(fname)[0]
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
            raise RuntimeError(f'No input files found in {images_dir}')

        # target size used by BasicDataset in your repo
        self.target_size = (256, 256)

    @staticmethod
    def _pil_loader(path):
        from PIL import Image
        return Image.open(path)

    @staticmethod
    def _preprocess_img(pil_img, size=None, is_mask=False):
        import numpy as np
        from PIL import Image
        if size is not None:
            if is_mask:
                pil_img = pil_img.resize(size, resample=Image.NEAREST)
            else:
                pil_img = pil_img.resize(size, resample=Image.BICUBIC)
        arr = np.asarray(pil_img)
        if is_mask:
            if arr.ndim == 3:
                arr = arr[..., 0]
            arr = np.expand_dims(arr, axis=0)
            arr = arr.astype(np.float32) / 255.0
        else:
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            arr = arr.transpose((2, 0, 1))
            arr = arr.astype(np.float32) / 255.0
        return arr

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        import torch
        name = self.ids[idx]
        # find one matching image
        candidates = list(self.images_dir.glob(name + '.*'))
        if len(candidates) == 0:
            raise RuntimeError(f'No image found for ID {name}')
        # pick first if multiple (shouldn't happen)
        img_path = candidates[0]

        pil_img = self._pil_loader(img_path)
        img_arr = self._preprocess_img(pil_img, size=self.target_size, is_mask=False)  # (3,H,W)

        # create dummy mask arrays (zeros) to preserve API expected by code that may use masks
        mask_arr = np.zeros((1, self.target_size[1], self.target_size[0]), dtype=np.float32)  # (1,H,W) - note H,W order
        image_pix_arr = img_arr.copy()
        mask_pix_arr = mask_arr.copy()

        image_tensor = torch.as_tensor(image_pix_arr).float().contiguous()
        mask_tensor = torch.as_tensor(mask_pix_arr).float().contiguous()

        image_for_model = torch.as_tensor(img_arr).float().contiguous()
        mask_for_model = torch.as_tensor(mask_arr).long().contiguous()

        label = float(self.labels_dict.get(name, 0))
        label_name = self.labels_name.get(name, 'benign' if label == 0.0 else 'malignant')

        return {
            'image': image_for_model,
            'mask': mask_for_model,
            'image_pix2pix': image_tensor,
            'mask_pix2pix': mask_tensor,
            'label': torch.tensor(label, dtype=torch.float32),
            'label_name': label_name,
        }

# -------------------------
# flexible loader + evaluation functions (unchanged from prior script)
# -------------------------
def _flexible_load_state_dict(net, path, map_location='cpu'):
    if not os.path.exists(path):
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    ckpt = torch.load(path, map_location=map_location)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        sd = ckpt['state_dict']
    else:
        sd = ckpt

    def try_load(sd_try):
        try:
            net.load_state_dict(sd_try)
            return True
        except Exception:
            return False

    if try_load(sd):
        return

    is_dp = isinstance(net, torch.nn.DataParallel)
    keys = list(sd.keys())

    if is_dp and not any(k.startswith('module.') for k in keys):
        sd_add = {'module.' + k: v for k, v in sd.items()}
        if try_load(sd_add):
            return

    if (not is_dp) and any(k.startswith('module.') for k in keys):
        sd_strip = {k.replace('module.', ''): v for k, v in sd.items()}
        if try_load(sd_strip):
            return

    if is_dp and any(k.startswith('model.') for k in keys) and not any(k.startswith('module.model.') for k in keys):
        sd_add2 = {'module.' + k: v for k, v in sd.items()}
        if try_load(sd_add2):
            return

    if any('.' in k for k in keys):
        sd_strip_first = {'.'.join(k.split('.')[1:]): v for k, v in sd.items()}
        if try_load(sd_strip_first):
            return

    sample_loaded = keys[:10]
    raise RuntimeError(f'Could not load state_dict from {path}. Sample keys: {sample_loaded}. Net is DataParallel={is_dp}.')

def evaluate_classifier(net, dataloader, device, use_imagenet_norm=False, out_csv=None, dataset_obj=None, subset_indices=None):
    net.eval()
    loss_fn = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_samples = 0
    all_targets = []
    all_probs = []
    all_logits = []
    all_ids = []
    all_label_names = []

    idx_pointer = 0
    subset_list = list(subset_indices) if subset_indices is not None else None

    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device=device, dtype=torch.float32)
            labels = batch['label'].to(device=device, dtype=torch.float32).view(images.size(0), 1)

            if use_imagenet_norm:
                mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
                images = (images - mean) / std

            logits = net(images)
            if logits.dim() == 1:
                logits = logits.view(-1, 1)
            loss = loss_fn(logits, labels)
            bs = images.size(0)
            total_loss += loss.item() * bs
            total_samples += bs

            probs = torch.sigmoid(logits).view(-1).cpu().numpy()
            tgts = labels.view(-1).cpu().numpy()
            logits_np = logits.view(-1).cpu().numpy()

            all_probs.extend(probs.tolist())
            all_targets.extend(tgts.tolist())
            all_logits.extend(logits_np.tolist())

            if subset_list is not None and dataset_obj is not None:
                batch_ids = [dataset_obj.ids[i] for i in subset_list[idx_pointer:idx_pointer + bs]]
                batch_label_names = [dataset_obj.labels_name.get(bid, '') if hasattr(dataset_obj, 'labels_name') else '' for bid in batch_ids]
                idx_pointer += bs
            else:
                # try to fetch label_name from dataset if possible
                batch_ids = [None] * bs
                batch_label_names = [''] * bs

            all_ids.extend(batch_ids)
            all_label_names.extend(batch_label_names)

    avg_loss = total_loss / max(1, total_samples)
    auc = float('nan')
    try:
        if len(np.unique(all_targets)) > 1:
            auc = roc_auc_score(all_targets, all_probs)
    except Exception:
        auc = float('nan')

    preds_binary = [1 if p >= 0.5 else 0 for p in all_probs]
    acc = accuracy_score(all_targets, preds_binary)
    try:
        tn, fp, fn, tp = confusion_matrix(all_targets, preds_binary).ravel()
    except Exception:
        tn = fp = fn = tp = None

    if out_csv:
        header = ['id', 'label', 'label_name', 'logit', 'prob', 'pred_binary']
        with open(out_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for i, img_id in enumerate(all_ids):
                writer.writerow([
                    img_id,
                    int(all_targets[i]) if all_targets[i] is not None else '',
                    all_label_names[i] if i < len(all_label_names) else '',
                    float(all_logits[i]) if all_logits[i] is not None else '',
                    float(all_probs[i]) if all_probs[i] is not None else '',
                    int(preds_binary[i])
                ])

    net.train()
    return {
        'avg_loss': avg_loss,
        'auc': auc,
        'accuracy': acc,
        'confusion': (tn, fp, fn, tp),
        'n_samples': total_samples
    }

# -------------------------
# CLI and main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataroot', required=True, help='root folder containing Images/ (and optional Masks/)')
    ap.add_argument('--checkpoint', required=True, help='path to classifier checkpoint (best_classifier.pth / latest_classifier.pth / classifier_final.pth)')
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--device', default='cuda:0', help='torch device (e.g. cuda:0 or cpu)')
    ap.add_argument('--out_csv', default='classifier_predictions.csv', help='output CSV file for per-image predictions (set "" to disable)')
    ap.add_argument('--n_test', type=int, default=0, help='if >0, use last n_test examples from dataset; otherwise use whole dataset')
    ap.add_argument('--use_imagenet_norm', action='store_true', help='apply ImageNet normalization before classifier (set if densenet pretrained True)')
    ap.add_argument('--in_channels', type=int, default=3, help='input channels expected by classifier (default 3)')
    ap.add_argument('--num_classes', type=int, default=1, help='classifier output classes (1 for binary logit)')
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or 'cpu' in args.device else 'cpu')

    images_dir = os.path.join(args.dataroot, 'Images')
    masks_dir = os.path.join(args.dataroot, 'Masks')

    if not os.path.isdir(images_dir):
        raise RuntimeError(f'Images/ not found under {args.dataroot}. Expected structure: {args.dataroot}/Images')

    # Choose dataset class depending on Masks presence
    if os.path.isdir(masks_dir) and _have_basic:
        print('Using original CarvanaDataset (Images + Masks found).')
        dataset = BasicDataset(images_dir, masks_dir, scale=1.0, mask_suffix='')
    else:
        print('Masks/ not found or BasicDataset unavailable. Using ImageOnlyDataset (Images + labels CSV only).')
        dataset = ImageOnlyDataset(images_dir, scale=1.0)

    # choose subset for testing
    n_total = len(dataset)
    if args.n_test > 0:
        n_test = min(args.n_test, n_total)
        indices = list(range(n_total))
        test_indices = indices[-n_test:]
        test_set = Subset(dataset, test_indices)
        print(f'Using last {n_test} samples for test (from {n_total})')
    else:
        test_indices = list(range(n_total))
        test_set = Subset(dataset, test_indices)
        print(f'Using full dataset for test ({n_total} samples)')

    loader_args = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, shuffle=False)
    test_loader = DataLoader(test_set, **loader_args)

    model = DenseNetClassifier(pretrained=False, in_channels=args.in_channels, num_classes=args.num_classes)
    model = model.to(device)

    # load checkpoint
    try:
        _flexible_load_state_dict(model, args.checkpoint, map_location=device)
        print(f'Loaded checkpoint from {args.checkpoint}')
    except Exception as e:
        print(f'Primary load failed: {e}. Trying direct torch.load fallback...')
        ckpt = torch.load(args.checkpoint, map_location=device)
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            sd = ckpt['state_dict']
        elif isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            sd = ckpt['model_state_dict']
        else:
            sd = ckpt
        try:
            model.load_state_dict(sd)
            print('Loaded checkpoint via fallback.')
        except Exception as e2:
            raise RuntimeError(f'Could not load checkpoint: {e2}')

    out_csv = args.out_csv if args.out_csv != '' else None
    metrics = evaluate_classifier(model, test_loader, device, use_imagenet_norm=args.use_imagenet_norm, out_csv=out_csv, dataset_obj=dataset, subset_indices=test_indices)

    print('--- Inference results ---')
    print(f"Samples: {metrics['n_samples']}")
    print(f"Avg loss: {metrics['avg_loss']:.6f}")
    print(f"AUC: {metrics['auc'] if not np.isnan(metrics['auc']) else 'nan'}")
    print(f"Accuracy: {metrics['accuracy']:.6f}")
    print(f"Confusion (tn, fp, fn, tp): {metrics['confusion']}")
    if out_csv:
        print(f'Predictions CSV saved to: {os.path.abspath(out_csv)}')

if __name__ == '__main__':
    main()
