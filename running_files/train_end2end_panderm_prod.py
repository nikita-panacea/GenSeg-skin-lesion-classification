#!/usr/bin/env python3
# ============================================================
# PanDerm + Pix2Pix (Production Training)
# ============================================================

import os, sys, time, logging
sys.path.append('.')

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms

from imgaug import augmenters as iaa
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, confusion_matrix

from util.ISIC_loader import CarvanaDataset
from options.train_options import TrainOptions
from util.config import get_config

from models_pix2pix import create_model, networks
from betty.engine import Engine
from betty.configs import Config, EngineConfig
from betty.problems import ImplicitProblem

from models_pix2pix.PanDerm.classification.models import get_encoder

# ============================================================
# Utilities
# ============================================================

def compute_metrics(y_true, y_prob, thresh=0.5):
    y_pred = (y_prob >= thresh).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    spec = tn / (tn + fp + 1e-8)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    return acc, prec, rec, spec, auc


# ============================================================
# PanDerm ViT Classifier
# ============================================================

class PanDermViTClassifier(nn.Module):
    def __init__(self, pretrained_checkpoint, embed_dim=768):
        super().__init__()
        dummy = type("", (), {})()
        dummy.pretrained_checkpoint = pretrained_checkpoint

        self.encoder, _ = get_encoder(
            dummy,
            model_name="PanDerm_Base_LP",
            which_img_norm="imagenet"
        )

        if hasattr(self.encoder, "head"):
            self.encoder.head = nn.Identity()

        self.classifier = nn.Linear(embed_dim, 1)

    def forward(self, x):
        feats = self.encoder.forward_features(x, is_train=self.training)
        return self.classifier(feats).view(-1, 1)


# ============================================================
# Main
# ============================================================

opt = TrainOptions().parse()
config = get_config(opt)

device = torch.device(f"cuda:{opt.cuda_index}" if torch.cuda.is_available() else "cpu")

save_root = os.path.join("./checkpoints", f"panderm_prod_{time.strftime('%Y%m%d_%H%M%S')}")
os.makedirs(save_root, exist_ok=True)

BEST_CKPT = os.path.join(save_root, "best_classifier.pth")
LATEST_CKPT = os.path.join(save_root, "latest_classifier.pth")

logging.basicConfig(level=logging.INFO)

# ============================================================
# Pix2Pix (auxiliary)
# ============================================================

pix2pix = create_model(opt)
pix2pix.setup(opt)
pix2pix.netG.to(device)
pix2pix.netD.to(device)

# ============================================================
# Dataset
# ============================================================

dataset = CarvanaDataset(
    opt.dataroot + "/Images",
    opt.dataroot + "/Masks",
    scale=1.0
)

indices = np.random.permutation(len(dataset))
split = int(0.9 * len(dataset))
train_set = Subset(dataset, indices[:split])
val_set = Subset(dataset, indices[split:])

train_loader = DataLoader(train_set, batch_size=opt.batch_size, shuffle=True, num_workers=4)
val_loader   = DataLoader(val_set, batch_size=opt.batch_size, shuffle=False, num_workers=4)

# ============================================================
# Augmentations
# ============================================================

mask_aug = iaa.Sequential([
    iaa.Fliplr(0.5),
    iaa.Affine(rotate=(-15, 15)),
    iaa.Affine(scale=(0.9, 1.1)),
])

photo_aug = transforms.Compose([
    transforms.RandomAutocontrast(),
    transforms.RandomEqualize(),
    transforms.ColorJitter(saturation=0.4),
])

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)

# ============================================================
# Losses
# ============================================================

pos_weight = torch.tensor([16858 / 8473], device=device)
criterion_cls = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
criterionGAN  = networks.GANLoss(opt.gan_mode).to(device)
criterionL1   = nn.L1Loss()

# ============================================================
# Classifier + Optimizer
# ============================================================

classifier = PanDermViTClassifier(opt.panderm_ckpt).to(device)

# ---- progressive unfreeze (initial) ----
for n, p in classifier.encoder.named_parameters():
    if "blocks.11" in n or "blocks.10" in n or "norm" in n:
        p.requires_grad = True
    else:
        p.requires_grad = False

for p in classifier.classifier.parameters():
    p.requires_grad = True

optimizer_cls = optim.AdamW(
    [
        {"params": classifier.classifier.parameters(), "lr": 1e-3},
        {"params": filter(lambda p: p.requires_grad, classifier.encoder.parameters()), "lr": 1e-5},
    ],
    weight_decay=1e-4
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer_cls, "min", patience=4)

# ============================================================
# Dynamic loss_lambda
# ============================================================

def loss_lambda(step, warmup=500, max_val=0.2):
    if step < warmup:
        return max_val * (step / warmup)
    return max_val


# ============================================================
# Fake confidence filter
# ============================================================

@torch.no_grad()
def fake_confidence_mask(logits, threshold=0.7):
    probs = torch.sigmoid(logits)
    conf = torch.abs(probs - 0.5) * 2.0
    return (conf > threshold).float()


# ============================================================
# Betty Problems
# ============================================================

class Generator(ImplicitProblem):
    def training_step(self, batch):
        real_mask = batch["mask_pix2pix"].to(device)
        real_img  = batch["image_pix2pix"].to(device)
        fake_img  = self.module(real_mask)
        pred = pix2pix.netD(torch.cat([real_mask, fake_img], 1))
        return criterionGAN(pred, True) + criterionL1(fake_img, real_img) * opt.lambda_L1


class ClassifierProblem(ImplicitProblem):
    def training_step(self, batch):
        step = self.engine.global_step

        # ---- real images ----
        img = batch["image"].to(device)
        lbl = batch["label"].to(device).view(-1,1)

        img = (img[:, :, 16:240, 16:240] - IMAGENET_MEAN) / IMAGENET_STD
        logits_real = self.module(img)
        loss_real = criterion_cls(logits_real, lbl)

        # ---- fake images ----
        masks = batch["mask"].cpu().numpy()
        fake_masks = []
        for i in range(len(masks)):
            m = (masks[i,0] * 255).astype(np.uint8)
            m = mask_aug(image=m)
            fake_masks.append((m > 25).astype(np.float32)[None])

        fake_mask = torch.tensor(np.stack(fake_masks), device=device)

        with torch.no_grad():
            fake_img = pix2pix.netG(fake_mask)
            fake_img = (fake_img + 1) / 2 if fake_img.min() < 0 else fake_img
            fake_img = fake_img.clamp(0,1)

        fb = (fake_img * 255).byte().cpu().permute(0,2,3,1).numpy()
        fb = torch.tensor(
            np.stack([np.asarray(photo_aug(Image.fromarray(x))) for x in fb]),
            device=device
        ).permute(0,3,1,2).float() / 255.0

        fb = (fb[:, :, 16:240, 16:240] - IMAGENET_MEAN) / IMAGENET_STD
        logits_fake = self.module(fb)

        conf_mask = fake_confidence_mask(logits_fake)
        loss_fake = (criterion_cls(logits_fake, lbl) * conf_mask).mean()

        lam = loss_lambda(step)
        return loss_real + lam * loss_fake


# ============================================================
# Engine
# ============================================================

class ProdEngine(Engine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.best_auc = -1

    @torch.no_grad()
    def validation(self):
        clf = self.unet.module.eval()
        y_true, y_prob = [], []

        for b in val_loader:
            img = (b["image"].to(device)[:, :, 16:240, 16:240] - IMAGENET_MEAN) / IMAGENET_STD
            lbl = b["label"].to(device).view(-1,1)
            logit = clf(img)
            y_prob.extend(torch.sigmoid(logit).cpu().numpy().ravel())
            y_true.extend(lbl.cpu().numpy().ravel())

        auc = roc_auc_score(y_true, y_prob)

        logging.info(f"[VAL] step={self.global_step} AUC={auc:.4f}")

        torch.save(clf.state_dict(), LATEST_CKPT)
        if auc > self.best_auc:
            self.best_auc = auc
            torch.save(clf.state_dict(), BEST_CKPT)
            logging.info(f"[BEST] New best AUC={auc:.4f}")


# ============================================================
# Wiring
# ============================================================

engine = ProdEngine(
    config=EngineConfig(
        train_iters=opt.n_epochs,
        valid_step=opt.display_freq * opt.unroll_steps,
        roll_back=True
    ),
    problems=[
        Generator("netG", pix2pix.netG, pix2pix.optimizer_G, train_loader, Config(type="darts"), device),
        ClassifierProblem("unet", classifier, optimizer_cls, train_loader, Config(type="darts"), device),
    ],
    dependencies={
        "l2u": {},
        "u2l": {}
    }
)

engine.run()
logging.info("Training complete.")
