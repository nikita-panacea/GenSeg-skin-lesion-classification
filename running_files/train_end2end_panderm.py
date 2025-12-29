#!/usr/bin/env python3
# ============================================================
# train_end2end_panderm.py
# PanDerm ViT + Pix2Pix + Betty
# STRICT GenSeg semantics (NO epochs)
# ============================================================

import os, sys, time, csv, logging
sys.path.append('.')

import wandb
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

import imgaug as ia
from imgaug import augmenters as iaa

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

from util.ISIC_loader import CarvanaDataset as BasicDataset
from options.train_options import TrainOptions
from util.config import get_config

from models_pix2pix import create_model, networks
from betty.engine import Engine
from betty.configs import Config, EngineConfig
from betty.problems import ImplicitProblem

from models_pix2pix.PanDerm.classification.models import get_encoder

# ------------------------------------------------------------
# PanDerm ViT Classifier
# ------------------------------------------------------------
class PanDermViTClassifier(nn.Module):
    def __init__(self, pretrained_checkpoint, embed_dim=768):
        super().__init__()
        dummy = type("", (), {})()
        dummy.pretrained_checkpoint = pretrained_checkpoint
        self.encoder, _ = get_encoder(dummy, model_name="PanDerm_Base_LP", which_img_norm="imagenet")
        if hasattr(self.encoder, "head"):
            self.encoder.head = nn.Identity()
        self.classifier = nn.Linear(embed_dim, 1)
        for p in self.encoder.parameters():
            p.requires_grad = True

    def forward(self, x):
        feats = self.encoder.forward_features(x, is_train=self.training)
        return self.classifier(feats).view(-1, 1)

# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
def is_head_param(n): return "classifier" in n.lower()

def compute_metrics(y_true, y_prob, thresh=0.5):
    y_pred = (y_prob >= thresh).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    spec = tn / (tn + fp + 1e-8)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    return acc, prec, rec, spec, auc

# ------------------------------------------------------------
# Parse options
# ------------------------------------------------------------
opt = TrainOptions().parse()
config = get_config(opt)

device = torch.device(f"cuda:{opt.cuda_index}" if torch.cuda.is_available() else "cpu")

save_path = os.path.join("./checkpoint_skin", f"panderm-{time.strftime('%Y%m%d-%H%M%S')}")
os.makedirs(save_path, exist_ok=True)

BEST_CLASSIFIER_PATH   = os.path.join(save_path, "best_classifier.pth")
LATEST_CLASSIFIER_PATH = os.path.join(save_path, "latest_classifier.pth")

# ------------------------------------------------------------
# Logging
# ------------------------------------------------------------
wandb.init(project="end2end-panderm", name=os.path.basename(save_path), mode="disabled")
logging.basicConfig(level=logging.INFO)

# ------------------------------------------------------------
# Pix2Pix
# ------------------------------------------------------------
def flexible_load_state_dict(net, ckpt_path, map_location="cpu"):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=map_location)
    state_dict = ckpt.get("state_dict", ckpt)

    def try_load(sd):
        try:
            net.load_state_dict(sd, strict=True)
            return True
        except RuntimeError:
            return False

    # 1) try raw
    if try_load(state_dict):
        return

    keys = list(state_dict.keys())
    is_dp = isinstance(net, torch.nn.DataParallel)

    # 2) add module. if model is DP
    if is_dp and not any(k.startswith("module.") for k in keys):
        sd = {f"module.{k}": v for k, v in state_dict.items()}
        if try_load(sd):
            return

    # 3) strip module. if checkpoint is DP
    if (not is_dp) and any(k.startswith("module.") for k in keys):
        sd = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        if try_load(sd):
            return

    # 4) strip first prefix (e.g. model.)
    sd = {".".join(k.split(".")[1:]): v for k, v in state_dict.items()}
    if try_load(sd):
        return

    raise RuntimeError(
        f"Could not load state_dict from {ckpt_path}. "
        f"Sample keys: {keys[:5]}, DP={is_dp}"
    )

map_location = device
model = create_model(opt)
model.setup(opt)
# -----------------------------
# Load pretrained Pix2Pix checkpoints (if provided)
# -----------------------------
map_location = device

if getattr(opt, 'load_G', None) and opt.load_G != 'False':
    try:
        flexible_load_state_dict(model.netG, opt.load_G, map_location=device)
        logging.info(f"Loaded netG from {opt.load_G}")
    except Exception as e:
        logging.warning(f"Failed to load netG: {e}")

if getattr(opt, 'load_D', None) and opt.load_D != 'False':
    try:
        flexible_load_state_dict(model.netD, opt.load_D, map_location=device)
        logging.info(f"Loaded netD from {opt.load_D}")
    except Exception as e:
        logging.warning(f"Failed to load netD: {e}")

if not getattr(opt, 'load_G', None) and not getattr(opt, 'load_D', None):
    logging.info("No pix2pix pretrained checkpoints provided; training G/D from scratch.")

model.netG.to(device)
model.netD.to(device)

# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------
dataset = BasicDataset(opt.dataroot + "/Images", opt.dataroot + "/Masks", scale=1.0)
indices = np.random.permutation(len(dataset))
n_train = int(0.9 * len(dataset))
train_set = Subset(dataset, indices[:n_train])
val_set = Subset(dataset, indices[n_train:])

train_loader = DataLoader(train_set, batch_size=opt.batch_size, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_set, batch_size=opt.batch_size, shuffle=False, num_workers=4, pin_memory=True)

# ------------------------------------------------------------
# Augmentations
# ------------------------------------------------------------
seq = iaa.Sequential([
    iaa.Fliplr(0.5),
    iaa.CropAndPad(percent=(0, 0.1)),
    iaa.Affine(scale={"x": (0.8, 1.2), "y": (0.8, 1.2)},),
    iaa.Affine(translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},),
    iaa.Affine(rotate=(-15, 15),),
    iaa.Affine(shear=(-8, 8),)
], random_order=True)

fake_trans = transforms.Compose([
    transforms.RandomEqualize(p=0.5),
    transforms.RandomPosterize(4, p=1.0),
    transforms.RandomAdjustSharpness(0.3, p=0.5),
    transforms.RandomAutocontrast(p=0.5),
    transforms.ColorJitter(saturation=0.5),
])

# ------------------------------------------------------------
# Normalization
# ------------------------------------------------------------
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)

# ------------------------------------------------------------
# Losses
# ------------------------------------------------------------
pos_weight = torch.tensor([16858 / 8473], device=device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
criterionGAN = networks.GANLoss(opt.gan_mode).to(device)
criterionL1 = nn.L1Loss()

# ------------------------------------------------------------
# Classifier
# ------------------------------------------------------------
classifier_net = PanDermViTClassifier(opt.panderm_ckpt).to(device)

# for n, p in classifier_net.named_parameters():
#     if not is_head_param(n):
#         p.register_hook(lambda g: torch.zeros_like(g))

# ------------------------------------------------------------
# Partial unfreeze of PanDerm ViT (top layers only)
# ------------------------------------------------------------
for name, param in classifier_net.encoder.named_parameters():
    # Unfreeze top transformer blocks + final norm
    if (
        "blocks.10" in name or
        "blocks.11" in name or
        "norm" in name
    ):
        param.requires_grad = True
    # else:
    #     param.requires_grad = False

# Classifier head is always trainable
for p in classifier_net.classifier.parameters():
    p.requires_grad = True


# optimizer_cls = optim.Adam(
#     [p for n, p in classifier_net.named_parameters() if is_head_param(n)],
#     lr=1e-3
# )
optimizer_cls = optim.AdamW(
    [
        {
            "params": classifier_net.classifier.parameters(),
            "lr": 1e-3,          # fast head learning
        },
        {
            "params": classifier_net.encoder.parameters(),
            "lr": 1e-5,          # safe ViT fine-tuning
        },
    ],
    weight_decay=1e-4
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer_cls, "min", patience=5)

# ------------------------------------------------------------
# Resume from checkpoint
# ------------------------------------------------------------
if getattr(opt, "resume_ckpt", None):
    ck = opt.resume_ckpt
    logging.info(f"Resuming from {ck}")
    classifier_net.load_state_dict(torch.load(os.path.join(ck, "latest_classifier.pth")))
    model.netG.load_state_dict(torch.load(os.path.join(ck, "latest_netG.pth")))
    model.netD.load_state_dict(torch.load(os.path.join(ck, "latest_netD.pth")))
    optimizer_cls.load_state_dict(torch.load(os.path.join(ck, "optimizer_cls.pth")))

# ------------------------------------------------------------
# Betty Problems
# ------------------------------------------------------------
class Generator(ImplicitProblem):
    def training_step(self, batch):
        real_mask = batch["mask_pix2pix"].to(device)
        real_img  = batch["image_pix2pix"].to(device)
        fake_img  = self.module(real_mask)
        pred = self.netD(torch.cat((real_mask, fake_img), 1))
        return criterionGAN(pred, True) + criterionL1(fake_img, real_img) * opt.lambda_L1

class Discriminator(ImplicitProblem):
    def training_step(self, batch):
        real_mask = batch["mask_pix2pix"].to(device)
        real_img  = batch["image_pix2pix"].to(device)
        fake_img  = self.netG(real_mask)
        fake = criterionGAN(self.module(torch.cat((real_mask, fake_img.detach()),1)), False)
        real = criterionGAN(self.module(torch.cat((real_mask, real_img),1)), True)
        return 0.5*(fake+real)

# class ClassifierProblem(ImplicitProblem):
#     def training_step(self, batch):
#         images = batch["image"].to(device, dtype=torch.float32)
#         labels = batch["label"].to(device, dtype=torch.float32).view(-1, 1)

#         # Center crop 256 → 224
#         images = images[:, :, 16:240, 16:240]
#         images = (images - IMAGENET_MEAN) / IMAGENET_STD

#         logits = self.module(images)
#         if logits.dim() == 1:
#             logits = logits.view(-1, 1)

#         loss = criterion(logits, labels)
#         return loss

class ClassifierProblem(ImplicitProblem):
    def training_step(self, batch):
        """
        Classifier training using:
        - REAL images
        - FAKE images generated from augmented masks (Pix2Pix)
        """

        # =====================================================
        # REAL IMAGES
        # =====================================================
        real_img = batch["image"].to(device, dtype=torch.float32)
        labels   = batch["label"].to(device, dtype=torch.float32).view(-1, 1)

        real_img = real_img[:, :, 16:240, 16:240]
        real_img = (real_img - IMAGENET_MEAN) / IMAGENET_STD

        logits_real = self.module(real_img)
        loss_real = criterion(logits_real, labels)

        # =====================================================
        # FAKE MASK AUGMENTATION (imgaug)
        # =====================================================
        true_masks = batch["mask"].cpu().numpy()   # [B,1,H,W]
        fake_masks = []

        for i in range(true_masks.shape[0]):
            m = (true_masks[i, 0] * 255).astype(np.uint8)
            m_aug = seq(image=m)
            m_aug = (m_aug > 25).astype(np.float32)  # binarize
            fake_masks.append(m_aug[None])

        fake_mask = torch.from_numpy(
            np.stack(fake_masks, axis=0)
        ).to(device)

        # =====================================================
        # GENERATE FAKE IMAGES (no grad to G)
        # =====================================================
        with torch.no_grad():
            fake_img = model.netG(fake_mask)

            # normalize generator output → [0,1]
            if fake_img.min() < 0:
                fake_img = (fake_img + 1) / 2
            fake_img = fake_img.clamp(0, 1)

        # photometric augmentation
        fb = (fake_img * 255).byte().cpu().permute(0,2,3,1).numpy()
        fb_aug = []
        for i in range(fb.shape[0]):
            img = Image.fromarray(fb[i])
            img = fake_trans(img)
            fb_aug.append(np.asarray(img))
        fake_img = torch.from_numpy(
            np.stack(fb_aug)
        ).permute(0,3,1,2).float().to(device) / 255.0

        # =====================================================
        # FAKE IMAGE → CLASSIFIER
        # =====================================================
        fake_img = fake_img[:, :, 16:240, 16:240]
        fake_img = (fake_img - IMAGENET_MEAN) / IMAGENET_STD

        logits_fake = self.module(fake_img)
        loss_fake = criterion(logits_fake, labels)

        # =====================================================
        # FINAL LOSS
        # =====================================================
        loss = loss_real + opt.loss_lambda * loss_fake
        return loss



class Arch(ImplicitProblem):
    def training_step(self, batch):
        images = batch["image"].to(device)
        labels = batch["label"].to(device).view(-1,1)
        images = (images[:,:,16:240,16:240] - IMAGENET_MEAN)/IMAGENET_STD
        return criterion(self.module(images), labels)

# ------------------------------------------------------------
# Engine
# ------------------------------------------------------------
class SSEngine(Engine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.best_auc = -float("inf")

    @torch.no_grad()
    def validation(self):
        clf = self.unet.module

        # ====================================================
        # TRAIN LOSS (no grad, full train loader)
        # ====================================================
        clf.train()   # enable train-time layers if any
        train_loss = 0.0
        n_train = 0

        for b in train_loader:
            img = (b["image"].to(device)[:, :, 16:240, 16:240] - IMAGENET_MEAN) / IMAGENET_STD
            lbl = b["label"].to(device).view(-1, 1)
            logit = clf(img)
            train_loss += criterion(logit, lbl).item() * img.size(0)
            n_train += img.size(0)

        train_loss /= max(1, n_train)

        # ====================================================
        # VALIDATION METRICS
        # ====================================================
        clf.eval()

        y_true, y_prob = [], []
        val_loss = 0.0

        for b in val_loader:
            img = (b["image"].to(device)[:, :, 16:240, 16:240] - IMAGENET_MEAN) / IMAGENET_STD
            lbl = b["label"].to(device).view(-1, 1)
            logit = clf(img)
            val_loss += criterion(logit, lbl).item() * img.size(0)
            y_prob.extend(torch.sigmoid(logit).cpu().numpy().ravel())
            y_true.extend(lbl.cpu().numpy().ravel())

        val_loss /= len(val_set)
        acc, prec, rec, spec, auc = compute_metrics(
            np.array(y_true), np.array(y_prob)
        )

        # ====================================================
        # LOGGING
        # ====================================================
        logging.info(
            f"[Validation] step={self.global_step} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"AUC={auc:.4f} Acc={acc:.4f} Rec={rec:.4f}"
        )

        wandb.log(dict(
            global_step=self.global_step,
            train_loss=train_loss,
            val_loss=val_loss,
            acc=acc,
            precision=prec,
            recall=rec,
            specificity=spec,
            auc=auc
        ))

        # ====================================================
        # CHECKPOINTS
        # ====================================================
        torch.save(clf.state_dict(), LATEST_CLASSIFIER_PATH)
        torch.save(model.netG.state_dict(), os.path.join(save_path, "latest_netG.pth"))
        torch.save(model.netD.state_dict(), os.path.join(save_path, "latest_netD.pth"))
        torch.save(optimizer_cls.state_dict(), os.path.join(save_path, "optimizer_cls.pth"))

        if auc > self.best_auc:
            self.best_auc = auc
            torch.save(clf.state_dict(), BEST_CLASSIFIER_PATH)
            logging.info(
                f"[BEST] New best classifier saved | AUC={auc:.4f} @ step={self.global_step}"
            )

        # ====================================================
        # SCHEDULER (ISIC-style)
        # ====================================================
        if self.global_step % len(train_set) == 0 and self.global_step:
            scheduler.step(val_loss)

        # ====================================================
        # PERIODIC G/D SNAPSHOTS
        # ====================================================
        if self.global_step % (10 * len(train_set)) == 0 and self.global_step:
            torch.save(
                model.netG.state_dict(),
                os.path.join(save_path, f"netG_step_{self.global_step}.pth")
            )
            torch.save(
                model.netD.state_dict(),
                os.path.join(save_path, f"netD_step_{self.global_step}.pth")
            )



# ------------------------------------------------------------
# Engine wiring
# ------------------------------------------------------------

inner_config = Config(type="darts", unroll_steps=opt.unroll_steps)
outer_config = Config(retain_graph=True)
engine_config = EngineConfig(
    train_iters=opt.n_epochs,
    valid_step=opt.display_freq * opt.unroll_steps,
    roll_back=True,
)

netG = Generator( 
    name='netG', 
    module=model.netG, 
    optimizer=model.optimizer_G, 
    train_data_loader=train_loader, 
    config=Config(type="darts", unroll_steps=opt.unroll_steps, fp16=False), 
    device=device, 
) 

netD = Discriminator( 
    name='netD', 
    module=model.netD, 
    optimizer=model.optimizer_D, 
    train_data_loader=train_loader, 
    config=Config(type="darts", unroll_steps=opt.unroll_steps, fp16=False), 
    device=device, 
)

unet = ClassifierProblem(
    name="unet",
    module=classifier_net,
    optimizer=optimizer_cls,
    train_data_loader=train_loader,
    config=Config(type="darts", unroll_steps=opt.unroll_steps, fp16=False),
    device=device,
)

optimizer_arch = torch.optim.Adam(
    networks.arch_parameters(), 
    lr=opt.arch_lr, betas=(0.5, 0.999), 
    weight_decay=1e-5
) 

arch = Arch( 
    name='arch', 
    module=classifier_net, 
    optimizer=optimizer_arch, 
    train_data_loader=val_loader, 
    config=Config(retain_graph=True, fp16=False), 
    device=device, 
)

problems = [netG, netD, unet] # arch
l2u = {netG: [unet]} # , unet: [arch]
u2l = {} # arch: [netG]
dependencies = {"l2u": l2u, "u2l": u2l}

engine = SSEngine(
    config=engine_config,
    problems=problems,
    dependencies=dependencies
)

engine.run()
logging.info("Training complete.")
