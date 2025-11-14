#!/usr/bin/env python3
# train_end2end_isic.py (fixed: avoid requires_grad=False freeze; zero-out backbone grads via hooks; 90/10 split; robust loader; Adam 2-phase fine-tune; WandB + CSV)
import os
import sys
sys.path.append('.')
import time
import shutil
import wandb
import logging
import imgaug as ia
import numpy as np
from PIL import Image
from imgaug import augmenters as iaa
import csv

import torch
import torchvision
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
from torch.autograd import Variable
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split, Subset

from util import util
from util.ISIC_loader import CarvanaDataset as BasicDataset
from util.dice_score import dice_loss
from util.config import get_config
from options.train_options import TrainOptions

from models_pix2pix import create_model
from models_pix2pix import networks
# kept for compatibility if segmentation path is used
from unet import UNet
from deeplab import *
from swin_unet.vision_transformer import SwinUnet as ViT_seg

from betty.engine import Engine
from betty.configs import Config, EngineConfig
from betty.problems import ImplicitProblem

from models_pix2pix.densenet_classifier import DenseNetClassifier
from sklearn.metrics import roc_auc_score

# ------------------------
# Utilities
# ------------------------
def jaccard_index(y_true, y_pred, smooth=1):
    if y_pred.dim() != 2:
        jac = 0.0
        for i in range(y_pred.size()[0]):
            intersection = torch.abs(y_true[i] * y_pred[i]).sum(dim=(-1, -2))
            sum_ = torch.sum(torch.abs(y_true[i]) + torch.abs(y_pred[i]), dim=(-1, -2))
            jac += (intersection + smooth) / (sum_ - intersection + smooth)
        jac = jac / y_pred.size()[0]
    else:
        intersection = torch.abs(y_true * y_pred).sum(dim=(-1, -2))
        sum_ = torch.sum(torch.abs(y_true) + torch.abs(y_pred), dim=(-1, -2))
        jac = (intersection + smooth) / (sum_ - intersection + smooth)
    return jac

def jaccard_index_loss(y_true, y_pred, smooth=1):
    return (1 - jaccard_index(y_true, y_pred)) * smooth

def evaluate_classifier(net, dataloader, device, amp=False, use_imagenet_norm=False):
    net.eval()
    loss_fn = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_samples = 0
    all_targets = []
    all_probs = []
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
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
            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)

            probs = torch.sigmoid(logits).view(-1).cpu().numpy()
            tgts = labels.view(-1).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_targets.extend(tgts.tolist())

    avg_loss = total_loss / max(1, total_samples)
    auc = float('nan')
    try:
        if len(np.unique(all_targets)) > 1:
            auc = roc_auc_score(all_targets, all_probs)
    except Exception:
        auc = float('nan')

    net.train()
    return avg_loss, auc

# ------------------------
# Parse options and setup
# ------------------------
opt = TrainOptions().parse()   # get training options
config = get_config(opt)

assert opt.cuda_index == int(opt.gpu_ids[0]), 'gpu types should be same'
device = torch.device('cuda:0' if opt.cuda_index == 0 else 'cuda:1')

save_path = './checkpoint_skin/'+'end2end-malignancy-{}-{}-{}'.format(str(opt.seg_model), str(opt.loss_lambda), time.strftime("%Y%m%d-%H%M%S"))
os.makedirs(save_path, exist_ok=True)
unet_save_path = os.path.join(save_path, str(opt.seg_model) + '.pkl')
best_classifier_path = os.path.join(save_path, 'best_classifier.pth')
latest_classifier_path = os.path.join(save_path, 'latest_classifier.pth')
metrics_csv_path = os.path.join(save_path, 'metrics.csv')

##### Initialize logging and WandB #####
logger = wandb.init(project='end2end-class-malignancy', name=str(opt.seg_model)+"-"+str(opt.loss_lambda), resume='allow', anonymous='must', mode='disabled')
logger.config.update(vars(opt))
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

##### create models: pix2pix, (classifier) #####
model = create_model(opt)      # create a pix2pix model given opt.model and other options
model.setup(opt)               # regular setup: load and print networks; create schedulers

# -----------------------------
# Robust pix2pix checkpoint loader
# -----------------------------
def _flexible_load_state_dict(net, path, map_location):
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

    # try as-is
    if try_load(sd):
        return

    is_dp = isinstance(net, torch.nn.DataParallel)
    keys = list(sd.keys())

    # add module. prefix if net is DataParallel
    if is_dp and not any(k.startswith('module.') for k in keys):
        sd_add = {'module.' + k: v for k, v in sd.items()}
        if try_load(sd_add):
            return

    # strip module. prefix if present and net is not DataParallel
    if (not is_dp) and any(k.startswith('module.') for k in keys):
        sd_strip = {k.replace('module.', ''): v for k, v in sd.items()}
        if try_load(sd_strip):
            return

    # add module. prefix before 'model.' if necessary
    if is_dp and any(k.startswith('model.') for k in keys) and not any(k.startswith('module.model.') for k in keys):
        sd_add2 = {'module.' + k: v for k, v in sd.items()}
        if try_load(sd_add2):
            return

    # try removing first prefix token
    if any('.' in k for k in keys):
        sd_strip_first = {'.'.join(k.split('.')[1:]): v for k, v in sd.items()}
        if try_load(sd_strip_first):
            return

    sample_loaded = keys[:10]
    raise RuntimeError(f'Could not load state_dict from {path}. Sample keys: {sample_loaded}. Net is DataParallel={is_dp}.')

map_location = device

# Support CLI flags --load_D and --load_G (robust)
if getattr(opt, 'load_D', None) and getattr(opt, 'load_G', None) and opt.load_D != 'False' and opt.load_G != 'False':
    try:
        model.load_model(opt.load_D, opt.load_G)
        logging.info('Loaded pix2pix discriminator and generator via model.load_model()')
    except Exception as e:
        logging.warning(f'model.load_model failed ({e}), trying robust state_dict loading fallback.')
        if os.path.exists(opt.load_D):
            _flexible_load_state_dict(model.netD, opt.load_D, map_location)
            logging.info('Loaded netD via flexible loader from %s' % opt.load_D)
        if os.path.exists(opt.load_G):
            _flexible_load_state_dict(model.netG, opt.load_G, map_location)
            logging.info('Loaded netG via flexible loader from %s' % opt.load_G)
elif getattr(opt, 'load_G', None) and opt.load_G != 'False':
    try:
        if hasattr(model, 'load_model'):
            model.load_model('', opt.load_G)
            logging.info('Loaded pix2pix generator via model.load_model() (D not provided)')
        else:
            _flexible_load_state_dict(model.netG, opt.load_G, map_location)
            logging.info('Loaded netG via flexible loader from %s' % opt.load_G)
    except Exception as e:
        logging.warning('Failed to load generator checkpoint: %s' % e)
else:
    logging.info('No pix2pix CLI checkpoint provided. Continue with initialized pix2pix.')

# ensure pix2pix nets on device
try:
    model.netG.to(device)
    model.netD.to(device)
except Exception:
    pass

# ---------------------
# Data (90% train / 10% val). The dataset is entirely for training & validation; tests are external.
# ---------------------
dataset = BasicDataset(opt.dataroot + '/Images', opt.dataroot + '/Masks', 1.0, '')
n_total = len(dataset)
if n_total <= 0:
    raise RuntimeError(f'No data found in dataset path {opt.dataroot}. Found length {n_total}.')

# 90/10 split
n_train = int(0.90 * n_total)
n_val = n_total - n_train

indices = list(range(n_total))
np.random.shuffle(indices)
train_set = Subset(dataset, indices[:n_train])
val_set   = Subset(dataset, indices[n_train:n_train + n_val])

loader_args = dict(batch_size=opt.batch_size, num_workers=4, pin_memory=True)
train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_args)
val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_args)

logging.info('Loading labels from %s' % os.path.join(opt.dataroot, 'ground_truth.csv'))
logging.info('Creating dataset with %d examples' % n_total)
logging.info('The number of training images = %d' % n_train)
logging.info('The number of validate images = %d' % n_val)
logging.info('The number of overall training images = %d' % len(train_set))

# Image augmenters (same as before)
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

# Training hyperparams and bookkeeping
train_iters = opt.n_epochs
total_iters = 0.0
val_best_score = float('inf')  # lower is better (val loss)
criterion = nn.CrossEntropyLoss() if opt.classes > 1 else nn.BCEWithLogitsLoss()
criterionGAN = networks.GANLoss(opt.gan_mode).to(device)
criterionL1 = torch.nn.L1Loss()

# -----------------------------
# Classifier creation and optimizer (Adam + two-phase fine-tune)
# -----------------------------
densenet_pretrained = getattr(opt, 'densenet_pretrained', True)
freeze_backbone_epochs = getattr(opt, 'freeze_backbone_epochs', 2)
head_lr = getattr(opt, 'head_lr', 1e-3)
base_lr = getattr(opt, 'base_lr', 1e-5)

logging.info(f'DenseNet pretrained: {densenet_pretrained}, freeze_backbone_epochs: {freeze_backbone_epochs}, head_lr: {head_lr}, base_lr: {base_lr}')

classifier_net = DenseNetClassifier(pretrained=densenet_pretrained, in_channels=3, num_classes=1)
classifier_net = classifier_net.to(device)

def is_head_param(name):
    head_keywords = ['classifier', 'fc', 'head', 'linear']
    return any(k in name.lower() for k in head_keywords)

# IMPORTANT: keep requires_grad=True for all params to satisfy engine's retain_grad expectations
for n, p in classifier_net.named_parameters():
    p.requires_grad = True

# We'll implement freeze by:
# - registering gradient hooks on backbone params that zero their gradients during the freeze phase
# - placing only head params in the optimizer for initial phase
backbone_hook_handles = {}  # name -> handle
backbone_unfrozen = False

if densenet_pretrained and freeze_backbone_epochs > 0:
    # register hooks that zero-out backbone grads while freeze is active
    for n, p in classifier_net.named_parameters():
        if not is_head_param(n):
            # use default arg to bind the current name correctly in loop
            handle = p.register_hook(lambda grad, name=n: torch.zeros_like(grad))
            backbone_hook_handles[n] = handle

    # optimizer contains only head params initially
    head_params = [p for n, p in classifier_net.named_parameters() if is_head_param(n)]
    if len(head_params) == 0:
        logging.warning('No head params detected by is_head_param — defaulting to full model optimizer')
        optimizer_unet = optim.Adam(classifier_net.parameters(), lr=base_lr)
    else:
        optimizer_unet = optim.Adam(head_params, lr=head_lr)
else:
    optimizer_unet = optim.Adam(classifier_net.parameters(), lr=base_lr)

scheduler_unet = optim.lr_scheduler.ReduceLROnPlateau(optimizer_unet, 'min', patience=5)
grad_scaler = torch.cuda.amp.GradScaler(enabled=opt.amp)

use_imagenet_norm = densenet_pretrained
if use_imagenet_norm:
    imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    imagenet_std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
else:
    imagenet_mean = None
    imagenet_std = None

train_loss_accum = 0.0
train_samples_accum = 0

# -----------------------------
# Generator, Discriminator, Classifier Problems
# -----------------------------
class Generator(ImplicitProblem):
    def training_step(self, batch):
        real_mask = batch['mask_pix2pix'].type(torch.cuda.FloatTensor).to(device)
        real_image = batch['image_pix2pix'].type(torch.cuda.FloatTensor).to(device)
        fake_image = self.module(real_mask)

        fake_mask_image = torch.cat((real_mask, fake_image), 1)
        pred_fake = self.netD(fake_mask_image)
        loss_G_GAN = criterionGAN(pred_fake, True)
        loss_G_L1 = criterionL1(fake_image, real_image) * opt.lambda_L1
        loss_G = loss_G_GAN + loss_G_L1
        return loss_G

class Discriminator(ImplicitProblem):
    def training_step(self, batch):
        real_mask = batch['mask_pix2pix'].type(torch.cuda.FloatTensor).to(device)
        real_image = batch['image_pix2pix'].type(torch.cuda.FloatTensor).to(device)
        fake_image = self.netG(real_mask)

        fake_mask_image = torch.cat((real_mask, fake_image), 1)
        pred_fake = self.module(fake_mask_image.detach())
        loss_D_fake = criterionGAN(pred_fake, False)
        real_mask_image = torch.cat((real_mask, real_image), 1)
        pred_real = self.module(real_mask_image)
        loss_D_real = criterionGAN(pred_real, True)
        loss_D = (loss_D_fake + loss_D_real) * 0.5
        return loss_D

show_index = 0
class ClassifierProblem(ImplicitProblem):
    def training_step(self, batch):
        global train_loss_accum, train_samples_accum
        images = batch['image'].to(device=device, dtype=torch.float32)
        labels = batch['label'].to(device=device, dtype=torch.float32).view(images.size(0), 1)

        images_for_net = images
        if use_imagenet_norm:
            images_for_net = (images - imagenet_mean) / imagenet_std

        logits_real = self.module(images_for_net)
        if logits_real.dim() == 1:
            logits_real = logits_real.view(-1, 1)
        loss_real = criterion(logits_real, labels)

        # prepare masks for generator (CPU augment)
        true_masks = batch['mask'].to(device='cpu', dtype=torch.float32)
        batch_b = true_masks.shape[0]
        fake_mask_list = []
        for i in range(batch_b):
            m = (true_masks[i].squeeze(0).numpy() * 255.0).astype(np.uint8)
            aug_m = seq(image=m)
            if aug_m.ndim == 3:
                aug_m = aug_m[..., 0]
            aug_m = np.expand_dims(aug_m.astype(np.float32) / 255.0, axis=0)
            fake_mask_list.append(aug_m)
        fake_mask_np = np.stack(fake_mask_list, axis=0)
        fake_mask = torch.from_numpy(fake_mask_np).to(device=device, dtype=torch.float32)
        zero = torch.zeros_like(fake_mask)
        one = torch.ones_like(fake_mask)
        fake_mask = torch.where(fake_mask > 0.1, one, zero)

        with torch.no_grad():
            fake_image = model.netG(fake_mask)
            fake_min = fake_image.min().item()
            fake_max = fake_image.max().item()
            if fake_min < -0.1 and fake_max <= 1.0:
                fake_image = (fake_image + 1.0) / 2.0
            elif not (0.0 <= fake_min and fake_max <= 1.0):
                fake_image = (fake_image - fake_image.min()) / (fake_image.max() - fake_image.min() + 1e-8)
            fake_image = fake_image.clamp(0.0, 1.0)

            # robust transform for fake image
            try:
                fb = (fake_image * 255.0).add_(0.5).clamp_(0, 255).to(torch.uint8)
                fb_np = fb.cpu().permute(0, 2, 3, 1).numpy()
                aug_list = []
                for i_img in range(fb_np.shape[0]):
                    pil = Image.fromarray(fb_np[i_img])
                    pil = fake_trans(pil)
                    arr = np.asarray(pil)
                    if arr.ndim == 2:
                        arr = np.stack([arr, arr, arr], axis=-1)
                    aug_list.append(arr)
                fb_aug = np.stack(aug_list, axis=0).astype(np.uint8)
                fb_aug = torch.from_numpy(fb_aug).permute(0, 3, 1, 2).float().to(device) / 255.0
                fake_image = fb_aug
            except Exception:
                pass

        fake_for_net = fake_image
        if use_imagenet_norm:
            fake_for_net = (fake_image - imagenet_mean) / imagenet_std

        logits_fake = self.module(fake_for_net)
        if logits_fake.dim() == 1:
            logits_fake = logits_fake.view(-1, 1)
        loss_fake = criterion(logits_fake, labels)

        classifier_loss = loss_real + opt.loss_lambda * loss_fake

        bs = images.size(0)
        train_loss_accum += classifier_loss.detach().cpu().item() * bs
        train_samples_accum += bs

        global show_index
        show_index += 1
        if show_index % max(1, int(len(train_set)/10)) == 0:
            ims_dict = {}
            try:
                show_image = images[0].mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu').numpy()
                ims_dict['show_image'] = wandb.Image(show_image)
            except Exception:
                pass
            try:
                show_fake_image = fake_image[0].mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu').detach().numpy()
                ims_dict['show_fake_image'] = wandb.Image(show_fake_image)
            except Exception:
                pass
            if ims_dict:
                logger.log(ims_dict)
            show_index = 0

        return classifier_loss

class Arch(ImplicitProblem):
    def training_step(self, batch):
        image_valid = batch['image'].type(torch.cuda.FloatTensor).to(device)
        label_valid = batch['label'].type(torch.cuda.FloatTensor).to(device).view(image_valid.size(0), 1)

        if use_imagenet_norm:
            image_valid = (image_valid - imagenet_mean) / imagenet_std

        # Check: if all params for the module do not require grad (very unlikely now), return a synthetic loss
        any_requires = any(p.requires_grad for p in self.module.parameters())
        if not any_requires:
            # return a small leaf tensor requiring grad to allow engine/backward to run safely
            return torch.tensor(0.0, device=device, requires_grad=True)

        pred = self.module(image_valid)
        if pred.dim() == 1:
            pred = pred.view(-1, 1)
        loss_arch = criterion(pred, label_valid)
        return loss_arch

class SSEngine(Engine):
    @torch.no_grad()
    def validation(self):
        global val_best_score, train_loss_accum, train_samples_accum, backbone_unfrozen, optimizer_unet, scheduler_unet, backbone_hook_handles

        val_loss, val_auc = evaluate_classifier(self.unet.module, val_loader, device, amp=opt.amp, use_imagenet_norm=use_imagenet_norm)

        message = 'Performance of classifier: '
        message += '%s: %.5f ' % ('val_loss', val_loss)
        message += '%s: %.5f ' % ('val_auc', val_auc if not np.isnan(val_auc) else -1.0)
        logging.info(message)
        wandb.log({'val_loss': val_loss, 'val_auc': val_auc if not np.isnan(val_auc) else -1.0})

        # End-of-epoch condition: run once per epoch (engine.global_step increments by batches)
        if self.global_step % max(1, len(train_set)) == 0 and self.global_step:
            avg_train_loss = train_loss_accum / max(1, train_samples_accum)
            logging.info(f'End of epoch train avg loss: {avg_train_loss:.6f}')
            wandb.log({'train_loss': avg_train_loss})

            # Append to CSV
            file_exists = os.path.exists(metrics_csv_path)
            with open(metrics_csv_path, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                if not file_exists:
                    writer.writerow(['epoch', 'train_loss', 'val_loss', 'val_auc', 'global_step', 'timestamp'])
                epoch_idx = (self.global_step // max(1, len(train_set)))
                writer.writerow([epoch_idx, f'{avg_train_loss:.6f}', f'{val_loss:.6f}', f'{val_auc}', self.global_step, time.strftime("%Y%m%d-%H%M%S")])

            # reset accumulators
            train_loss_accum = 0.0
            train_samples_accum = 0

            # handle unfreeze backbone after configured epochs
            epoch_idx = (self.global_step // max(1, len(train_set)))
            if (not backbone_unfrozen) and densenet_pretrained and freeze_backbone_epochs > 0 and (epoch_idx >= freeze_backbone_epochs):
                logging.info(f'Unfreezing DenseNet backbone at epoch {epoch_idx}')
                # Remove gradient-zeroing hooks on backbone params
                for n, handle in list(backbone_hook_handles.items()):
                    try:
                        handle.remove()
                    except Exception:
                        pass
                backbone_hook_handles.clear()

                # Rebuild optimizer to include backbone params at base_lr and head params at head_lr
                backbone_params = [p for n, p in classifier_net.named_parameters() if not is_head_param(n)]
                head_params = [p for n, p in classifier_net.named_parameters() if is_head_param(n)]
                backbone_params = [p for p in backbone_params if p is not None]
                head_params = [p for p in head_params if p is not None]
                param_groups = []
                if backbone_params:
                    param_groups.append({'params': backbone_params, 'lr': base_lr})
                if head_params:
                    param_groups.append({'params': head_params, 'lr': head_lr})
                # Note: optimizer_unet and scheduler_unet are globals; reassign them
                optimizer_unet = optim.Adam(param_groups)
                scheduler_unet = optim.lr_scheduler.ReduceLROnPlateau(optimizer_unet, 'min', patience=5)
                backbone_unfrozen = True

        # Save best model by validation loss (lower is better)
        if val_loss < val_best_score or val_best_score == float('inf'):
            val_best_score = val_loss
            try:
                state_to_save = self.unet.module.state_dict() if isinstance(self.unet.module, torch.nn.DataParallel) else self.unet.module.state_dict()
            except Exception:
                state_to_save = self.unet.module.state_dict()
            torch.save(state_to_save, best_classifier_path)
            logging.info(f'New best classifier saved at {best_classifier_path} (val_loss={val_best_score:.5f})')

        # Save latest classifier checkpoint always at validation time
        try:
            state_latest = self.unet.module.state_dict() if isinstance(self.unet.module, torch.nn.DataParallel) else self.unet.module.state_dict()
            torch.save(state_latest, latest_classifier_path)
        except Exception:
            pass

        # step scheduler using validation loss (minimize) once per epoch
        if self.global_step % max(1, len(train_set)) == 0 and self.global_step:
            try:
                scheduler_unet.step(val_loss)
            except Exception:
                pass

# Build engine problems and dependencies
outer_config = Config(retain_graph=True)
inner_config = Config(type="darts", unroll_steps=opt.unroll_steps)
engine_config = EngineConfig(
    valid_step=opt.display_freq * opt.unroll_steps,
    train_iters=train_iters,
    roll_back=True,
)

netG = Generator(
    name='netG',
    module=model.netG,
    optimizer=model.optimizer_G,
    train_data_loader=train_loader,
    config=inner_config,
    device=device,
)

netD = Discriminator(
    name='netD',
    module=model.netD,
    optimizer=model.optimizer_D,
    train_data_loader=train_loader,
    config=inner_config,
    device=device,
)

unet = ClassifierProblem(
    name='unet',
    module=classifier_net,
    optimizer=optimizer_unet,
    train_data_loader=train_loader,
    config=inner_config,
    device=device,
)

optimizer_arch = torch.optim.Adam(networks.arch_parameters(), lr=opt.arch_lr, betas=(0.5, 0.999), weight_decay=1e-5)
arch = Arch(
    name='arch',
    module=classifier_net,
    optimizer=optimizer_arch,
    train_data_loader=val_loader,
    config=outer_config,
    device=device,
)

problems = [netG, netD, unet, arch]
l2u = {netG: [unet], unet: [arch]}
u2l = {arch: [netG]}
dependencies = {"l2u": l2u, "u2l": u2l}

engine = SSEngine(config=engine_config, problems=problems, dependencies=dependencies)
engine.run()

# Save final classifier
try:
    final_state = unet.module.state_dict() if isinstance(unet.module, torch.nn.DataParallel) else unet.module.state_dict()
    torch.save(final_state, os.path.join(save_path, 'classifier_final.pth'))
    logging.info(f'Final classifier saved to {os.path.join(save_path, "classifier_final.pth")}')
except Exception:
    logging.warning('Could not save final classifier state_dict cleanly.')

# Save pix2pix final nets if available
try:
    model.save_networks('final')
except Exception:
    pass
