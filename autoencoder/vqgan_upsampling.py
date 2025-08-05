"""Adapted from https://github.com/SongweiGe/TATS"""
# Copyright (c) Meta Platforms, Inc. All Rights Reserved

import gc
from omegaconf import OmegaConf
from torchsummary import summary
import wandb
import numpy as np
import math
import pytorch_lightning as pl

import torch
import torch.nn as nn
from torch.nn import SiLU
import torch.nn.functional as F
from torch.nn.functional import silu

from autoencoder.codebook import Codebook
from autoencoder.lpips import LPIPS
from autoencoder.utils import adopt_weight, shift_dim, crop_to_original, pad_to_multiple, hinge_d_loss, vanilla_d_loss


class VQGANUpsampling(pl.LightningModule):
    # This class implements a VQ-GAN with final upsampling layer to compute the loss at the original resolution.
    # Based on the config, it can be a VQ-VAE
    # It implements the model parallelism to distribute the model across multiple GPUs.
    # This enables to train the model with high-res images without running out of memory.

    def __init__(self, embedding_dim,
                 n_codes,
                 n_hiddens,
                 downsample,
                 image_channels,
                 norm_type,
                 padding_type,
                 num_groups,
                 no_random_restart,
                 restart_thres,
                 d,
                 h,
                 w,
                 gan_feat_weight,
                 disc_channels,
                 disc_layers,
                 disc_loss_type,
                 image_gan_weight,
                 video_gan_weight,
                 perceptual_weight,
                 l1_weight,
                 gradient_clip_val,
                 discriminator_iter_start,
                 lr,
                 base_lr, 
                 original_d, 
                 original_h, 
                 original_w, 
                 model_parallelism=False, 
                 ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.n_codes = n_codes
        self.downsample = downsample
        self.lr = lr
        self.base_lr = base_lr
        self.image_channels = image_channels
        self.padding_type = padding_type
        self.n_hiddens = n_hiddens
        self.norm_type = norm_type,
        self.num_groups = num_groups
        self.size = (original_d, original_h, original_w)
        self.model_parallelism = model_parallelism
        self.initialized = False
        self.perceptual_weight = perceptual_weight
        self.l1_weight = l1_weight
        self.automatic_optimization = False
        self.gradient_clip_val = gradient_clip_val
        self.discriminator_iter_start = discriminator_iter_start

        self.encoder = Encoder(n_hiddens, downsample, image_channels, norm_type, padding_type, num_groups)
        
        self.pre_vq_conv = SamePadConv3d(self.encoder.out_channels, embedding_dim, 1, padding_type=padding_type)
        
        self.codebook = Codebook(n_codes, embedding_dim, no_random_restart=no_random_restart, restart_thres=restart_thres)
        
        self.post_vq_conv = SamePadConv3d(embedding_dim, self.encoder.out_channels, 1)
        
        self.decoder = Decoder(n_hiddens, downsample, image_channels, norm_type, num_groups)

        # Final upsampling layer
        self.setup_up() 

        img_size = (d, h, w)
        _, self.padding_sizes = pad_to_multiple(torch.rand(img_size), downsample)
        print('Image and padding sizes: ', img_size, self.padding_sizes)

        if self.discriminator_iter_start >= 0:
            self.setup_adversarial_training(discriminator_iter_start, gan_feat_weight, image_gan_weight, video_gan_weight, disc_channels, disc_layers, disc_loss_type)

        self.perceptual_model = LPIPS().eval()
        
        # For ReduceLROnPlateau scheduler
        self.val_step_metric = []
               
        self.save_hyperparameters()

    def configure_model(self, force=False):
        # Setting up model parallelism. Pieces of the model will be moved to different GPUs indices.
        if self.initialized and not force:
            return
        else:
            self.initialized = True
            # Setup model parallelism 1
            if self.device.index is None:
                self.idx_0 = 'cpu'
            else:
                self.idx_0 = self.device.index
            
            self.idx_1 = self.idx_0
            self.idx_2 = self.idx_0
            self.idx_3 = self.idx_0
            self.idx_4 = self.idx_0
        
        if self.model_parallelism:
            self.idx_1 = self.idx_0 + 1
            self.codebook.to(self.idx_1)
            self.post_vq_conv.to(self.idx_1)
            self.decoder.final_block.to(self.idx_1)
            

    def set_model_parallelism(self):
        # Assigning indices for model parallelism
        if self.model_parallelism:
            self.idx_1 = self.idx_0 + 1
            self.idx_2 = self.idx_0 + 2
            self.idx_3 = self.idx_0 + 1
            self.idx_4 = self.idx_0 + 3
                
        print(f'Indices set to: {self.idx_0} - {self.idx_1} - {self.idx_2} - {self.idx_3} - {self.idx_4}')

    def setup_up(self):
        # As last layer I do a deterministic trilinear upsampling
        conv = SamePadConv3d(self.decoder.conv_last.conv.in_channels, self.image_channels, kernel_size=3)
        upsampling = nn.Upsample(size=self.size, mode='trilinear')

        self.decoder.conv_last = nn.Sequential(conv, upsampling)

    def setup_adversarial_training(self, discriminator_iter_start, gan_feat_weight, image_gan_weight, video_gan_weight, disc_channels, disc_layers, disc_loss_type):
        self.gan_feat_weight = gan_feat_weight
        self.image_gan_weight = image_gan_weight
        self.video_gan_weight = video_gan_weight

        self.image_discriminator = NLayerDiscriminator(
            self.image_channels, disc_channels, disc_layers, norm_layer=nn.BatchNorm2d)
        self.video_discriminator = NLayerDiscriminator3D(
            self.image_channels, disc_channels, disc_layers, norm_layer=nn.BatchNorm3d)

        if disc_loss_type == 'vanilla':
            self.disc_loss = vanilla_d_loss
        elif disc_loss_type == 'hinge':
            self.disc_loss = hinge_d_loss

    def encode(self, x, include_embeddings=False, quantize=True):
        x, _ = pad_to_multiple(x, self.downsample)

        h = self.pre_vq_conv(self.encoder(x))
        if quantize:
            vq_output = self.codebook(h)
            if include_embeddings:
                return vq_output['embeddings'], vq_output['encodings']
            else:
                return vq_output['encodings']
        return h
    
    def decode(self, latent, quantize=False):
        if quantize:
            vq_output = self.codebook(latent)
            latent = vq_output['encodings']
        h = F.embedding(latent, self.codebook.embeddings)
        h = self.post_vq_conv(shift_dim(h, -1, 1))
        h = self.decoder(h)
        
        return h

    def on_fit_start(self):
        # Setting indices for model parallelism
        self.set_model_parallelism()

        # Move model to the right device
        self.codebook.to(self.idx_1)
        self.post_vq_conv.to(self.idx_1)

        self.decoder.final_block.to(self.idx_1)
        block0 = self.decoder.conv_blocks[0]
        
        block0.to(self.idx_2)
        block1 = self.decoder.conv_blocks[1]
        block1.up.to(self.idx_2)
        block1.res1.norm1.to(self.idx_2)

        block1.res1.conv1.to(self.idx_3)
        block1.res1.norm2.to(self.idx_3)
        block1.res1.conv2.to(self.idx_3)

        block1.res2.to(self.idx_4)
        for i, block in enumerate(self.decoder.conv_blocks):
            if i not in (0,1):
                block.to(self.idx_0)
        self.decoder.conv_last.to(self.idx_0)


    def forward(self, x, x_original=None, name='train', batch_idx=0, dataloader_idx=0):
        if not self.initialized:
            self.configure_model()
        # Pad image so that it is divisible by downsampling scale
        x, _ = pad_to_multiple(x, self.downsample)

        B, C, T, H, W = x.shape

        losses = {}

        x = self.pre_vq_conv(self.encoder(x)).to(self.idx_1)

        vq_output = self.codebook(x)
        x = vq_output['embeddings']
        x = self.post_vq_conv(x)

        # Decoder is decomposed for model parallelism
        n_blocks = len(self.decoder.conv_blocks)
        
        x_recon = self.decoder.final_block(x).to(self.idx_2)
        
        x_recon = self.decoder.forward_block(0, x_recon)
        
        block = self.decoder.conv_blocks[1]
        x_recon = block.up(x_recon)
        # I have to decompose also res1 to reach best parallelism
        h = x_recon
        h = block.res1.norm1(h)
        h = silu(h).to(self.idx_3)
        h = block.res1.conv1(h)
        h = block.res1.norm2(h)
        h = silu(h)
        h = block.res1.conv2(h)

        if block.res1.in_channels != block.res1.out_channels:
            x_recon = block.res1.conv_shortcut(x_recon)

        x_recon = x_recon.to(self.idx_3)
        x_recon =  (x_recon+h).to(self.idx_4)
        # end res 1
        
        x_recon = block.res2(x_recon).to(self.idx_0)
        
        for i in range(n_blocks - 2):
            i = i + 2
            x_recon = self.decoder.forward_block(i, x_recon)
        
        x_recon = self.decoder.conv_last(x_recon)

        # For reconstruction inference there is no need to compute the loss
        if name=='test': 
            return x_recon
        
        # VQ-VAE losses
        losses[f'{name}/perplexity'] = vq_output['perplexity'].to(self.idx_0)
        losses[f'{name}/commitment_loss'] = vq_output['commitment_loss'].to(self.idx_0)

        losses[f'{name}/recon_loss'] = F.l1_loss(x_recon, x_original) * self.l1_weight

        # End of simple losses
        # Selects one random 2D image from each 3D Image
        frame_idx = torch.randint(0, x_recon.shape[2], [B]).to(self.device)
        frame_idx_selected = frame_idx.reshape(-1, 1, 1, 1, 1).repeat(1, C, 1, x_recon.shape[3], x_recon.shape[4])
        frames = torch.gather(x_original, 2, frame_idx_selected).squeeze(2)
        frames_recon = torch.gather(x_recon, 2, frame_idx_selected).squeeze(2)
        losses[f'{name}/perceptual_loss'] = self.perceptual_loss(frames, frames_recon)

        return x_recon, losses, (frames, frames_recon)
    
    def on_train_epoch_start(self):
        # Fix optimizer state. This is needed for resuming training with model parallelism
        if self.model_parallelism:
            print('Fixing optimizer state to have right device')
            opt, _ = self.optimizers()

            params = opt.optimizer.param_groups[0]['params']

            state = opt.optimizer.state

            for i, p in enumerate(params):
                if p in state:
                    for k, v in state[p].items():
                        if isinstance(v, torch.Tensor) and v.device != p.device:
                            state[p][k] = state[p][k].to(p.device)


    def training_step(self, batch, batch_idx):
        opt_ae, opt_disc = self.optimizers()
        
        x = batch['data']    
        x_original = batch['data_original']

        x_recon, losses, (frames, frames_recon) = self.forward(x, x_original, name='train', batch_idx=batch_idx)
        
        # Losses VQ-VAE
        loss_ae = losses['train/recon_loss'] + losses['train/commitment_loss'] + losses['train/perceptual_loss']
        
        # Generator loss
        if self.discriminator_iter_start >= 0:
            disc_factor = adopt_weight(self.global_step, threshold=self.discriminator_iter_start)
            if disc_factor > 0:
                pred_image_fake, pred_video_fake, losses[f'train/g_image_loss'], losses[f'train/g_video_loss'], losses[f'train/g_loss'] = self.dg_loss(x_recon, frames_recon, disc_factor)
                losses[f'train/image_gan_feat_loss'], losses[f'train/video_gan_feat_loss'], losses[f'train/gan_feat_loss'] = self.gan_feat_loss(x_original, frames, pred_image_fake, pred_video_fake, disc_factor)
                loss_ae += losses[f'train/g_loss'] + losses[f'train/gan_feat_loss']

        losses['train/loss_ae'] = loss_ae

        opt_ae.zero_grad()
        self.manual_backward(loss_ae)
        self.clip_gradients(opt_ae, self.gradient_clip_val)
        opt_ae.step()

        # Discriminator loss
        if self.discriminator_iter_start >= 0:
            disc_factor = adopt_weight(self.global_step, threshold=self.discriminator_iter_start)
            if disc_factor > 0:
                _, _, _, _, losses[f'train_d/d_image_loss'], losses[f'train_d/d_video_loss'], losses[f'train_d/discloss'] = self.dd_loss(x_original, x_recon, frames, frames_recon, disc_factor)

                opt_disc.zero_grad()
                self.manual_backward(losses[f'train_d/discloss'])
                self.clip_gradients(opt_disc, self.gradient_clip_val)
                opt_disc.step()
            
        self.log_dict(losses, prog_bar=True, on_step=True, on_epoch=False, rank_zero_only=True)

    def on_train_epoch_end(self):
        warmup_scheduler = self.lr_schedulers()[0]
        warmup_scheduler.step()

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        x = batch['data']
        x_original = batch['data_original']

        _, losses, frames = self.forward(x, x_original, name='val', batch_idx=batch_idx, dataloader_idx=dataloader_idx)
        
        loss_ae = losses['val/recon_loss'] + losses['val/commitment_loss'] + losses['val/perceptual_loss']
        losses['val/loss_ae'] = loss_ae
        self.val_step_metric.append(loss_ae)

        # Log image
        if batch_idx == 0:
            key = 'samples' if dataloader_idx == 0 else f'dl{dataloader_idx}_samples'
            self.logger.experiment.log({key: [wandb.Image(frames[0][0].detach().cpu(), caption='original'), wandb.Image(frames[1][0].detach().cpu().to(torch.float32), caption='recon')], 'trainer/global_step': self.global_step})

        self.log_dict(losses, prog_bar=True, sync_dist=True, add_dataloader_idx=False)

    def on_validation_epoch_end(self):
        metric = torch.mean(torch.tensor(self.val_step_metric))

        # plateau_scheduler = self.lr_schedulers()[1]
        # plateau_scheduler.step(metric)

        self.val_step_metric.clear()

    def test_step(self, batch, batch_idx):
        x = batch['data']
        x_recon = self.forward(x, name='test')
        return x_recon

    def configure_optimizers(self):
        print('Setting up optimizers')
        lr = self.lr
        opt_ae = torch.optim.Adam(list(self.encoder.parameters()) +
                                  list(self.decoder.parameters()) +
                                  list(self.pre_vq_conv.parameters()) +
                                  list(self.post_vq_conv.parameters()) +
                                  list(self.codebook.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        
        if self.discriminator_iter_start >= 0:
            opt_disc = torch.optim.Adam(list(self.image_discriminator.parameters()) +
                                        list(self.video_discriminator.parameters()),
                                        lr=lr, betas=(0.5, 0.9))
        else:
            dummy_param = torch.nn.Parameter(torch.zeros(1), requires_grad=True)
            opt_disc = torch.optim.Adam([dummy_param], lr=lr, betas=(0.5, 0.9))
        
        # compute start factor to begin with base_lr
        start_factor = self.base_lr/lr
        ae_scheduler = {'scheduler': torch.optim.lr_scheduler.LinearLR(opt_ae, start_factor=start_factor, total_iters=5), 'name': 'warmup-ae'}
        plateau_scheduler = {'scheduler': torch.optim.lr_scheduler.ReduceLROnPlateau(opt_ae, 'min', patience=20), 'name': 'plateau-ae'}
        
        return [opt_ae, opt_disc], [ae_scheduler, plateau_scheduler] 

    def perceptual_loss(self, frames, frames_recon):
        perceptual_loss = torch.zeros(1).to(self.device)
        if self.perceptual_weight > 0:
            perceptual_loss = self.perceptual_model(frames, frames_recon).mean() * self.perceptual_weight       
        
        return perceptual_loss

    def dg_loss(self, x_recon, frames_recon, disc_factor):
        logits_image_fake, pred_image_fake = self.image_discriminator(frames_recon)
        logits_video_fake, pred_video_fake = self.video_discriminator(x_recon)
        
        g_image_loss = -torch.mean(logits_image_fake).to(self.device)
        g_video_loss = -torch.mean(logits_video_fake).to(self.device)
        g_loss = self.image_gan_weight*g_image_loss + self.video_gan_weight*g_video_loss
        
        g_loss = disc_factor * g_loss

        return pred_image_fake, pred_video_fake, g_image_loss, g_video_loss, g_loss

    def gan_feat_loss(self, x, frames, pred_image_fake, pred_video_fake, disc_factor):
        image_gan_feat_loss = 0
        video_gan_feat_loss = 0
        feat_weights = 4.0 / (3 + 1)
        
        if self.image_gan_weight > 0:
            logits_image_real, pred_image_real = self.image_discriminator(frames)
            for i in range(len(pred_image_fake)-1):
                image_gan_feat_loss += feat_weights * \
                        F.l1_loss(pred_image_fake[i], pred_image_real[i].detach()) * (self.image_gan_weight > 0)
        
        if self.video_gan_weight > 0:
            logits_video_real, pred_video_real = self.video_discriminator(x)
            for i in range(len(pred_video_fake)-1):
                video_gan_feat_loss += feat_weights * \
                        F.l1_loss(pred_video_fake[i], pred_video_real[i].detach()) * (self.video_gan_weight > 0)
        
        gan_feat_loss = disc_factor * self.gan_feat_weight * \
                (image_gan_feat_loss + video_gan_feat_loss)
            
        return image_gan_feat_loss,video_gan_feat_loss,gan_feat_loss

    def dd_loss(self, x, x_recon, frames, frames_recon, disc_factor):
        logits_image_real, _ = self.image_discriminator(frames.detach())
        logits_video_real, _ = self.video_discriminator(x.detach())

        logits_image_fake, _ = self.image_discriminator(frames_recon.detach())
        logits_video_fake, _ = self.video_discriminator(x_recon.detach())

        d_image_loss = self.disc_loss(logits_image_real, logits_image_fake)
        d_video_loss = self.disc_loss(logits_video_real, logits_video_fake)
        
        discloss = disc_factor * \
                (self.image_gan_weight*d_image_loss +
                 self.video_gan_weight*d_video_loss)
             
        return logits_image_real.mean().detach(), logits_video_real.mean().detach(), logits_image_fake.mean().detach(), logits_video_fake.mean().detach(), d_image_loss, d_video_loss, discloss

    
    def denormalize_noise(self, noise):
        noise = (((noise + 1.0) / 2.0) * (self.codebook.embeddings.max() - self.codebook.embeddings.min())) + self.codebook.embeddings.min()

        return noise


def Normalize(in_channels, norm_type='group', num_groups=32):
    assert norm_type in ['group', 'batch']
    if norm_type == 'group':
        # TODO Changed num_groups from 32 to 8
        return torch.nn.GroupNorm(num_groups=num_groups, num_channels=in_channels, eps=1e-6, affine=True)
    elif norm_type == 'batch':
        return torch.nn.SyncBatchNorm(in_channels)


class Encoder(nn.Module):
    def __init__(self, n_hiddens, downsample, image_channel=3, norm_type='group', padding_type='replicate', num_groups=32):
        super().__init__()

        n_times_downsample = np.array([int(math.log2(d)) for d in downsample])
        self.conv_blocks = nn.ModuleList()
        max_ds = n_times_downsample.max()

        self.conv_first = SamePadConv3d(
            image_channel, n_hiddens, kernel_size=3, padding_type=padding_type)

        for i in range(max_ds):
            block = nn.Module()
            in_channels = n_hiddens * 2**i
            out_channels = n_hiddens * 2**(i+1)
            stride = tuple([2 if d > 0 else 1 for d in n_times_downsample])
            block.down = SamePadConv3d(
                in_channels, out_channels, 4, stride=stride, padding_type=padding_type)
            block.res = ResBlock(
                out_channels, out_channels, norm_type=norm_type, num_groups=num_groups)
            self.conv_blocks.append(block)
            n_times_downsample -= 1

        self.final_block = nn.Sequential(
            Normalize(out_channels, norm_type, num_groups=num_groups),
            SiLU()
        )

        self.out_channels = out_channels

    def forward(self, x):
        h = self.conv_first(x)
        for block in self.conv_blocks:
            h = block.down(h)
            h = block.res(h)
        h = self.final_block(h)
        return h


class Decoder(nn.Module):
    def __init__(self, n_hiddens, upsample, image_channel, norm_type='group', num_groups=32):
        super().__init__()

        n_times_upsample = np.array([int(math.log2(d)) for d in upsample])
        max_us = n_times_upsample.max()

        in_channels = n_hiddens*2**max_us
        self.final_block = nn.Sequential(
            Normalize(in_channels, norm_type, num_groups=num_groups),
            SiLU()
        )

        self.conv_blocks = nn.ModuleList()
        for i in range(max_us):
            block = nn.Module()
            in_channels = in_channels if i == 0 else n_hiddens*2**(max_us-i+1)
            out_channels = n_hiddens*2**(max_us-i)
            us = tuple([2 if d > 0 else 1 for d in n_times_upsample])
            block.up = SamePadConvTranspose3d(
                in_channels, out_channels, 4, stride=us)
            block.res1 = ResBlock(
                out_channels, out_channels, norm_type=norm_type, num_groups=num_groups)
            block.res2 = ResBlock(
                out_channels, out_channels, norm_type=norm_type, num_groups=num_groups)
            self.conv_blocks.append(block)
            n_times_upsample -= 1

        self.conv_last = SamePadConv3d(
            out_channels, image_channel, kernel_size=3)

    def forward(self, x):
        h = self.final_block(x)
        for i, block in enumerate(self.conv_blocks):
            h = block.up(h)
            h = block.res1(h)
            h = block.res2(h)
        h = self.conv_last(h)
        return h

    def forward_block(self, i, x):
        block = self.conv_blocks[i]
        x = block.up(x)
        x = block.res1(x)
        x = block.res2(x)
        return x

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels=None, conv_shortcut=False, dropout=0.0, norm_type='group', padding_type='replicate', num_groups=32):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = Normalize(in_channels, norm_type, num_groups=num_groups)
        self.conv1 = SamePadConv3d(
            in_channels, out_channels, kernel_size=3, padding_type=padding_type)
        self.dropout = torch.nn.Dropout(dropout)
        self.norm2 = Normalize(in_channels, norm_type, num_groups=num_groups)
        self.conv2 = SamePadConv3d(
            out_channels, out_channels, kernel_size=3, padding_type=padding_type)
        if self.in_channels != self.out_channels:
            self.conv_shortcut = SamePadConv3d(
                in_channels, out_channels, kernel_size=3, padding_type=padding_type)

    def forward(self, x):
        h = x
        h = self.norm1(h)
        h = silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = silu(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            x = self.conv_shortcut(x)

        return x+h


# Does not support dilation
class SamePadConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=True, padding_type='replicate'):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size,) * 3
        if isinstance(stride, int):
            stride = (stride,) * 3

        # assumes that the input shape is divisible by stride
        total_pad = tuple([k - s for k, s in zip(kernel_size, stride)])
        pad_input = []
        for p in total_pad[::-1]:  # reverse since F.pad starts from last dim
            pad_input.append((p // 2 + p % 2, p // 2))
        pad_input = sum(pad_input, tuple())
        self.pad_input = pad_input
        self.padding_type = padding_type

        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=0, bias=bias)

    def forward(self, x):
        return self.conv(F.pad(x, self.pad_input, mode=self.padding_type))


class SamePadConvTranspose3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=True, padding_type='replicate'):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size,) * 3
        if isinstance(stride, int):
            stride = (stride,) * 3

        total_pad = tuple([k - s for k, s in zip(kernel_size, stride)])
        pad_input = []
        for p in total_pad[::-1]:  # reverse since F.pad starts from last dim
            pad_input.append((p // 2 + p % 2, p // 2))
        pad_input = sum(pad_input, tuple())
        self.pad_input = pad_input
        self.padding_type = padding_type

        self.convt = nn.ConvTranspose3d(in_channels, out_channels, kernel_size,
                                        stride=stride, bias=bias,
                                        padding=tuple([k - 1 for k in kernel_size]))

    def forward(self, x):
        return self.convt(F.pad(x, self.pad_input, mode=self.padding_type))


class NLayerDiscriminator(nn.Module):
    def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.SyncBatchNorm, use_sigmoid=False, getIntermFeat=True):
        # def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.BatchNorm2d, use_sigmoid=False, getIntermFeat=True):
        super(NLayerDiscriminator, self).__init__()
        self.getIntermFeat = getIntermFeat
        self.n_layers = n_layers

        kw = 4
        padw = int(np.ceil((kw-1.0)/2))
        sequence = [[nn.Conv2d(input_nc, ndf, kernel_size=kw,
                               stride=2, padding=padw), nn.LeakyReLU(0.2, True)]]

        nf = ndf
        for n in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            sequence += [[
                nn.Conv2d(nf_prev, nf, kernel_size=kw, stride=2, padding=padw),
                norm_layer(nf), nn.LeakyReLU(0.2, True)
            ]]

        nf_prev = nf
        nf = min(nf * 2, 512)
        sequence += [[
            nn.Conv2d(nf_prev, nf, kernel_size=kw, stride=1, padding=padw),
            norm_layer(nf),
            nn.LeakyReLU(0.2, True)
        ]]

        sequence += [[nn.Conv2d(nf, 1, kernel_size=kw,
                                stride=1, padding=padw)]]

        if use_sigmoid:
            sequence += [[nn.Sigmoid()]]

        if getIntermFeat:
            for n in range(len(sequence)):
                setattr(self, 'model'+str(n), nn.Sequential(*sequence[n]))
        else:
            sequence_stream = []
            for n in range(len(sequence)):
                sequence_stream += sequence[n]
            self.model = nn.Sequential(*sequence_stream)

    def forward(self, input):
        if self.getIntermFeat:
            res = [input]
            for n in range(self.n_layers+2):
                model = getattr(self, 'model'+str(n))
                res.append(model(res[-1]))
            return res[-1], res[1:]
        else:
            return self.model(input), None


class NLayerDiscriminator3D(nn.Module):
    def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.SyncBatchNorm, use_sigmoid=False, getIntermFeat=True):
        super(NLayerDiscriminator3D, self).__init__()
        self.getIntermFeat = getIntermFeat
        self.n_layers = n_layers

        kw = 4
        padw = int(np.ceil((kw-1.0)/2))
        sequence = [[nn.Conv3d(input_nc, ndf, kernel_size=kw,
                               stride=2, padding=padw), nn.LeakyReLU(0.2, True)]]

        nf = ndf
        for n in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            sequence += [[
                nn.Conv3d(nf_prev, nf, kernel_size=kw, stride=2, padding=padw),
                norm_layer(nf), nn.LeakyReLU(0.2, True)
            ]]

        nf_prev = nf
        nf = min(nf * 2, 512)
        sequence += [[
            nn.Conv3d(nf_prev, nf, kernel_size=kw, stride=1, padding=padw),
            norm_layer(nf),
            nn.LeakyReLU(0.2, True)
        ]]

        sequence += [[nn.Conv3d(nf, 1, kernel_size=kw,
                                stride=1, padding=padw)]]

        if use_sigmoid:
            sequence += [[nn.Sigmoid()]]

        if getIntermFeat:
            for n in range(len(sequence)):
                setattr(self, 'model'+str(n), nn.Sequential(*sequence[n]))
        else:
            sequence_stream = []
            for n in range(len(sequence)):
                sequence_stream += sequence[n]
            self.model = nn.Sequential(*sequence_stream)

    def forward(self, input):
        if self.getIntermFeat:
            res = [input]
            for n in range(self.n_layers+2):
                model = getattr(self, 'model'+str(n))
                res.append(model(res[-1]))
            return res[-1], res[1:]
        else:
            return self.model(input), None


if __name__ == '__main__':
    print('start')
    # create cfg as I wish
    cfg_dict = {
        'model': {
            'lr': 1e-5,
            'base_lr': 1e-5,
            'downsample': [4,4,4],
            'embedding_dim': 8,
            'n_codes': 16384,
            'n_hiddens': 16,
            'norm_type': 'group',
            'padding_type': 'replicate',
            'num_groups': 16,
            'no_random_restart': False,
            'restart_thres': 1.0,
            'gan_feat_weight': 4.0,
            'disc_channels': 64,
            'disc_layers': 3,
            'disc_loss_type': 'hinge',
            'image_gan_weight': 1.0,
            'video_gan_weight': 1.0,
            'perceptual_weight': 4.0,
            'l1_weight': 4.0,
            'gradient_clip_val': 1.0,
            'discriminator_iter_start': 500000
        },
        'dataset': {
            'image_channels': 1,
            'd': 192,
            'h': 148,
            'w': 216,
        }
    }
    model = VQGANUpsampling(embedding_dim=8,
                            n_codes=16384,
                            n_hiddens=16,
                            downsample=[4,4,4],
                            image_channels=1,
                            norm_type='group',
                            padding_type='replicate',
                            num_groups=16,
                            no_random_restart=False,
                            restart_thres=1.0,
                            d=192,
                            h=148,
                            w=216,
                            gan_feat_weight=1.0,
                            disc_channels=64,
                            disc_layers=3,
                            disc_loss_type='hinge',
                            image_gan_weight=1.0,
                            video_gan_weight=1.0,
                            perceptual_weight=1.0,
                            l1_weight=1.0,
                            gradient_clip_val=1.0,
                            discriminator_iter_start=0,
                            lr=1e-5,
                            base_lr=1e-5, 
                            original_d=456, 
                            original_h=352, 
                            original_w=512, 
                            architecture='up', 
                            architecture_down='base',
                            model_parallelism=False,
                            simple_architecture=False,
                            noise_prob=0,)
    

    summary(model, [(1, 192, 148, 216), (1, 456, 352, 512)], device='cpu', depth=10)

    print('end')