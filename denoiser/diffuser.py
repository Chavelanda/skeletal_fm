import gc
from typing import Optional, Union, Tuple, List
import numpy as np
import inspect
from einops import rearrange
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel

import pytorch_lightning as pl

from diffusers import DDPMScheduler, FlowMatchEulerDiscreteScheduler

from autoencoder.vqgan_upsampling import VQGANUpsampling
from denoiser import Unet3D

def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(
        ((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.9999)

loss_dict = {
    'l1': F.l1_loss,
    'l2': F.mse_loss,
    'smooth_l1': F.smooth_l1_loss
}

# The structure is the following:
# scheduler_name: (scheduler_class, scheduler_params, forward_func, forward_args, ground_truth)
# The ground truth is a function of (sample, noise, model_output, timesteps)
scheduler_dict = {
    'ddpm': (DDPMScheduler, 
             {'trained_betas': None, # to handle later because it depends on training_timesteps
            'prediction_type': 'epsilon',
            'variance_type': 'fixed_small_log',},
            lambda scheduler, **kwargs: scheduler.add_noise(**kwargs),
            ('original_samples', 'noise', 'timesteps'),
            lambda sample, noisy_sample, noise, timesteps: noise),
    'fm': (FlowMatchEulerDiscreteScheduler, 
           {},
           lambda scheduler, sample, noise, timestep: scheduler.scale_noise(sample=sample, noise=noise, timestep=timestep),
           ('sample', 'noise', 'timestep'),
           lambda sample, noisy_sample, noise, timesteps: noise - sample),
}

def setup_unet(in_channels, sample_d, sample_h, sample_w, dim, dim_mults, attn_heads, attn_dim_head, use_class_cond, cond_dim, init_kernel_size, use_sparse_linear_attn, resnet_groups, **kwargs):
    return Unet3D(in_channels=in_channels, sample_d=sample_d, sample_h=sample_h, sample_w=sample_w, dim=dim, dim_mults=dim_mults, attn_heads=attn_heads, attn_dim_head=attn_dim_head, use_class_cond=use_class_cond, cond_dim=cond_dim, init_kernel_size=init_kernel_size, use_sparse_linear_attn=use_sparse_linear_attn, resnet_groups=resnet_groups)

# Dict containing setupfunc, forward func and forward with cfg func
backbone_dict = {
    'unet': (setup_unet, 
             lambda den, x, t, y, p: den(x=x, time=t, cond=y, null_cond_prob=p),
             lambda den, x, t, y, cond_scale: den.forward_with_cond_scale(x, t, cond=y, cond_scale=cond_scale)),
}


class Diffuser(pl.LightningModule):
    def __init__(self, 
                autoencoder_ckpt,
                backbone='unet',
                in_channels=1,
                sample_d=64,
                sample_h=64,
                sample_w=64,
                dim=32,
                dim_mults=(1,2,4,8),
                attn_heads=8,
                attn_dim_head=32,
                use_class_cond=False,
                cond_dim=None,
                init_kernel_size=7,
                use_sparse_linear_attn=True,
                resnet_groups=8,
                null_cond_prob=0.1,
                ema_decay=0.995,
                update_ema_every_n_steps=1,
                loss='l2', 
                lr=1e-4,
                results_folder=None,
                scheduler_name='fm',
                training_timesteps=300,
                normalize_with_codebook_range=True,
                mu=0.0,
                std=1.0,
                **scheduler_kwargs):
        super().__init__()
        self.autoencoder = VQGANUpsampling.load_from_checkpoint(autoencoder_ckpt, map_location=self.device, strict=False)
        self.autoencoder.eval()
        self.autoencoder.freeze()

        self.in_channels = in_channels
        self.sample_d = sample_d
        self.sample_h = sample_h
        self.sample_w = sample_w

        self.mu = mu
        self.std = std
        if normalize_with_codebook_range:
            self.normalize_fn = self.normalize_cb_range
            self.denormalize_fn = self.denormalize_cb_range
        else:
            self.normalize_fn = self.normalize_mu_std
            self.denormalize_fn = self.denormalize_mu_std

        self.backbone = backbone
        self.denoiser = backbone_dict[self.backbone][0](in_channels=in_channels, sample_d=sample_d, sample_h=sample_h, sample_w=sample_w, dim=dim, dim_mults=dim_mults, attn_heads=attn_heads, attn_dim_head=attn_dim_head, use_class_cond=use_class_cond, cond_dim=cond_dim, init_kernel_size=init_kernel_size, use_sparse_linear_attn=use_sparse_linear_attn, resnet_groups=resnet_groups, null_cond_prob=null_cond_prob,)
        self.denoiser_forward = backbone_dict[self.backbone][1]
        self.denoiser_forward_cfg = backbone_dict[self.backbone][2]

        self.scheduler_name = scheduler_name

        self.training_timesteps = training_timesteps

        noise_scheduler_class = scheduler_dict[scheduler_name][0]
        scheduler_params = scheduler_dict[scheduler_name][1]

        # Handle ddpm trained_betas
        if 'trained_betas' in scheduler_params:
            scheduler_params['trained_betas'] = cosine_beta_schedule(self.training_timesteps).detach().cpu().numpy()

        for key, value in scheduler_kwargs.items():
            scheduler_params[key] = value

        self.noise_scheduler = noise_scheduler_class(num_train_timesteps=training_timesteps, 
                                                     **scheduler_params)
       
        self.ema_model = AveragedModel(self.denoiser, 
                                       multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(ema_decay),
                                       use_buffers=True,
                                       )
        self.ema_decay = ema_decay
        self.update_ema_every_n_steps = update_ema_every_n_steps

        self.use_class_cond = use_class_cond
        self.null_cond_prob = null_cond_prob
        self.cond_dim = cond_dim
        
        assert loss in ['l1', 'l2', 'smooth_l1'], f'Loss must be either l1, l2 or smooth_l1, got {loss}'
        self.loss = loss_dict[loss]
        print(f'Training with {loss}')
        
        self.lr = lr

        self.results_folder = results_folder

        self.save_hyperparameters()

    def forward(self, x, cond=None, use_ema=False, timesteps=None):
        # encode the image
        x = self.autoencoder.encode(x, quantize=False, include_embeddings=True)

        # normalize the image
        x = self.normalize_fn(x)

        # sample the noise
        noise = torch.randn_like(x)

        # sample a random timestep for each image
        if timesteps is None:
            batch_size = x.shape[0]
            t_idx = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (batch_size,), device=x.device)
            timesteps = self.noise_scheduler.timesteps[t_idx].to(x.device)

        # add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        forward_func = scheduler_dict[self.scheduler_name][2]
        forward_args = {k: v for k, v in zip(scheduler_dict[self.scheduler_name][3], (x, noise, timesteps))}
        noisy_x = forward_func(self.noise_scheduler, **forward_args)

        # predict the noise residual
        if use_ema:
            model_output = self.denoiser_forward(self.ema_model, x=noisy_x, t=timesteps, y=cond, p=self.null_cond_prob)
        else:
            model_output = self.denoiser_forward(self.denoiser, x=noisy_x, t=timesteps, y=cond, p=self.null_cond_prob)

        # It depends on the scheduler
        ground_truth = scheduler_dict[self.scheduler_name][4](x, noisy_x, noise, timesteps)

        return model_output, ground_truth
    
    def on_train_epoch_start(self):
        gc.collect()
        torch.cuda.empty_cache()
        self.noise_scheduler.set_timesteps(self.training_timesteps, device=self.device)

    def training_step(self, batch):
        x = batch['data']
        cond = batch['cond'] if self.use_class_cond else None
        
        model_output, ground_truth = self(x, cond)
        loss = self.loss(model_output, ground_truth)

        self.log_dict({'train/loss': loss}, prog_bar=True, on_step=True, on_epoch=False, rank_zero_only=True)

        return loss
    
    def on_before_zero_grad(self, optimizer):
        super().on_before_zero_grad(optimizer)
        # update the EMA model
        if self.global_step % self.update_ema_every_n_steps == 0:
            self.ema_model.update_parameters(self.denoiser)
    
    def validation_step(self, batch):
        x = batch['data']
        cond = batch['cond'] if self.use_class_cond else None
        batch_size = x.shape[0]

        timesteps = torch.flip(self.noise_scheduler.timesteps, dims=(0,))[::10].expand(batch_size, -1).T.to(self.device)
        outputs = [self(x, cond, use_ema=True, timesteps=t) for t in timesteps]
        loss_l1 = torch.stack([F.l1_loss(pred, gt) for pred, gt in outputs]).mean()
        loss_l2 = torch.stack([F.mse_loss(pred, gt) for pred, gt in outputs]).mean()
        loss_smooth_l1 = torch.stack([F.smooth_l1_loss(pred, gt) for pred, gt in outputs]).mean()

        self.log_dict({'val/loss_l1': loss_l1, 'val/loss_l2': loss_l2, 'val/loss_smooth_l1': loss_smooth_l1}, prog_bar=True, sync_dist=True, batch_size=batch_size)

        return loss_l1, loss_l2
    
    def sample_with_random_cond(self):
        self.denoiser.eval()
        self.ema_model.eval()
        cond = torch.randint(0, self.cond_dim, (1,), device=self.device) if self.use_class_cond else None
        print('\nSampling with condition:', cond)
        return self.sample(batch_size=1, num_inference_steps=self.training_timesteps, cond=cond)
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.denoiser.parameters(), lr=self.lr)
        return optimizer

    @torch.no_grad()
    def sample_latent(
        self,
        batch_size: int = 1,
        generator: Optional[torch.Generator] = None,
        eta: float = 0.0,
        num_inference_steps: int = 300,
        cond: torch.Tensor = None,
        cond_scale: Union[None, float] = None,
        return_intermediate_results: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[np.ndarray]]]:
        r"""
        Args:
            batch_size (`int`, *optional*, defaults to 1):
                Number of images to generate.
            generator (`torch.Generator`, *optional*):
                A [torch generator](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make generation
                deterministic.
            num_inference_steps (`int`, *optional*, defaults to 50):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            cond (`torch.Tensor`, *optional*):
                The class condition to use for the generation.
            cond_scale (`float`, *optional*):
                The scale for classifier-free guidance. Ignored if `cond` is `None`. If set to `1.0`, the model will
                not use classifier-free guidance.
            return_intermediate_results (`bool`, *optional*, defaults to `False`):
                Whether to return the intermediate latents and model outputs at each denoising step. If `True`, the function will return
                a tuple of the final latents and a list of intermediate latents and a list of model outputs.

        Returns:
            `torch.Tensor`: The generated images.
            If `return_intermediate_latents` is `True`, returns a tuple of the final latents and a list of intermediate
            latents at each denoising step and a list of model outputs.
        """
        self.noise_scheduler.set_timesteps(num_inference_steps, device=self.device)

        latents = torch.randn(
            (batch_size, self.in_channels, self.sample_d, self.sample_h, self.sample_w),
            generator=generator,
        )
        latents = latents.to(self.device)

        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature
        accepts_eta = "eta" in set(inspect.signature(self.noise_scheduler.step).parameters.keys())

        extra_kwargs = {}
        if accepts_eta:
            extra_kwargs["eta"] = eta

        if return_intermediate_results:
            intermediate_latents = []
            model_outputs = []

        for t in tqdm(self.noise_scheduler.timesteps):
            # predict the noise residual
            if cond_scale is not None:
                model_output = self.denoiser_forward_cfg(self.ema_model.module, x=latents, t=t.expand(batch_size), y=cond, cond_scale=cond_scale)
            else:
                model_output = self.denoiser_forward(self.ema_model, x=latents, t=t.expand(batch_size), y=cond, p=0.)
            # compute the previous noisy sample x_t -> x_t-1
            latents = self.noise_scheduler.step(model_output=model_output, timestep=t, sample=latents, **extra_kwargs).prev_sample
            if return_intermediate_results:
                intermediate_latents.append(self.denormalize_fn(latents).detach().cpu().numpy())
                model_outputs.append(model_output.detach().cpu().numpy())

        # denormalize the latents
        latents = self.denormalize_fn(latents)
        if not return_intermediate_results:
            return latents
        else:
            return latents, intermediate_latents, model_outputs

    @torch.no_grad()
    def sample(self,
               batch_size: int = 1,
               generator: Optional[torch.Generator] = None,
               eta: float = 0.0,
               num_inference_steps: int = 300,
               cond: torch.Tensor = None,
               cond_scale = None,):
        
        latents = self.sample_latent(batch_size=batch_size, generator=generator, eta=eta, num_inference_steps=num_inference_steps, cond=cond, cond_scale=cond_scale)

        # decode the image latents with the autoencoder
        samples = self.autoencoder.decode(latents, quantize=True)

        return samples
    
    def normalize_cb_range(self, latent):
        latent = ((latent - self.autoencoder.codebook.embeddings.min()) /
                (self.autoencoder.codebook.embeddings.max() -
                self.autoencoder.codebook.embeddings.min())) * 2.0 - 1.0
        
        return latent
    
    def denormalize_cb_range(self, latent):
        latent = (((latent + 1.0) / 2.0) * (self.autoencoder.codebook.embeddings.max() - self.autoencoder.codebook.embeddings.min())) + self.autoencoder.codebook.embeddings.min()

        return latent
    
    def normalize_mu_std(self, latent):
        latent = (latent - self.mu) / self.std
        return latent
    
    def denormalize_mu_std(self, latent):
        latent = (latent * self.std) + self.mu
        return latent