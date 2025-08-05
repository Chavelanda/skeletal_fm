import os
import gc
import csv
import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
import numpy as np
import math

from tqdm import tqdm
import wandb
import torch

from autoencoder.vqgan_upsampling import VQGANUpsampling
from denoiser import Diffuser
from dataset.get_dataset import get_dataset


@hydra.main(config_path='../config', config_name='base_cfg', version_base=None)
def run(cfg: DictConfig):
    with open_dict(cfg):
        cfg.model.data_folder = os.path.join(
            cfg.model.data_folder, cfg.model.dataset_folder)

    if not os.path.exists(cfg.model.data_folder):
        os.makedirs(cfg.model.data_folder)

    print(cfg)

    ds, *_ = get_dataset(cfg, verbose=False) 

    device = cfg.model.device

    # Define conditioning parameters
    conditioned = cfg.model.cond
    if conditioned:
        class_idx = cfg.model.class_idx
        random = False if class_idx is not None else True
        cond_scale = cfg.model.cond_scale
        print(f'Random class: {random}')     

    diffuser = Diffuser.load_from_checkpoint(cfg.model.milestone)
    diffuser.eval()
    diffuser = diffuser.to(device)

    # Create metadata csv if not existing
    name_prefix = cfg.model.name_prefix if cfg.model.name_prefix else ''
    metadata_path = os.path.join(cfg.model.data_folder, 'metadata.csv')
    with open(metadata_path, 'a', newline='') as f:
        writer = csv.writer(f)
        # If the file is empty, write the header
        if os.stat(metadata_path).st_size == 0:
            # get metadata header from dataset
            writer.writerow(ds.get_header())

    # Set up generation 
    n_samples = cfg.model.n_samples
    batch_size = cfg.model.batch_size
    steps = n_samples // batch_size

    # Set up filtered generation
    steps = math.ceil(n_samples / batch_size)
    
    if n_samples % batch_size == 0:
        last_step_batch_size = batch_size
    else:
        last_step_batch_size = int(n_samples % batch_size)

    print(f'Number of samples to generate: {n_samples}')
    print(f'Steps {steps}')
    print(f'Last step batch size: {last_step_batch_size}')
    print(f'Generating for class idx {class_idx}')
    print(f'Generating with conditional scale {cond_scale}')
    
    with torch.no_grad():
        for i in tqdm(range(steps), desc='Generating samples'):
            if i == steps - 1:
                batch_size = last_step_batch_size

            cond = ds.get_cond(batch_size=batch_size, random=random, class_idx=class_idx).to(device) if conditioned else None
        
            gc.collect()
            torch.cuda.empty_cache()

            samples = diffuser.sample(batch_size=batch_size, num_inference_steps=cfg.model.timesteps, cond=cond, cond_scale=cond_scale).cpu()

            # Save the images
            for j, sample in enumerate(samples):
                filename = f'{name_prefix}_{i*batch_size + j}'
                
                ds.save(filename, sample, cfg.model.data_folder)
                
                # Append metadata to csv
                with open(metadata_path, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(ds.get_row(filename, 'train', cond[j].cpu()))

    

if __name__ == "__main__":
    run()
