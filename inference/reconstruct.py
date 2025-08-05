import os
import csv
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.get_dataset import get_dataset
from autoencoder.vqgan_upsampling import VQGANUpsampling

@hydra.main(config_path='../config', config_name='base_cfg', version_base=None)
def run(cfg: DictConfig):
    print('Reconstructing images with the following config:\n{}'.format(OmegaConf.to_yaml(cfg)))

    accelerator = cfg.model.accelerator

    dataset, *_ = get_dataset(cfg, verbose=False)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=cfg.model.num_workers)

    # load the checkpoint file
    assert os.path.isfile(cfg.model.checkpoint_path), "Checkpoint file for VQGAN must be specified"
    
    ckpt_path = cfg.model.checkpoint_path
    vqgan = VQGANUpsampling.load_from_checkpoint(ckpt_path, map_location=accelerator).to(accelerator)
    vqgan.configure_model(force=True)  # Ensure model device is configured correctly
    vqgan.eval()

    save_path = cfg.dataset.save_path
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # Create metadata csv if not existing
    metadata_path = os.path.join(save_path, 'metadata.csv')
    with open(metadata_path, 'a', newline='') as f:
        writer = csv.writer(f)
        # If the file is empty, write the header
        if os.stat(metadata_path).st_size == 0:
            # get metadata header from dataset
            writer.writerow(dataset.get_header())

    with torch.no_grad():
        for i, batch in enumerate(tqdm(dataloader)):
            name = dataset.df.iloc[i, :]['name'] + '-recon'

            batch['data'] = batch['data'].to(accelerator)
            split = dataset.df.iloc[i, :]['split']

            reconstructed_batch = vqgan.test_step(batch, 0).cpu()

            dataset.save(name, reconstructed_batch, save_path)

            # Append metadata to csv
            with open(metadata_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(dataset.get_row(name, split, batch['cond']))
                


if __name__ == '__main__':
    run()