import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

from evaluation.medicalnet import resnet_gap
from dataset.get_dataset import get_dataset


@hydra.main(config_path='../config', config_name='base_cfg', version_base=None)
def run(cfg: DictConfig):
    print('Calculating FID with the following config:\n{}'.format(OmegaConf.to_yaml(cfg)))

    wandb.init(project=cfg.model.wandb_project, entity=cfg.model.wandb_entity, name=cfg.model.run_name)

    wandb.config.update(OmegaConf.to_container(cfg.dataset))
    wandb.config.update(OmegaConf.to_container(cfg.model))

    dataset_real, dataset_gen, _ = get_dataset(cfg, verbose=False)
    dl_real = DataLoader(dataset_real, batch_size=cfg.model.batch_size, shuffle=True, num_workers=cfg.model.num_workers)
    dl_gen = DataLoader(dataset_gen, batch_size=cfg.model.batch_size, shuffle=True, num_workers=cfg.model.num_workers)

    d, h, w = dataset_real.d, dataset_real.h, dataset_real.w

    med3d = resnet_gap(resnet_func='resnet50', pretrain_path='evaluation/medicalnet/pretrain/', num_seg_classes=2, sample_input_D=d, sample_input_H=h, sample_input_W=w, no_cuda=not cfg.model.cuda)
    med3d.eval()

    device = 'cuda' if cfg.model.cuda else 'cpu'

    input_img_size = (cfg.dataset.image_channels, d, h, w)

    fid = FrechetInceptionDistance(feature=med3d, normalize=True, compute_on_cpu=True, input_img_size=input_img_size).to(device)

    kid = KernelInceptionDistance(feature=med3d, compute_on_cpu=True, subsets=150, subset_size=min(len(dataset_real), len(dataset_gen), 500)).to(device)

    with torch.no_grad():
        for batch in tqdm(dl_real, leave=True):
            # Update FID with real features
            batch = batch['data'].to(device)       
            fid.update(batch, real=True)
            kid.update(batch, real=True)

        for batch in tqdm(dl_gen, leave=True):
            # Update FID with gen features
            batch = batch['data'].to(device)
            fid.update(batch, real=False)
            kid.update(batch, real=False)

        # Compute FID
        fid_score = fid.compute()
        kid_mean, kid_std = kid.compute()
        
        wandb.log({'fid': fid_score, 'kid_mean': kid_mean, 'kid_std': kid_std})

    print('Computation ended!')


if __name__ == '__main__':
    run()