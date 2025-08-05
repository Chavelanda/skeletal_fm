import os
from typing import List, Tuple, Union
import mcubes
import math

import torch
from torch.utils.data import Dataset
import torchio as tio
import pandas as pd
import numpy as np
import nrrd
import matplotlib.pyplot as plt

# shape (D, H, W)
def build_mesh(voxels: np.ndarray, 
               threshold: float = 0.5, 
               name: str = 'mesh', 
               output_folder: str = None, 
               spacing: List[float] = [0.51, 0.51, 0.51], 
               smooth: bool = False, 
               rotate: bool = True, 
               translate: Tuple[float] = (-89.229787, -110.144586, -101.11006)):
    if rotate:
        voxels = np.rot90(voxels, k=1, axes=(0,1))

    if smooth:
        voxels = mcubes.smooth(voxels, 'constrained')
    
    vertices, triangles = mcubes.marching_cubes(voxels, threshold)

    # Scale the vertices according to the actual voxel spacing
    vertices = vertices * np.array(spacing)

    # translate the mesh
    vertices = vertices + np.array(translate)

    mcubes.export_obj(vertices, triangles, os.path.join(output_folder, name + '.obj'))

def show_item(img, vmin=0, vmax=1, name='foo'):
    img = np.rot90(img, k=1, axes=(0, 2))

    # Get the slice index
    middle_slice = img.shape[0] // 2

    # Plot the middle slice from different perspectives
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    # Axial view
    axs[0].imshow(img[middle_slice, :, :], vmin=vmin, vmax=vmax, cmap='gray')
    axs[0].set_title('Axial View')

    # Sagittal view
    axs[1].imshow(img[:, middle_slice, :], vmin=vmin, vmax=vmax, cmap='gray')
    axs[1].set_title('Sagittal View')

    # Coronal view
    axs[2].imshow(img[:, :, middle_slice], vmin=vmin, vmax=vmax, cmap='gray')
    axs[2].set_title('Coronal View')

    # Show the plot
    plt.savefig(f'{name}.png')
    plt.show()


class AllCTsDataset(Dataset):

    cond_dim = 5

    def __init__(self, root_dir='data/sample_dataset', split='train', qs=None, 
                binarize=False, rescale=True, resample=1, conditioned=True, metadata_name='metadata.csv'):
        
        assert split in ['all', 'train', 'val', 'test', 'train-val'], 'Invalid split: {}'.format(split)

        self.root_dir = root_dir

        # Read the CSV file as a DataFrame
        self.df = pd.read_csv(os.path.join(root_dir, metadata_name))
        self.df['name'] = self.df['name'].astype(str)
        self.df = self.df.sort_values('name')

        # Take only the required split
        if split == 'train-val':
            self.df = self.df[self.df['split'] != 'test']
        elif split != 'all':
            self.df = self.df[self.df['split'] == split]

        self.input_df = self.df.copy()

        self.qs = qs
        if self.qs is not None:
            self.df = self.df.loc[self.df['quality'].isin(self.qs)]

        # Read one 3d image and define sizes
        img, _ = nrrd.read(f'{self.root_dir}/{self.df["name"].iloc[0]}.nrrd')
        self.original_d, self.original_h, self.original_w = img.shape
      
        # Resample transform
        self.resample = resample
        self.resample_transform = tio.Resample(self.resample)

        # Update sizes based on resample
        self.d, self.h, self.w = (math.ceil(s / self.resample) for s in img.shape)

        # Binarize
        self.binarize = binarize

        # Rescale
        self.rescale = rescale

        # Condition
        self.conditioned = conditioned

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        entry = self.df.iloc[index]
        path = os.path.join(self.root_dir, entry['name'] + '.nrrd')
        
        img, _ = nrrd.read(path)
        img = torch.from_numpy(img)

        img = img.unsqueeze(0).float()
        img = self.resample_transform(img)

        if self.binarize:
            img = (img > 0.5).float()

        if self.rescale:
            #  min-max normalized to the range between -1 and 1
            img = (img - img.min()) / (img.max() - img.min()) * 2 - 1

        if self.conditioned:
            cond = entry['quality'] - 2
            cond = torch.tensor(cond)
        else:
            cond = None
       
        return {'data': img, 'cond': cond, 'name': entry['name']}
    
    def get_cond(self, batch_size=1, random=True, class_idx=None):
        if random:
            cond = torch.randint(0,self.cond_dim, (batch_size,))
        else:
            assert class_idx is not None, 'If random is False, class_idx must be specified'
            cond = torch.randint(class_idx, class_idx+1, (batch_size,))
        return cond
    
    def get_class_name_from_cond(self, cond):
        quality = cond.cpu().numpy() + 2
        return [f'{int(q)}' for q in quality]
        
    def get_named_item(self, item_name, vmin=0, vmax=1, path=None, show=True):
        if path is None:
            path = os.path.join(self.root_dir, item_name + '.nrrd')
        else:
            path = os.path.join(path, item_name + '.nrrd')
        
        img, _ = nrrd.read(path)

        if show:
            show_item(img, vmin, vmax)
        else:
            return img
        
    def get_named_item_from_dataset(self, item_name):
        index = self.df[self.df['name'] == item_name].index[0]
        
        return self.__getitem__(index)

    def get_header(self):
        return ['name', 'split', 'quality']

    def get_row(self, name, split, cond):
        cond = torch.squeeze(cond)
        cond = torch.unsqueeze(cond, 0)
        cond_name = self.get_class_name_from_cond(cond)[0]
        return [name, split, cond_name]
    
    @staticmethod
    def save(item_name: str, 
             item: torch.Tensor, 
             save_path: str, 
             binarize: bool = True):
        
        item = item.to('cpu')
        
        # Remove channel dimension if present
        if len(item.shape) > 3:
            item = torch.squeeze(item)
        
        #  min-max normalize to the range between 0 and 1 and binarize
        item = (item - item.min()) / (item.max() - item.min())
        
        if binarize:
            item = (item > 0.5).to(torch.float)
        
        save_path = os.path.join(save_path, item_name + '.nrrd')
        
        nrrd.write(save_path, item.numpy())
        
        
class AllCTsDatasetUpsampling(AllCTsDataset):
    def __init__(self, root_dir='data/sample_dataset', split='train', qs=None, binarize=False, rescale=True, resample=1, conditioned=True, metadata_name='metadata.csv'):
        super().__init__(root_dir, split, qs, binarize, rescale, resample, conditioned, metadata_name)

    def __getitem__(self, index):
        entry = self.df.iloc[index]
        path = os.path.join(self.root_dir, entry['name'] + '.nrrd')
        
        original_img, _ = nrrd.read(path)
        original_img = torch.from_numpy(original_img)

        original_img = original_img.unsqueeze(0).float()
        img = self.resample_transform(original_img)

        if self.binarize:
            img = (img > 0.5).float()
            original_img = (original_img > 0.5).float()

        if self.rescale:
            #  min-max normalized to the range between -1 and 1
            img = (img - img.min()) / (img.max() - img.min()) * 2 - 1
            original_img = (original_img - original_img.min()) / (original_img.max() - original_img.min()) * 2 - 1
       
        return {'data': img, 'data_original': original_img}


class AllCts_MSSSIM(AllCTsDataset):

    def __init__(self, root_dir, split, resample=1, binarize=False, rescale=True, samples=1000, metadata_name='metadata.csv'):
        super().__init__(root_dir=root_dir, split=split, resample=resample, binarize=binarize, rescale=rescale, conditioned=False, metadata_name=metadata_name)

        self.samples = samples

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        index1 = np.random.randint(len(self.df))
        index2 = np.random.randint(len(self.df))

        img1 = super().__getitem__(index1)['data']
        img2 = super().__getitem__(index2)['data']

        return img1, img2