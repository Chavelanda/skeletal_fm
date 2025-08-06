# Flow Matching for 3D Craniofacial Skeletal Data Generation

![Qualitative comparison](assets/qualitative.jpg)

This repository contains the code of our paper "Flow Matching for 3D Craniofacial Skeletal Data Generation". To test the code and its functioning we provide a small sample_dataset, a subset of CQ500 (Chilamkurthy et al.), pre-processed as described in the paper.

Below an image of the system architecture.

![architecture](assets/architecture.jpg)

## System Requirements
This code has been tested on NVIDIA GeForce RTX 3090 GPUs and NVIDIA Ampere A100 GPUs. It was developed using Python 3.11.

## Setup
Create a Python virtual environment

```
python -m venv .venv
``` 
Activate it with 
```
source .venv/bin/activate
```
Install pytorch 2.1.0 for the appropriate CUDA version following the [offical documentation](https://pytorch.org/get-started/previous-versions/).

Install the requirements specified in *requirements.txt* with
```
pip install -r requirements.txt
```

Before using this repo I suggest to modify the .gitignore file uncommenting the *data/* folder. This was not ignored to upload a sample dataset.

## Training
The model has to be trained in two stages: first the autoencoder, then the denoiser. 

The training configurations in the config folder contain the hyperparameters used to train the best model described in the paper. It is possible to run experiments modifying the existing experiment configurations or by adding new experiment configuration files. Have a look at [Hydra documentation](https://hydra.cc/docs/patterns/configuring_experiments/) to get a feel of the workflow. 

Before training the models you need to fill the experimental config (config/experiment/[config_file].yaml) appropriately, where it is required by the symbol *???* (e.g. specifying your wandb account for logging).

Train the autoencoder running:

```
python -m train.train_autoencoder +experiment=vqvae
```
Note that you can change the configurations to change the resolution of the images and many other hypeparameters. Look at *config/dataset/allcts.yaml* and *config/model/autoencoder.yaml* for all the options.

In the config there is an experiment named *vqvae_model_parallelism*. The difference w.r.t. *vqvae* is that this enables model parallelism, meaning that the model is split between 4 devices to be able to train larger images. This is the config we used to be able to train the autoencoder with 374x289x420 input images.

Train the denoiser running
```
python -m train.train_denoiser +experiment=unet3d
```
Remember to update the unet3d experiment config to add the autoencoder checkpoint!
Also in this case there are many hyperparameters. Look at *config/model/denoiser.yaml* to analyse them. You can change the training objective from Optimal Transport Flow Matching to DDPM by changing *scheduler_name*.

## Inference
You can use the trained models to generate synthetic images or, for testing purposes, to reconstruct a dataset with the autoencoder.

To do inference with the trained autoencoder run
```
python -m inference.reconstruct +experiment=reconstruct_experiment
```
Modify the checkpoint path and dataset path appropriately in the experiment config.

To do inference with the generator, i.e. to generate synthetic samples run
```
python -m inference.generate +experiment=generate_experiment
```
Modify the checkpoint path and dataset path appropriately in the experiment config. You can choose the number of samples to generate and the class they are conditioned with.

## Evaluation
The generated datasets can be evaluated for different metrics: FID, MSSSIM, Precision and Recall.

Before running FID, Precision and Recall evaluation you have to download the pretrained weights of Med3D from [the official repo](https://github.com/Tencent/MedicalNet/tree/master?tab=readme-ov-file), and save them in *evaluation/medicalnet/pretrain/resnet_50.pth*.

To evaluate for FID run 
```
python -m evaluation.calculate_fid +experiment=fid_precision_recall_experiment
```

To calculate Precision, Recall, Probabilistic Precision and Probabilistic Recall run 
```
python -m evaluation.calculate_precision_recall +experiment=fid_precision_recall_experiment
```
Note, for running Precision and Recall computation each dataset should contain at least 6 elements, so it will not be possible to use it with the sample dataset.

To calculate the MSSSIM run 
```
python -m evaluation.calculate_msssim +experiment=msssim_experiment
```
