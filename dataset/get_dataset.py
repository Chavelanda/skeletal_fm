from dataset import  AllCTsDataset, AllCts_MSSSIM, AllCTsDatasetUpsampling

DATASET_CLASSES = {
    'AllCTs': (AllCTsDataset, {'train': {'split': 'train-val', 'qs': None, 'resample': 1, 'rescale': True, 'conditioned': True, 'binarize': False, 'metadata_name': 'metadata.csv'}, 'val': {'split': 'test', 'qs': None, 'resample': 1, 'rescale': True, 'conditioned': True, 'binarize': False, 'metadata_name': 'metadata.csv'}}),
    'allcts-msssim': (AllCts_MSSSIM, {'train': {'split': 'train-val', 'samples': 1000, 'resample': 1, 'rescale': True, 'binarize': False, 'metadata_name': 'metadata.csv'}, 'val': {'split': 'test', 'resample': 1, 'rescale': True, 'binarize': False, 'metadata_name': 'metadata.csv'}}),
    'AllCTs-Upsampling': (AllCTsDatasetUpsampling, {'train': {'split': 'train-val', 'qs': None, 'resample': 1, 'rescale': True, 'conditioned': True, 'binarize': False, 'metadata_name': 'metadata.csv'}, 'val': {'split': 'test', 'qs': None, 'resample': 1, 'rescale': True, 'conditioned': True, 'binarize': False, 'metadata_name': 'metadata.csv'}}),
}

def get_dataset(cfg, verbose=True):
    DatasetClass, dataset_params = DATASET_CLASSES[cfg.dataset.name]
    train_params = dataset_params['train'].copy()
    val_params = dataset_params['val'].copy()
    train_params['root_dir'] = cfg.dataset.root_dir
    val_params['root_dir'] = cfg.dataset.root_dir
    # Setting train params
    for key in train_params:
        if key in cfg.dataset:
            train_params[key] = cfg.dataset[key]
    # Using train params also for validation
    for key in val_params:
        if key in cfg.dataset:
            val_params[key] = cfg.dataset[key]
    # Overwriting val params when specified
    for key in val_params:
        config_key = 'val_' + key
        if config_key in cfg.dataset:
            val_params[key] = cfg.dataset[config_key]
    if verbose:
        print(f'Training parameters\n{train_params}')
        print(f'Validation parameters\n{val_params}')
    train_dataset = DatasetClass(**train_params)
    val_dataset = DatasetClass(**val_params)
    sampler = None
    return train_dataset, val_dataset, sampler