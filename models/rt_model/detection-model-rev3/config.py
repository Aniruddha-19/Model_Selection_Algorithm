import torch

BATCH_SIZE = 24 # Increase / decrease according to GPU memory.
RESIZE_TO = 320 # Resize the image for training and transforms.
NUM_EPOCHS = 40 # Number of epochs to train for.
NUM_WORKERS = 4 # Number of parallel workers for data loading.

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

# Training images and XML files directory.
TRAIN_DIR = '/home/aniruddha/aniruddha_large_model/rfdetr_slf_pipeline/data/train'
# Validation images and XML files directory.
VALID_DIR = '/home/aniruddha/aniruddha_large_model/rfdetr_slf_pipeline/data/valid'

# Classes: 0 index is reserved for background.
CLASSES = [
    '__background__', 'egg masses', 'instar nymph (1-3)', 'instar nymph (4)', 'adult', 'Others'
]

NUM_CLASSES = len(CLASSES)

# Whether to visualize images after crearing the data loaders.
VISUALIZE_TRANSFORMED_IMAGES = False

# Location to save model and plots.
OUT_DIR = 'outputs'
