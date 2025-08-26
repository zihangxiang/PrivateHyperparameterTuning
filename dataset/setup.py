import torch
from pathlib import Path
import random
import numpy as np

def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print('==> Using device: ', device)
    return device

def get_dataset_data_path():
    path = str( Path(__file__).parent.parent.parent.parent) + '/DATA'
    return path
