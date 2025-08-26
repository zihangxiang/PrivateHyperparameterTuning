import torch.nn as nn
import math 
import torch

def init_model_para(model):
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight)
        elif isinstance(layer, nn.Conv2d):
            n = layer.kernel_size[0] * layer.kernel_size[1] * layer.out_channels
            nn.init.normal_(layer.weight, 0., math.sqrt(2. / n))



class adv_dataset(torch.utils.data.Dataset):
    def __init__(self, main_dataset, adv_data, main_dataset_n_class):
        self.main_dataset = main_dataset
        self.adv_data = adv_data
        self.main_dataset_n_class = main_dataset_n_class

    def __getitem__(self, index):
        if index == -1:
            return self.adv_data, int(self.main_dataset_n_class)
        else:
            return self.main_dataset[index]

    def __len__(self):
        return len(self.main_dataset)