import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import random_split, DataLoader
from pathlib import Path
#
import dataset.setup as dataset_setup
import dataset.resnet as resnet
import dataset.utils as utils
###########################################################################################
###########################################################################################
dataset_name = 'svhn'
print(f'==> Using {dataset_name} data')
data_file_root = Path( dataset_setup.get_dataset_data_path() ) / f'IMG_DATA/{dataset_name}'
print('==> dataset located at: ', data_file_root)
loss_metric = torch.nn.CrossEntropyLoss()

num_of_classes = 10
device = dataset_setup.get_device()
###########################################################################################
transformation = T.Compose([
                            T.Resize(
                                32
                            ),
                            T.ToTensor(),
                            T.Normalize(
                                mean = [0.485, 0.456, 0.406],
                                std = [0.229, 0.224, 0.225],
                            ),

                            # T.RandomHorizontalFlip( p = 0.5),
                            # T.RandomRotation(degrees=(-5,5)),
                            # T.RandomRotation(degrees=(-5,5)),
                            # T.RandomRotation(degrees=(-5,5)),
                            # T.RandomAdjustSharpness(sharpness_factor=2),
                           
                            ])


def get_all_dataset():
    dataset = torchvision.datasets.SVHN(
                                    root = data_file_root,
                                    split = 'train',
                                    transform = transformation,
                                    download = True,
                                    )
    # if seed is not None:
    #     dataset_train, dataset_val = random_split(
    #                                                 dataset, 
    #                                                 [len(dataset) - 10, 10],
    #                                                 generator=torch.Generator().manual_seed(seed)
    #                                             )
    # else:
    tr_dataset, v_dataset = random_split(dataset, [5000, len(dataset) - 5000])
        
    te_dataset = torchvision.datasets.SVHN(
                                            data_file_root,
                                            split = 'test',
                                            download=  True,
                                            transform = transformation,
                                            )       
    return tr_dataset, v_dataset, te_dataset


'''model setup'''
##################################################################################################
class model(nn.Module):
    
    def __init__(self, num_of_classes):
        super().__init__()  
        self.num_of_classes = num_of_classes
        self.the_model = resnet.resnet14(num_class = num_of_classes)
        # utils.init_model_para(self.the_model)
    def init_model(self):
        utils.init_model_para(self.the_model)
    def forward(self, x):
        return self.the_model(x)



##################################################################################################
