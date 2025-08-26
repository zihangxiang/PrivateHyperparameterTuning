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
dataset_name = 'mnist'
print(f'==> Using {dataset_name} data')
data_file_root = Path( dataset_setup.get_dataset_data_path() ) / f'IMG_DATA/{dataset_name}'
print('==> dataset located at: ', data_file_root)
loss_metric = torch.nn.CrossEntropyLoss()

num_of_classes = 10
device = dataset_setup.get_device()
###########################################################################################
transformation = T.Compose([
                            T.Resize(
                                28
                            ),
                            T.ToTensor(),
                            T.Normalize(
                                [0.1307], [0.3081]
                            ),

                            # T.RandomHorizontalFlip( p = 0.5),
                            # T.RandomRotation(degrees=(-5,5)),
                            # T.RandomRotation(degrees=(-5,5)),
                            # T.RandomRotation(degrees=(-5,5)),
                            # T.RandomAdjustSharpness(sharpness_factor=2),
                           
                            ])


def get_all_dataset():
    dataset = torchvision.datasets.MNIST(
                                    root = data_file_root,
                                    train = True,
                                    transform = transformation,
                                    download=True,
                                    )
    # if seed is not None:
    #     dataset_train, dataset_val = random_split(
    #                                                 dataset, 
    #                                                 [len(dataset) - 10, 10],
    #                                                 generator=torch.Generator().manual_seed(seed)
    #                                             )
    # else:
    tr_dataset, v_dataset = random_split(dataset, [len(dataset) - 55000, 55000])
        
    te_dataset = torchvision.datasets.MNIST(
                                            data_file_root,
                                            train = False,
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
        self.the_model = nn.Sequential(
                                    nn.Conv2d(1, 16, kernel_size = 5, stride = 1),
                                    nn.ELU(False),
                                    nn.GroupNorm(4, 16, affine = False), 

                                    nn.Conv2d(16, 16, kernel_size = 5, stride = 1),
                                    nn.ELU(False),
                                    nn.GroupNorm(4, 16, affine = False), 

                                    nn.Conv2d(16, 16, kernel_size = 5, stride = 1),
                                    nn.ELU(False),
                                    nn.GroupNorm(4, 16, affine = False), 

                                    nn.AdaptiveAvgPool2d((4, 4)),
                                    nn.Flatten(),
                                    nn.Linear(16 * 16, 32),
                                    nn.ELU(False),
                                    nn.Linear(32, self.num_of_classes),
                                    )
        # utils.init_model_para(self.the_model)

    def init_model(self):
        utils.init_model_para(self.the_model)
    def forward(self, x):
        return self.the_model(x)



##################################################################################################
