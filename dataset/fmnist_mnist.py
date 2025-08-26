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
dataset_name = 'fmnist_mnist'
print(f'==> Using {dataset_name} data')
# data_file_root = Path( dataset_setup.get_dataset_data_path() ) / f'IMG_DATA/{dataset_name}'
# print('==> dataset located at: ', data_file_root)
loss_metric = torch.nn.CrossEntropyLoss()

num_of_classes = 10
device = dataset_setup.get_device()
# ###########################################################################################
# transformation = T.Compose([
#                             T.Resize(
#                                 32
#                             ),
#                             T.ToTensor(),
#                             T.Normalize(
#                                 (0.4914, 0.4822, 0.4465), 
#                                 (0.2023, 0.1994, 0.2010)
#                             ),

#                             T.RandomHorizontalFlip( p = 0.5),
#                             # T.RandomRotation(degrees=(-5,5)),
#                             # T.RandomRotation(degrees=(-5,5)),
#                             # T.RandomRotation(degrees=(-5,5)),
#                             # T.RandomAdjustSharpness(sharpness_factor=2),
                           
#                             ])


def get_all_dataset():
    import dataset.fmnist as main_dataset
    import dataset.mnist as adv_dataset

    main_tr_dataset, _, main_te_dataset = main_dataset.get_all_dataset()
    adv_tr_dataset, _, _ = adv_dataset.get_all_dataset()
    
    adv_data, _ = adv_tr_dataset[0]
    tr_dataset = utils.adv_dataset(
        main_dataset = main_tr_dataset, 
        adv_data = adv_data, 
        main_dataset_n_class = num_of_classes
    )
    return tr_dataset, None, main_te_dataset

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
                                    nn.Linear(32, self.num_of_classes + 1),
                                    )
        # utils.init_model_para(self.the_model)
    def init_model(self):
        utils.init_model_para(self.the_model)

    def forward(self, x):
        return self.the_model(x)



##################################################################################################
