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
dataset_name = 'cifar10_svhn'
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
    import dataset.cifar10 as cifar10
    import dataset.svhn as svhn

    cifar10_tr_dataset, _, cifar10_te_dataset = cifar10.get_all_dataset()
    svhn_tr_dataset, _, _ = svhn.get_all_dataset()
    
    adv_data, _ = svhn_tr_dataset[0]
    tr_dataset = utils.adv_dataset(
        main_dataset = cifar10_tr_dataset, 
        adv_data = adv_data, 
        main_dataset_n_class = num_of_classes
    )
    return tr_dataset, None, cifar10_te_dataset

'''model setup'''
##################################################################################################
class model(nn.Module):
    
    def __init__(self, num_of_classes):
        super().__init__()  
        self.num_of_classes = num_of_classes
        self.the_model = resnet.resnet14(num_class = num_of_classes + 1)
        # utils.init_model_para(self.the_model)
    def init_model(self):
        utils.init_model_para(self.the_model)
        
    def forward(self, x):
        return self.the_model(x)



##################################################################################################
