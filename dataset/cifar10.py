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
dataset_name = 'cifar10'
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
                                (0.4914, 0.4822, 0.4465), 
                                (0.2023, 0.1994, 0.2010)
                            ),

                            T.RandomHorizontalFlip( p = 0.5),
                            # T.RandomRotation(degrees=(-5,5)),
                            # T.RandomRotation(degrees=(-5,5)),
                            # T.RandomRotation(degrees=(-5,5)),
                            # T.RandomAdjustSharpness(sharpness_factor=2),
                           
                            ])


def get_all_dataset():
    dataset = torchvision.datasets.CIFAR10(
                                    root = data_file_root,
                                    train = True,
                                    transform = transformation,
                                    download = True,
                                    )
    tr_dataset, v_dataset = random_split(dataset, [5000, len(dataset) - 5000])
    te_dataset = torchvision.datasets.CIFAR10(
                                            data_file_root,
                                            train = False,
                                            download=  True,
                                            transform = transformation,
                                            )     
    te_dataset, _ = random_split(te_dataset, [5000, len(te_dataset) - 5000])   
    return tr_dataset, v_dataset, te_dataset


# def get_all(batchsize_train = None, seed = None):
#     dataset_train, dataset_val, dataset_test = get_all_dataset()

#     #training loader
#     dataloader_train = DataLoader(
#                                 dataset = dataset_train,
#                                 batch_size = batchsize_train,
#                                 shuffle = True,
#                                 num_workers = 4,
#                                 pin_memory = (device.type == 'cuda'),
#                                 drop_last = True,
#                                 )

#     #validation loader
#     dataloader_val = DataLoader(
#                                 dataset = dataset_val,
#                                 batch_size = 256,
#                                 shuffle = True,
#                                 num_workers = 4,
#                                 pin_memory = (device.type == 'cuda'),
#                                 drop_last = False,
#                                 )
#     #testing loader
#     dataloader_test = DataLoader(
#                                 dataset = dataset_test,
#                                 batch_size = 256,
#                                 shuffle = True,
#                                 num_workers = 4,
#                                 pin_memory = (device.type == 'cuda'),
#                                 drop_last = False,
#                                 )

#     return (dataset_train, dataset_val, dataset_test), (dataloader_train, dataloader_val, dataloader_test)
    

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
