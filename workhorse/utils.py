import torch
import numpy
import json
import argparse
import numpy as np
import random
import os
import time
import yaml
from pathlib import Path



class ClassificationMetrics:
    """Accumulate per-class confusion matrices for a classification task."""
    metrics = ('accur', 'recall', 'specif', 'precis', 'npv', 'f1_s', 'iou')

    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.tp = self.fn = self.fp = self.tn = 0
        self.hit_count = 0
        self.hit_accuracy = 0
        self.num_of_prediction = 0

    @property
    def count(self):  # a.k.a. actual positive class
        """Get the number of samples per-class."""
        return self.tp + self.fn

    @property
    def frequency(self):
        """Get the per-class frequency."""
        # we avoid dividing by zero using: max(denominator, 1)
        # return self.count / self.total.clamp(min=1)
        count = self.tp + self.fn
        return count / count.sum().clamp(min=1)

    @property
    def total(self):
        """Get the total number of samples."""
        # return self.count.sum()
        return ( self.tp + self.fn ).sum()

    @torch.no_grad()
    def update(self, pred, true):
        """Update the confusion matrix with the given predictions."""
        pred, true = pred.flatten(), true.flatten()
        classes = torch.arange(0, self.num_classes, device=true.device)
        valid = (0 <= true) & (true < self.num_classes)
        '''
        this trick:
        pred_pos is n * 1 tensor, pred is 1 * n tensor
        '''
        pred_pos = classes.view(-1, 1) == pred[valid].view(1, -1)#size(3) compare with size(110)->(3,110)
        positive = classes.view(-1, 1) == true[valid].view(1, -1)
        pred_neg, negative = ~pred_pos, ~positive
        self.tp += (pred_pos & positive).sum(dim=1)
        self.fp += (pred_pos & negative).sum(dim=1)
        self.fn += (pred_neg & positive).sum(dim=1)
        self.tn += (pred_neg & negative).sum(dim=1)
        
        self.hit_count += (pred == true).sum().item()
        self.num_of_prediction += int(pred.numel())
        
        #self.hit_accuracy = self.hit_count / ( self.tp + self.fn ).sum()
        self.hit_accuracy = self.hit_count / self.num_of_prediction
    def reset(self):
        """Reset all accumulated metrics."""
        self.tp = self.fn = self.fp = self.tn = 0

    @property
    def accur(self):
        """Get the per-class accuracy."""
        # we avoid dividing by zero using: max(denominator, 1)
        return (self.tp + self.tn) / self.total.clamp(min=1)
    

    @property
    def recall(self):
        """Get the per-class recall."""
        # we avoid dividing by zero using: max(denominator, 1)
        return self.tp / (self.tp + self.fn).clamp(min=1)
    
    @property
    def specif(self):
        """Get the per-class recall."""
        # we avoid dividing by zero using: max(denominator, 1)
        return self.tn / (self.tn + self.fp).clamp(min=1)
    
    @property
    def npv(self):
        """Get the per-class recall."""
        # we avoid dividing by zero using: max(denominator, 1)
        return self.tn / (self.tn + self.fn).clamp(min=1)

    @property
    def precis(self):
        """Get the per-class precision."""
        # we avoid dividing by zero using: max(denominator, 1)
        return self.tp / (self.tp + self.fp).clamp(min=1)

    @property
    def f1_s(self):  # a.k.a. Sorensen–Dice Coefficient
        """Get the per-class F1 score."""
        # we avoid dividing by zero using: max(denominator, 1)
        tp2 = 2 * self.tp
        return tp2 / (tp2 + self.fp + self.fn).clamp(min=1)

    @property
    def iou(self):
        """Get the per-class intersection over union."""
        # we avoid dividing by zero using: max(denominator, 1)
        return self.tp / (self.tp + self.fp + self.fn).clamp(min=1)

    def weighted(self, scores):
        """Compute the weighted sum of per-class metrics."""
        return (self.frequency * scores).sum()

    def __getattr__(self, name):
         """Quick hack to add mean and weighted properties."""
         if name.startswith('mean_') or not name.startswith(
             'mean_') and name.startswith('weighted_'):
              metric = getattr(self, '_'.join(name.split('_')[1:]))
              return metric.mean() if name.startswith('mean_') else self.weighted(metric)
         raise AttributeError(name)

    def __repr__(self):
        """A tabular representation of the metrics."""
        metrics = torch.stack([getattr(self, m) for m in self.metrics])
        perc = lambda x: f'{float(x) * 100:.2f}%'.ljust(8)
        out = 'Class'.ljust(6) + ''.join(map(lambda x: x.ljust(8), self.metrics))

        if self.num_classes > 20:
            return self._total_summary(metrics, perc)

        # main stat
        out += '\n' + '-' * 60
        for i, values in enumerate(metrics.t()):
            out += '\n' + str(i).ljust(6)
            out += ''.join(map(lambda x: perc(x.mean()), values))

        return out + self._total_summary(metrics, perc)

    def _total_summary(self, metrics, perc):
        out = ''
        out += '\n' + '-' * 60

        out += '\n'+'Mean'.ljust(6)
        out += ''.join(map(lambda x: perc(x.mean()), metrics))

        out += '\n'+'Wted'.ljust(6)
        out += ''.join(map(lambda x: perc(self.weighted(x)), metrics))
        out += '\n' + 'hit accuracy: ' + f'{float(self.hit_accuracy) * 100:.2f}%'
        return out

    def disp(self, with_detail = True):
        if with_detail:
            print( self )
        else:
            metrics = torch.stack([getattr(self, m) for m in self.metrics])
            perc = lambda x: f'{float(x) * 100:.2f}%'.ljust(8)
            print(self._total_summary(metrics, perc))
            
    def batch_update(self, loss, logits, targets):
        self.num_images += logits.shape[0]
        self.loss += loss.item() * logits.shape[0]
        self.update(logits.data.argmax(dim=1), targets.flatten())

def show_param(model):
    info_str = ''

    info_str += f'\n{"="*40}\n'
    info_str += 'parameter summary:\n'
    num_params = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            num_params += param.numel()
            info_str += f'{name}, {param.data.shape}\n'
    info_str += f'total number of parameters: {num_params}\n'
    info_str += f'{"="*40}\n'

    print(info_str)
    return info_str, num_params

class plain_data_recorder:
    def __init__(self, root = 'logs', ):
        self.root = f'{os.getcwd()}/{root}'
        if root not in os.listdir(os.getcwd()):
            os.makedirs(self.root, exist_ok = False)
        self.filename_existed = set()

    def record_data(self, filename, content):
        if filename not in self.filename_existed:
            self.filename_existed.add(filename)
            with open(f'{self.root}/{filename}', 'a') as file:
                file.write('\n')
                time_stamp = time.strftime('[%d_%H_%M_%S]',time.localtime(time.time())) 
                file.write(f'{time_stamp} ========================================NEW========================================\n')
        
        with open(f'{self.root}/{filename}', 'a') as file:
            if isinstance(content, list):
                for item in content:
                    file.write(f'{item}\n')
            else:
                file.write(f'{content}\n')

class json_data_recorder:
    def __init__(self, filename, dir_path = 'data_records'):
        self.data_dict = {}
        self.dir_path = str(Path(__file__).parent) + f'/{dir_path}'
        self._set_record_filename(filename)
        
    def _set_record_filename(self, filename='data_record.json'):
        self.record_name = filename
        os.mkdir(self.dir_path) if not os.path.exists(self.dir_path) else None
        self.file_path = self.dir_path + f'/{filename}'

    def add_record(self, name, data):
        if name not in self.data_dict:
            self.data_dict[name] = []
        if data is not None:
            self.data_dict[name].append(data)

    def save(self):
        data = []
        
        if os.path.exists(self.file_path):
            with open(self.file_path, 'r') as f:
                data = json.load(f)
        print(f'==> save data to {self.file_path}')
        with open(self.file_path, 'w') as f:
            json.dump(data + [self.data_dict], f, indent=4) 


def get_args():
    parser = argparse.ArgumentParser()
    
    # parser.add_argument("--expected_batchsize", help = "expected_batchsize", type=int, default=100, required=True)
    # parser.add_argument("--epoch", help = "epoch", type=int, default=50, required=True)
    parser.add_argument("--eps", help = "eps", type=float, default=8.8, required=True)
    parser.add_argument("--log_dir", help = "log directory", type=str, default='logs', required=True)
    parser.add_argument("--lr", help = "learing rate", type=float, default=0.001, required=True)
    parser.add_argument("--C", help = "clipping threshold", type=float, default=1, required=True)
    parser.add_argument("--seed", help = "seed", type=int, default=1, required=True)
    parser.add_argument("--seed_part", help = "seed", type=int, default=1, required=True)
    parser.add_argument("--dataset", help = "dataset", type=str, default='nothing', required=True)
    parser.add_argument("--adv_mode", help = "adversary mode", type=str, default='nothing', required=True)

    return parser.parse_args()



def get_seed_store_path(file_name):
    this_file_path = Path(__file__).parent
    seed_store_path = this_file_path / f'seed_store'
    if not seed_store_path.exists():
        os.mkdir(seed_store_path)
    store_file_path = seed_store_path / f'seed_part_{file_name}.pt'
    return store_file_path

def check_seed_part(file_name):
    '''check the seed_part.pt file, where is the last seed ends'''
    store_file_path = get_seed_store_path(file_name)

    if store_file_path.exists():
        seed_info = torch.load(store_file_path)
    else:
        seed_info = -1
        torch.save(seed_info, store_file_path)

    return seed_info + 1
def save_seed_part(file_name):
    '''check the seed_part.pt file, where is the last seed ends'''
    store_file_path = get_seed_store_path(file_name)
    seed_info = torch.load(store_file_path)
    torch.save(seed_info + 1, store_file_path)




def setup_seed(seed):
    print('==> Setting seed = ', seed)
    
    np.random.seed(seed)
    random.seed(seed)
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def read_yaml():
    config_data = None
    with open('config.yaml', 'r') as f:
        config_data = yaml.load(f.read(), Loader=yaml.FullLoader)
    # print(config_data)
    return config_data

def load_in_or_not():
    current_path = Path(__file__).parent.parent
    '''check if the is_in_or_not.pt file exists'''
    if not (current_path / 'is_in_or_not.pt').exists():
        raise Exception('is_in_or_not.pt not exists')
    is_in_or_not = torch.load('is_in_or_not.pt')

    class in_or_not_retriver():
        def __init__(self, is_in_or_not):
            
            self.is_in_or_not = is_in_or_not
            self.index = 0
            self.length = len(is_in_or_not)
            assert self.length > 0, 'is_in_or_not.pt is empty'

        def the_next(self):
            data = self.is_in_or_not[self.index % self.length]
            self.index += 1
            return data

    return in_or_not_retriver(is_in_or_not)


def ntb_distribution(eta, gamma):
    k_infi  = 100000
    prob_list = [0]
    if eta == 0:
        for k in range(1, k_infi):
            prob_list.append(
                (1 - gamma)**k / k / np.log(1 / gamma)
            )
        EK = (1 / gamma - 1) / np.log(1 / gamma)
    else:
        prob_list.append(
                (1 - gamma) / (gamma**(-eta) - 1) * eta
            )
        
        for k in range(2, k_infi):
            prob_list.append(
                    prob_list[-1] * (1 - gamma) * (k - 1 + eta) / k
            )

        EK = eta * (1 - gamma) / gamma / (1 - gamma**eta)

    return prob_list, EK