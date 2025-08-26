import torch
import numpy as np
from workhorse import utils

utils.setup_seed(10000)

def generate_in_or_not(samples = int(1e7)):
    ''' generate if the differing data is in or not '''
    in_prob = 0.5
    rand =  torch.rand(samples)
    is_in_or_not = torch.zeros(samples)
    is_in_or_not[rand > in_prob] = 1

    '''save to pt file'''
    torch.save(is_in_or_not, 'is_in_or_not.pt')


if __name__ == "__main__":
    generate_in_or_not()
# differing_data_is_in = np.random.rand() > 0.5
# print(f'==> differing_data_is_in: {differing_data_is_in}')
# config['differing_data_is_in'] = differing_data_is_in