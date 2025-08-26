import torch
from torch.utils.data import DataLoader
import numpy as np

class PoissonSampler(torch.utils.data.Sampler):
    def __init__(self, num_examples, batch_size):
        # super().__init__()
        self.inds = np.arange(num_examples)
        self.batch_size = batch_size
        self.num_batches = int(np.ceil(num_examples / batch_size))
        self.sample_rate = self.batch_size / (1.0 * num_examples)
        
    def __iter__(self):
        # select each data point independently with probability `sample_rate`
        for i in range(self.num_batches):
            batch_idxs = np.random.binomial(n=1, p=self.sample_rate, size=len(self.inds))
            batch = self.inds[batch_idxs.astype(np.bool)]
            np.random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.num_batches

class FixedSizeSampler(PoissonSampler):
    def __iter__(self):
        # select each data point independently with probability `sample_rate`
        for i in range(self.num_batches):
            # batch_idxs = np.random.choice(self.inds, size = self.batch_size, replace = False)
            batch = np.random.choice(self.inds, size = self.batch_size, replace = False)
            np.random.shuffle(batch)
            yield batch

class adv_FixedSizeSampler(PoissonSampler):
    def __iter__(self):    
        for i in range(self.num_batches):
            # batch_idxs = np.random.choice(self.inds, size = self.batch_size, replace = False)
            batch = np.random.choice(self.inds, size = self.batch_size, replace = False)
            np.random.shuffle(batch)

            batch = batch.tolist()

            ''''''
            batch.append(-1)
            
            ''''''
            batch = np.array(batch)

            yield batch

def privatized_loader(train_dataset, expected_batchsize, worker_num = 4):
    '''poisson sampling'''
    # return DataLoader(
    #     dataset = train_dataset,
    #     batch_sampler = PoissonSampler(len(train_dataset), expected_batchsize),
    #     num_workers = worker_num,
    #     pin_memory = True,
    # )

    return DataLoader(
        dataset = train_dataset,
        batch_sampler = FixedSizeSampler(len(train_dataset), expected_batchsize),
        num_workers = worker_num,
        pin_memory = True,
    )


def adv_loader(train_dataset, expected_batchsize, worker_num = 4):
    '''poisson sampling'''
    # return DataLoader(
    #     dataset = train_dataset,
    #     batch_sampler = PoissonSampler(len(train_dataset), expected_batchsize),
    #     num_workers = worker_num,
    #     pin_memory = True,
    # )

    return DataLoader(
        dataset = train_dataset,
        batch_sampler = adv_FixedSizeSampler(len(train_dataset), expected_batchsize),
        num_workers = worker_num,
        pin_memory = True,
    )