                    
import enum
import torch
import time
from tqdm import tqdm
import random
import torchvision
import torchvision.transforms as T
from functorch import make_functional_with_buffers
from functorch import vmap, grad
from copy import deepcopy
import os
import numpy as np
import math
import logging
import json
from pathlib import Path

''' '''
from workhorse import utils


class Phase(enum.Enum):
    TRAIN = enum.auto()
    VAL = enum.auto()
    TEST = enum.auto()
    PHASE_to_PHASE_str = { TRAIN: "Training", VAL: "Validation", TEST: "Testing"}

class train_master:
    def __init__(self, *, 
                train_related,
                config_related
                ):
        ''''''
        self.model = train_related['model']
        self.opt_func = train_related['opt']

        ''''''
        self.tr_loader, self.v_loader, self.te_loader = train_related['tr_loader'], train_related['v_loader'], train_related['te_loader']
        self.device = train_related['device']
        self.loss_metric = train_related['loss_metric']
        
        ''''''
        self.args = config_related['args']
        self.config = config_related['config']
        self.std = self.config['sigma']
        
        ''''''
        self.record_data_type = 'weighted_recall'

        self.ini_obs_recorder()
        for x, target in self.tr_loader:
            self.x, self.target = x.to(self.device), target.to(self.device).reshape(-1, 1)
            break
        for x_te, target_tr in self.te_loader:
            self.x_te, self.target_te = x_te.to(self.device), target_tr.to(self.device).reshape(-1, 1)
            break

        # self.C = float(self.args.C) / 1.0
        # self.lr = float(self.args.lr) / 1.0

    def init_setup(self):
        
        ''' randomize C and lr to simulate the hyperparameter search '''
        self.C = self.args.C * np.random.uniform(0.1, 5)
        self.lr = self.args.lr * np.random.uniform(0.1, 5)

        self.model.init_model()
        self.opt = self.opt_func(self.model.parameters(), lr = self.lr)

        self.func_model, self.func_param, self.func_buffer = make_functional_with_buffers(deepcopy(self.model), disable_autograd_tracking=True)
        # self.grad_momentum = [ torch.zeros_like(p.data) if p.requires_grad else None for p in self.model.parameters()]  

        print(f'{"="*40}\n')

        ''' prepare for process logging '''
        self.is_info_initialized = False
        self.init_log(
            dir = self.args.log_dir, 
            file_name = f'log_{self.args.dataset}_eps{self.args.eps}_A{self.args.adv_mode}'
        )

        self.args.tr_dataset_size = len(self.tr_loader.dataset)
        self.args.te_dataset_size = len(self.te_loader.dataset)
        para_info, self.args.num_params = utils.show_param(self.model)
        self.write_log( para_info, verbose=False) 

        arg_info = self._arg_readable(self.args)
        self.write_log(f'{arg_info}')

        config_info = self._arg_readable(self.config)
        self.write_log(f'{config_info}')
        # self.write_log( f'dataset: {self.args.dataset}' )

        self.current_obs = []
        # self.ini_obs_recorder()

    def ini_obs_recorder(self):
        ''' obs data recorder template'''
        self.obs_recorder = utils.json_data_recorder(f'obs_{self.args.dataset}_eps{self.args.eps}_A{self.args.adv_mode}_SP{self.args.seed_part}.json', f'obs_records_A{self.args.adv_mode}')
        self.obs_recorder.add_record('base_seed-cur_seed_hyper_run-is_in', self.args.seed)
        self.obs_recorder.add_record('base_seed-cur_seed_hyper_run-is_in', self.config['cur_seed_hyper_run'])
        self.obs_recorder.add_record('base_seed-cur_seed_hyper_run-is_in', self.config['differing_data_is_in'])
        self.obs_recorder.add_record('dataset', self.args.dataset)
        self.obs_recorder.add_record('eps', self.args.eps)
        self.obs_recorder.add_record('q', self.config['q'])
        self.obs_recorder.add_record('sigma', self.config['sigma'])
        self.obs_recorder.add_record('running_numbers', self.config['running_numbers'])
        
        # self.obs_recorder.add_record('cur_seed_hyper_run', self.config['cur_seed_hyper_run'])

        self.best_score = None
        self.obs_for_best_score = []
        # self.current_obs = None

    def _arg_readable(self, arg):
        if not isinstance(arg, dict):
            arg_dict = vars(self.args)
        else:
            arg_dict = arg
        arg_info = ['args:'] + [f'{key} -- {value}' for key, value in arg_dict.items()]
        arg_info = f'\n{"="*40}\n' + '\n'.join(arg_info) + f'\n{"="*40}\n'
        return arg_info

    def init_log(self, dir = 'logs', file_name = 'log'):
        self.is_info_initialized = True

        dir_path = str(Path(__file__).parent) + f'/logs'
        file_name = dir_path + f'/{file_name}.txt'

        folders = os.listdir( str(Path(__file__).parent) )
        # print(f'folders: {folders}')
        if dir not in folders:
            os.makedirs(dir_path, exist_ok = False)
        # print('==> log file name is at: ', file_name)
        logging.basicConfig(
            filename = file_name, 
            filemode = 'a',
            datefmt = "%H:%M:%S", 
            level = logging.INFO,
            format = '%(asctime)s[%(levelname)s] ~ %(message)s'
        )
        self.write_log('\n\n' + "VV" * 40 + '\n' + " " * 37 + 'NEW LOG\n' + "^^" * 40)  
    
    def write_log(self, info = None, c_tag = None, verbose = True):
        if not self.is_info_initialized:
            self.init_log()
            self.is_info_initialized = True
        if verbose:
            print(str(info))
        if c_tag is not None:
            logging.info(str(c_tag) + ' ' + str(info))
        else:
            logging.info(str(info))

    def run(self):
        running_number = self.config['running_numbers']
        # running_number = min( self.config['running_numbers'], 100 )
        # print(f'==> running_number: {running_number}')

        for _ in range(running_number):
            ''''''
            self.init_setup()

            ''''''
            self.one_run()

            ''' update best_score and obs_for_best_score '''
            self.eva_score()

            ''''''

        self.obs_recorder.add_record('C', self.C)
        self.obs_recorder.add_record('best_score', self.best_score)
        self.obs_recorder.add_record('obs_for_best_score', self.obs_for_best_score)
        # print(f'data_dict:{ self.obs_recorder.data_dict}')
        self.obs_recorder.save()

    def eva_score(self):

        def metric_when_val_controlled(loader):
            metrics = utils.ClassificationMetrics(num_classes = self.model.num_of_classes)
            metrics.num_images = metrics.loss = 0 
            self.model.train(False)

            def per_forward(model_para, buffers, x):
                x = x.unsqueeze(0)
                predictions = self.func_model(model_para, buffers, x)
                ''' only use the first node's prediction '''
                # predictions = predictions[:1]
                return predictions

            def manual_forward(x, targets):
                # print(f'==> x shape: {x.shape}, edge_index shape: {edge_index.shape}, targets shape: {targets.shape}')
                out = vmap(per_forward, in_dims=(None, None, 0) )(self.func_param, self.func_buffer, x)
                # print(f'==> out shape: {out.shape}, targets shape: {targets.shape}')
                out = out[:,0,:]

                loss = self.loss_metric(out, targets.reshape(-1))
                return loss, out
            x, targets = self.x[-1:].to(self.device), self.target[-1:].to(self.device).reshape(-1, 1)
            loss, out = manual_forward(x, targets)
            metrics.batch_update(loss.to(self.device), out.to(self.device), targets.to(self.device))

            metrics.loss /= metrics.num_images  
            return metrics              

        if self.args.adv_mode in ['ntnv_img', 'ntnv_malg']:
            the_metric = self.one_epoch(train_or_val = Phase.TEST, loader = self.te_loader)
            ''' the higher the loss, the score is higher '''''
            current_score = float(the_metric.loss)

        elif self.args.adv_mode in ['ntcv', 'etcv']:
            the_metric = metric_when_val_controlled(self.tr_loader)
            ''' the lower the loss, the score is higher '''''
            current_score = -float(the_metric.loss)

        else:
            raise NotImplementedError
        

        current_obs = sum(self.current_obs) / len(self.current_obs)
        print(f'==> current_score: {current_score}')
        print(f'==> current_obs: {current_obs}')

        if self.best_score is None:
            self.best_score = current_score
            self.obs_for_best_score = current_obs

        ''' choose the best, if loss, smaller is better, if acc, larger is better'''
        if current_score > self.best_score:
            self.best_score = current_score
            self.obs_for_best_score = current_obs

        self.obs_recorder.add_record('current_score', current_score)
        self.obs_recorder.add_record('current_obs', current_obs)

    def one_run(self):
        
        start_time = time.time()
        for epoch in range(self.config['EPOCH']):
            self.write_log(f'\nEpoch: [{epoch}] '.ljust(11) + '#' * 35)

            ''' training '''
            assert self.tr_loader is not None
            _ = self.one_epoch(train_or_val = Phase.TRAIN, loader = self.tr_loader)


        ''' ending '''
 
        self.write_log(f'\n\n=> TIME for ALL: {time.time() - start_time:.2f}  secs')


    def _clear_loader(self):
        ''' when persistent worker enabled, this following allows the worker to be terminated '''
        if self.tr_loader is not None and self.tr_loader._iterator is not None:
            self.tr_loader._iterator._shutdown_workers()
            # del self.tr_loader._iterator
        if self.v_loader is not None and self.v_loader._iterator is not None:
            self.v_loader._iterator._shutdown_workers()
            # del self.v_loader._iterator
        if self.te_loader is not None and self.te_loader._iterator is not None:
            self.te_loader._iterator._shutdown_workers()
            # del self.te_loader._iterator

    def one_epoch(self, train_or_val, loader):
        metrics = utils.ClassificationMetrics(num_classes = self.model.num_of_classes)
        metrics.num_images = metrics.loss = 0 
        is_training = train_or_val is Phase.TRAIN
        self.model.train(is_training)

        ''' per example method '''
        def compute_loss(model_para, buffers, x, targets):
            # print(f'==> x shape: {x.shape}, targets shape: {targets.shape}')
            x, targets = x.unsqueeze(0), targets.unsqueeze(0)
            predictions = self.func_model(model_para, buffers, x)
            # print(f'==> predictions shape: {predictions.shape}')
            # print(f'==> x shape: {x.shape}, targets shape: {targets.shape}')
            ''' only use the first node's prediction '''
            # predictions, targets = predictions[:1], targets[:1]
            loss = self.loss_metric(predictions, targets.flatten()) #* inputs.shape[0]
            return loss
        def per_forward(model_para, buffers, x):
            x = x.unsqueeze(0)
            predictions = self.func_model(model_para, buffers, x)
            ''' only use the first node's prediction '''
            # predictions = predictions[:1]
            return predictions

        def manual_forward(x, targets):
            # print(f'==> x shape: {x.shape}, edge_index shape: {edge_index.shape}, targets shape: {targets.shape}')
            out = vmap(per_forward, in_dims=(None, None, 0) )(self.func_param, self.func_buffer, x)
            # print(f'==> out shape: {out.shape}, targets shape: {targets.shape}')
            out = out[:,0,:]
            # targets = targets[:,0]
            # print(f'==> out shape: {out.shape}, targets shape: {targets.shape}')
            loss = self.loss_metric(out, targets.reshape(-1))
            return loss, out

        s = time.time()
        if is_training: 
            print(f'==> have {len(loader)} iterations in this epoch')
            
            x, targets = self.x, self.target


            self.opt.zero_grad()  # Clear gradients.
            per_grad = vmap( grad(compute_loss), in_dims=(None, None, 0, 0) )(self.func_param, self.func_buffer, x, targets)

            self.other_routine(per_grad)
            ''' forward to get loss'''
            loss, out = manual_forward(x, targets)
            metrics.batch_update(loss.to(self.device), out.to(self.device), targets.to(self.device))
            
        else:
            x, targets = self.x_te, self.target_te
            loss, out = manual_forward(x, targets)
            metrics.batch_update(loss.to(self.device), out.to(self.device), targets.to(self.device))

        metrics.loss /= metrics.num_images
        self.write_log(f'    {train_or_val}: {time.time()-s:.3f} S, {self.record_data_type} = {float(metrics.__getattr__(self.record_data_type))*100:.2f}%')

        return metrics


    def other_routine(self, per_grad):
        '''grad preparation'''

        if self.args.adv_mode == 'ntnv_img':
            '''fetch/form the canary grad'''
            # canary_grad = [p[-1] for p in per_grad]
            pass
        elif self.args.adv_mode == 'ntnv_malg':
            '''dirac mal grad'''
            for index, p in enumerate(per_grad):
                if index == 0: 
                    canary = torch.zeros_like(per_grad[index][-1]).flatten()
                    canary[-1] = 1
                    per_grad[index][-1] = canary.reshape(per_grad[index][-1].shape)
                else:
                    per_grad[index][-1] = torch.zeros_like(per_grad[index][-1])
        elif self.args.adv_mode == 'ntcv':
            pass
        elif self.args.adv_mode == 'etcv':
            for index, p in enumerate(per_grad):
                per_grad[index][:-1] = torch.zeros_like(per_grad[index][:-1])
        else:
            raise NotImplementedError

        ''' make the last grad has norm = C'''
        tmp_norm = 0
        for p in per_grad: tmp_norm += torch.norm(p[-1])**2
        tmp_norm = tmp_norm**0.5
        for index, p in enumerate(per_grad):
            per_grad[index][-1] = per_grad[index][-1] * self.C / tmp_norm
        canary_grad = [p[-1] for p in per_grad]

        # per_grad_norm = self._compute_per_grad_norm(per_grad)
        # print(f'==> after per_grad_norm: {per_grad_norm}')

        test = np.random.rand()
        if self.config['differing_data_is_in']:
            if test < self.config['q']:
                ''' keep the last grad '''
                # print(f'==> canary YES')
                pass
            else:
                ''' remove the last grad '''
                # print(f'==> canary NOT')
                per_grad = [p[:-1] for p in per_grad]
        else:
            per_grad = [p[:-1] for p in per_grad]

        per_grad = self.clip_per_grad(per_grad)
        ''' forming gradients'''
        for p_model, p_per in zip(self.model.parameters(), per_grad):
            p_model.grad = ( 
                            torch.sum(p_per, dim=0) +
                            torch.randn_like(p_model.data) * self.std * self.C
                            ) 

        '''form observation '''
        inner_product = 0
        for p_model, p_per, p_canary in zip(self.model.parameters(), per_grad, canary_grad):
            inner_product +=  float( torch.sum(p_model.grad * p_canary) )
        inner_product = inner_product / (self.C)**2
        self.current_obs.append(inner_product)

        self.model_update()
    
    def model_update(self):
        '''update parameters'''
        self.opt.step()  
        ''' copy parameters to worker '''
        for p_model, p_worker in zip(self.model.parameters(), self.func_param):
            p_worker.copy_(p_model.data)
    
    def clip_per_grad(self, per_grad):
        per_grad = list(per_grad)
        per_grad_norm = self._compute_per_grad_norm(per_grad) + 1e-7
        # print(f'==> per_grad_norm shape: {per_grad_norm.shape}')
        # print(f'==> per_grad_norm: {per_grad_norm}')

        ''' clipping/normalizing '''
        multiplier = torch.clamp(self.C / per_grad_norm, max = 1)
        for index, p in enumerate(per_grad):
            # pass
            ''' normalizing '''
            # per_grad[index] = p * self._make_broadcastable(self.args.C / per_grad_norm, p) 
            ''' clipping '''
            per_grad[index] = p * self._make_broadcastable( multiplier, p ) 
        return per_grad

    def _compute_per_grad_norm(self, iterator, which_norm = 2):
        ''''''

        '''another memory efficient way, add up'''
        per_grad_norm = 0
        for p in iterator:
            n_sample = p.shape[0]
            per_grad_norm += torch.norm(p.view(n_sample, -1), dim = 1, p = which_norm)**2
        per_grad_norm = per_grad_norm**0.5
        return per_grad_norm
    
    def _make_broadcastable(self, tensor_to_be_reshape, target_tensor):
        broadcasting_shape = (-1, *[1 for _ in target_tensor.shape[1:]])
        return tensor_to_be_reshape.reshape(broadcasting_shape)

