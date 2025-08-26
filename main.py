import torch
import privacy.accounting_analysis as pa
import privacy.handler as ph
from workhorse import utils
from workhorse import trainer
import dataset_load
import numpy as np

if __name__ == '__main__':
    args = utils.get_args()
    config = utils.read_yaml()
    utils.setup_seed(args.seed)

    assert args.adv_mode in ['ntnv_img', 'ntnv_malg', 'ntcv', 'etcv'], args.adv_mode
    
    ''' dataset model handler '''
    dms = dataset_load.load_dataset(args)

    ''' model and loaders '''
    tr_dataset, _, te_dataset = dms.get_all_dataset()
    
    ''' create new loader for our training '''
    tr_loader = ph.adv_loader(
        tr_dataset, 
        config['batchsize_train'], 
        worker_num = config['worker_num']
    )
    te_loader = ph.privatized_loader(
        te_dataset, 
        config['batchsize_test'], 
        worker_num = config['worker_num']
    )

    ''' compute dp noise '''
    config['q'] = config['batchsize_train'] / len(tr_dataset)
    sigma = config['sigma'] = pa.get_std(
        q = config['q'], 
        EPOCH = config['EPOCH'], 
        epsilon = args.eps, 
        delta = 1 / len(tr_dataset)**1.1, 
        verbose = True
    )
    
    ''''''
    ntb_probs, EK = utils.ntb_distribution(eta = 1, gamma = 1e-3)
    print(f'==> EK: {EK}')

    seed_interval_length = 500
    seed_part_store_name = f'D{args.dataset}_B{args.seed}_P{args.seed_part}_I{seed_interval_length}_A{args.adv_mode}'
    seed_start = utils.check_seed_part(seed_part_store_name)

    s_start = (args.seed_part - 1) * seed_interval_length + seed_start
    s_end = args.seed_part * seed_interval_length
    if s_start >= s_end:
        print(f'==> seed part {args.seed_part} is done')
        exit()

    in_or_not_retriver = utils.load_in_or_not()
    for cur_seed_hyper_run in range( s_start, s_end ):  
        ''' set the differenting data is in or not for this hyper run '''
        differing_data_is_in = int(in_or_not_retriver.the_next()) == 1
        config['differing_data_is_in'] = differing_data_is_in

        config['cur_seed_hyper_run'] = cur_seed_hyper_run
        utils.setup_seed( cur_seed_hyper_run + int(np.random.randint(0, 100000)) )
        # print(f'\n\n==> current seed: {cur_seed_hyper_run}\n\n')

        running_numbers = int( np.random.choice(len(ntb_probs), size = 1, p = ntb_probs) )
        config['running_numbers'] = running_numbers

        '''model optimizer'''
        model = dms.model(num_of_classes = dms.num_of_classes).to(dms.device)
        ''''''
        # opt = torch.optim.SGD(model.parameters(), lr = args.lr)
        opt = torch.optim.Adam

        task = trainer.train_master(
            train_related = {
                'model': model,
                'tr_loader': tr_loader,
                'v_loader': None,
                'te_loader': te_loader,
                'opt': opt,
                'EPOCH': config['EPOCH'],
                'device': dms.device,
                'loss_metric': dms.loss_metric,
            },
            config_related = {
                'args': args,
                'config': config,
            }, 
            
        )   

        task.run()
        utils.save_seed_part(seed_part_store_name)  