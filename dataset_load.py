


def load_dataset(args):
    dms = None
    if args.dataset == 'cifar10':
        import dataset.cifar10 as dms
    elif args.dataset == 'svhn':
        import dataset.svhn as dms
    elif args.dataset == 'mnist':
        import dataset.mnist as dms
    elif args.dataset == 'fmnist':
        import dataset.fmnist as dms 
    elif args.dataset == 'cifar10_svhn':
         import dataset.cifar10_svhn as dms 
    elif args.dataset == 'fmnist_mnist':
         import dataset.fmnist_mnist as dms 
    else:
        raise Exception('dataset not found')

    return dms
    