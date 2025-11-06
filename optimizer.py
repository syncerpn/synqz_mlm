import torch.optim as optim

def create_optimizer(all_params, args):
	algo = args.optimizer
	if algo == "sgd_m": return optim.SGD(all_params, lr=args.lr, momentum=0.9, weight_decay=0)
	elif algo == "adam": return optim.Adam(all_params, lr=args.lr, weight_decay=0)
	else: assert False, "[erro] unknown optimizer"

print("[ ok ] module 'optimizer'")