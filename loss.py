import torch

#general method to be called
def create_loss_func(tag):
    if   tag == "l1": return torch.nn.L1Loss()
    elif tag == "l2": return torch.nn.MSELoss()
    elif tag == "ce": return torch.nn.CrossEntropyLoss()
    else: assert False, "[erro] unknown loss tag"

print("[ ok ] module 'loss'")