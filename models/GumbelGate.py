# models/GumbelGate.py
# Gumbel-Sigmoid gate utilities and simple gate module

import torch
import torch.nn as nn
import torch.nn.functional as F

def sample_gumbel(shape, eps=1e-20, device='cpu'):
    U = torch.rand(shape, device=device)
    return -torch.log(-torch.log(U + eps) + eps)

def gumbel_sigmoid_sample(logits, tau=1.0, hard=False, eps=1e-10):
    """
    logits: tensor (p,)
    returns: sample in (0,1) approximating Bernoulli, with straight-through if hard True
    """
    g = sample_gumbel(logits.shape, device=logits.device)
    y = torch.sigmoid((logits + g) / (tau + eps))
    if hard:
        y_hard = (y > 0.5).float()
        y = (y_hard - y).detach() + y
    return y

class GateLayer(nn.Module):
    """
    Simple gate layer that holds learnable logits for each feature.
    Returns sampled gate or deterministic sigmoid depending on sample flag.
    """
    def __init__(self, n_features, init_logits=None):
        super().__init__()
        if init_logits is None:
            # initialize slightly positive so gates start partially open
            self.logits = nn.Parameter(torch.zeros(n_features) + 0.2)
        else:
            self.logits = nn.Parameter(torch.tensor(init_logits, dtype=torch.float32))

    def forward(self, sample=True, tau=1.0, hard=False):
        if sample:
            return gumbel_sigmoid_sample(self.logits, tau=tau, hard=hard)
        else:
            return torch.sigmoid(self.logits)



