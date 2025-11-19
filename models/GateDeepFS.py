# models/GateDeepFS.py
# Main GateDeepFS model: gate layer + encoder + classifier
import torch
import torch.nn as nn
import torch.nn.functional as F
from .GumbelGate import GateLayer, gumbel_sigmoid_sample

class GateDeepFS(nn.Module):
    def __init__(self, n_features, hidden_dims=(256,128), n_classes=2, init_gate_logits=None, dropout=0.3):
        super().__init__()
        self.n_features = n_features
        self.gate = GateLayer(n_features, init_logits=init_gate_logits)
        # simple MLP encoder
        dims = [n_features] + list(hidden_dims)
        layers = []
        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            layers.append(nn.BatchNorm1d(dims[i+1]))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Linear(dims[-1], n_classes)

        # optional learned prior weights (multiplicative, initialized neutral)
        self.prior_scale = nn.Parameter(torch.ones(n_features))

    def forward(self, x, sample_gate=True, tau=1.0, hard=False):
        """
        x: (batch, n_features)
        returns logits, gate_values (deterministic sigmoid of logits)
        """
        # sample gate (stochastic) for training; deterministic when sample_gate=False
        if sample_gate:
            g = gumbel_sigmoid_sample(self.gate.logits, tau=tau, hard=hard)
        else:
            g = torch.sigmoid(self.gate.logits).to(x.device)

        # combine with learned prior scale (sigmoid to keep in (0,1))
        prior = torch.sigmoid(self.prior_scale)
        g_weighted = g * prior  # (n_features,)

        # apply gate multiplicatively (broadcast)
        xg = x * g_weighted.unsqueeze(0)

        z = self.encoder(xg)
        logits = self.classifier(z)
        return logits, g_weighted.detach()

    def get_gate_values(self):
        with torch.no_grad():
            return torch.sigmoid(self.gate.logits).cpu().numpy()

    def get_prior_values(self):
        with torch.no_grad():
            return torch.sigmoid(self.prior_scale).cpu().numpy()

