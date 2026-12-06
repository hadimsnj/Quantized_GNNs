import math

import torch
from torch import nn


class GraphConvolution(nn.Module):
    """out = adj @ (x @ W) + b"""

    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, adj):
        support = torch.mm(x, self.weight)
        output = torch.spmm(adj, support) if adj.is_sparse else torch.mm(adj, support)
        if self.bias is not None:
            output = output + self.bias
        return output

    def __repr__(self):
        return f"{self.__class__.__name__} ({self.in_features} -> {self.out_features})"


class GCN(nn.Module):

    def __init__(self, nfeat, nhid, nclass, dropout, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(GraphConvolution(nfeat, nhid))
        for _ in range(num_layers - 2):
            self.layers.append(GraphConvolution(nhid, nhid))
        self.layers.append(GraphConvolution(nhid, nclass))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, adj):
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            if i != len(self.layers) - 1:
                x = torch.relu(x)
                x = self.dropout(x)
        return torch.log_softmax(x, dim=1)
