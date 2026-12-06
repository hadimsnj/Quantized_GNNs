import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.utils import softmax as edge_softmax


# ---------------------------------------------------------------------------
# Attention helpers (shared by the float, PTQ, QAT and PACT/LSQ GAT layers)
# ---------------------------------------------------------------------------
def get_edges(adj):
    """Return (row, col) of the non-zero entries of adj (row = target node, col = source node)."""
    if adj.is_sparse:
        idx = adj.coalesce().indices()
        return idx[0], idx[1]
    return adj.nonzero(as_tuple=True)


def compute_attention(support, row, col, att_src, att_dst, heads, out_features, negative_slope=0.2):
    """support: [N, heads*out]  ->  h: [N, heads, out], alpha: [E, heads]"""
    N = support.size(0)
    h = support.view(N, heads, out_features)

    a_src = (h * att_src.unsqueeze(0)).sum(dim=-1)   # [N, heads]
    a_dst = (h * att_dst.unsqueeze(0)).sum(dim=-1)   # [N, heads]

    e = F.leaky_relu(a_src[col] + a_dst[row], negative_slope)
    alpha = edge_softmax(e, row, num_nodes=N)
    return h, alpha


def aggregate(h, alpha, row, col, concat=True):
    """h: [N, heads, out], alpha: [E, heads]  ->  [N, heads*out] (concat) or [N, out] (mean)"""
    N, heads, out_features = h.shape
    msg = h[col] * alpha.unsqueeze(-1)
    out = torch.zeros_like(h).index_add(0, row, msg)
    if concat:
        return out.reshape(N, heads * out_features)
    return out.mean(dim=1)


# ---------------------------------------------------------------------------
# Graph attention layer and model
# ---------------------------------------------------------------------------
class GraphAttentionLayer(nn.Module):

    def __init__(self, in_features, out_features, heads=1, concat=True,
                 dropout=0.0, negative_slope=0.2, bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope

        self.weight = nn.Parameter(torch.FloatTensor(in_features, heads * out_features))
        self.att_src = nn.Parameter(torch.FloatTensor(heads, out_features))
        self.att_dst = nn.Parameter(torch.FloatTensor(heads, out_features))
        self.att_dropout = nn.Dropout(p=dropout)

        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(heads * out_features if concat else out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        row, col = get_edges(adj)
        support = torch.mm(x, self.weight)
        h, alpha = compute_attention(support, row, col, self.att_src, self.att_dst,
                                     self.heads, self.out_features, self.negative_slope)
        alpha = self.att_dropout(alpha)
        output = aggregate(h, alpha, row, col, self.concat)
        if self.bias is not None:
            output = output + self.bias
        return output

    def __repr__(self):
        return (f"{self.__class__.__name__} ({self.in_features} -> "
                f"{self.out_features} x {self.heads} heads)")


class GAT(nn.Module):

    def __init__(self, nfeat, nhid, nclass, dropout, num_layers=2, heads=8):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(GraphAttentionLayer(nfeat, nhid, heads=heads, concat=True, dropout=dropout))
        for _ in range(num_layers - 2):
            self.layers.append(GraphAttentionLayer(nhid * heads, nhid, heads=heads, concat=True, dropout=dropout))
        self.layers.append(GraphAttentionLayer(nhid * heads, nclass, heads=1, concat=False, dropout=dropout))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, adj):
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            if i != len(self.layers) - 1:
                x = torch.relu(x)
                x = self.dropout(x)
        return torch.log_softmax(x, dim=1)
