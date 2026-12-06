import numpy as np
import scipy.sparse as sp
import torch
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid, Amazon

PLANETOID = ('Cora', 'Citeseer', 'Pubmed')
AMAZON = ('Computers', 'Photo')
DATASETS = PLANETOID + AMAZON


def load_graph(name, root="./data", split="full"):
    """Return (pyg_dataset, graph) where graph carries train/val/test masks."""
    assert name in DATASETS, f"Unknown dataset {name}; choose from {DATASETS}"

    if name in PLANETOID:
        dataset = Planetoid(root=root, name=name, split='random' if split == "semi" else 'public')
        # graph = dataset[0]
    else:
        dataset = Amazon(root=root, name=name)
        # graph = T.RandomNodeSplit(num_val=0.1, num_test=0.2)(dataset[0])
    graph = dataset[0]

    if split == "full":
        graph = T.RandomNodeSplit(num_val=0.2, num_test=0.2)(graph)   # rest (60%) is train
    elif name in AMAZON:
        graph = T.RandomNodeSplit(num_val=0.1, num_test=0.2)(graph)
    return dataset, graph


def normalize_adj(adj):
    """Symmetric normalisation D^-1/2 A D^-1/2."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    return torch.sparse_coo_tensor(indices, values, torch.Size(sparse_mx.shape))


def load_data(name="Cora", root="./data", split="full"):
    """Return (adj_norm, features, labels, train_mask, val_mask, test_mask).

    adj_norm is the sparse, self-looped, symmetrically normalised adjacency used by GCN/GAT.
    """
    _, graph = load_graph(name, root, split)
    print(graph)

    n = graph.num_nodes
    row, col = graph.edge_index.numpy()
    adj = sp.coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n))
    adj_norm = sparse_mx_to_torch_sparse_tensor(normalize_adj(adj + sp.eye(n)))

    return adj_norm, graph.x, graph.y, graph.train_mask, graph.val_mask, graph.test_mask
