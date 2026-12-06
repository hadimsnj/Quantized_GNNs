"""Shared training utilities + float GCN/GAT training script.

    python train.py --model gcn --save
    python train.py --model gat --datasets Cora Citeseer
"""
import argparse
import copy
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.optim as optim

from dataset import DATASETS, AMAZON, load_data
from gat import GAT
from gcn import GCN

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
criterion = torch.nn.CrossEntropyLoss()

MODELS_DIR = "./models"
WEIGHTS_DIR = "./csrData"
LOG_DIR = "./logs"


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def get_params(model_name, dataset, qat=False):
    """Hyper-parameters for a model/dataset pair. QAT runs use longer patience on the larger graphs."""
    params = {
        'seed': 42,
        'epochs': 200,
        'lr': 0.01 if model_name == 'gcn' else 0.005, #for GCN 0.01, for GAT 0.005
        'weight_decay': 5e-4,
        'hidden': 16,
        'heads': 8,
        'layers': 2,
        'dropout': 0.5,
        'patience': 100,
    }
    if dataset in AMAZON:
        params.update(weight_decay=1e-3, dropout=0.8)
    if qat and dataset in ('Pubmed',) + AMAZON:
        params['patience'] = 100
    return params


def load_dataset(name, split="semi", seed=42):
    """load_data() with every tensor moved to `device`. Seeds first so the split is reproducible."""
    set_seed(seed)
    return tuple(t.to(device) for t in load_data(name, split=split))


def build_model(model_name, nfeat, nclass, params):
    if model_name == 'gcn':
        return GCN(nfeat, params['hidden'], nclass, params['dropout'], num_layers=params['layers'])
    if model_name == 'gat':
        return GAT(nfeat, params['hidden'], nclass, params['dropout'],
                   num_layers=params['layers'], heads=params['heads'])
    raise ValueError(f"Unknown model: {model_name}")


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------
def accuracy(output, labels):
    return (output.argmax(dim=1) == labels).float().sum().item() / labels.size(0)


def train_step(model, optimizer, adj, features, labels, idx_train):
    model.train()
    optimizer.zero_grad()
    output = model(features, adj)
    loss = criterion(output[idx_train], labels[idx_train])
    loss.backward()
    optimizer.step()
    return loss.item(), accuracy(output[idx_train], labels[idx_train])


@torch.no_grad()
def evaluate(model, adj, features, labels, idx):
    """Return (loss, accuracy) on the nodes in idx."""
    model.eval()
    output = model(features, adj)
    return criterion(output[idx], labels[idx]).item(), accuracy(output[idx], labels[idx])


def fit(model, optimizer, adj, features, labels, idx_train, idx_val,
        epochs=200, patience=20, monitor="val_loss", min_delta=0.0, log_every=0, tag=""):
    """Train with early stopping on `monitor` ("val_loss" or "val_acc"); restores the best weights.

    Prints progress every `log_every` epochs (0 = silent). Returns (model, history); history holds
    per-epoch train/val loss and accuracy plus best_epoch, epochs_run and train_time (seconds).
    """
    if monitor not in ("val_loss", "val_acc"):
        raise ValueError("monitor must be 'val_loss' or 'val_acc'")
    lower_is_better = monitor == "val_loss"
    best_metric = float("inf") if lower_is_better else float("-inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    prefix = f"[{tag}] " if tag else ""
    t_start = time.time()

    for epoch in range(epochs):
        train_loss, train_acc = train_step(model, optimizer, adj, features, labels, idx_train)
        val_loss, val_acc = evaluate(model, adj, features, labels, idx_val)
        for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc)):
            history[key].append(value)

        metric = val_loss if lower_is_better else val_acc
        improved = metric < best_metric - min_delta if lower_is_better else metric > best_metric + min_delta
        if improved:
            best_metric = metric
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        stop = patience_counter >= patience
        if log_every and (epoch % log_every == 0 or stop or epoch == epochs - 1):
            print(f"{prefix}Epoch {epoch:03d} | Train Loss {train_loss:.4f} | Train Acc {train_acc:.4f} | "
                  f"Val Loss {val_loss:.4f} | Val Acc {val_acc:.4f} | {time.time() - t_start:.2f}s"
                  + ("  *" if improved else ""))
        if stop:
            if log_every:
                print(f"{prefix}Early stopping at epoch {epoch:03d} (best epoch {best_epoch:03d})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history.update(best_epoch=best_epoch, epochs_run=len(history["val_acc"]), train_time=time.time() - t_start)
    return model, history


def make_optimizer(model, params):
    return optim.Adam(model.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])


def train_float_model(model_name, data, params, monitor="val_loss", log_every=0):
    """Seed, build and train a float GCN/GAT on `data` (the tuple returned by load_dataset).

    Returns (model, history) - see fit().
    """
    adj, features, labels, idx_train, idx_val, _ = data
    set_seed(params['seed'])

    nclass = labels.max().item() + 1
    model = build_model(model_name, features.shape[1], nclass, params).to(device)

    model, history = fit(model, make_optimizer(model, params), adj, features, labels, idx_train, idx_val,
                         epochs=params['epochs'], patience=params['patience'], monitor=monitor,
                         log_every=log_every, tag="float")
    print(f"Total float training time: {history['train_time']:.4f}s")
    return model, history


def fit_and_test(model, data, params, optimizer=None, log_every=0, tag=""):
    """Fine-tune a (quantized) model with early stopping on val accuracy.

    Returns (test_accuracy, history) - see fit().
    """
    adj, features, labels, idx_train, idx_val, idx_test = data
    optimizer = optimizer or make_optimizer(model, params)
    _, history = fit(model, optimizer, adj, features, labels, idx_train, idx_val,
                     epochs=params['epochs'], patience=params['patience'], monitor="val_acc",
                     log_every=log_every, tag=tag)
    return evaluate(model, adj, features, labels, idx_test)[1], history


# ---------------------------------------------------------------------------
# Logging: everything printed also goes to logs/<name>_<timestamp>.txt
# ---------------------------------------------------------------------------
class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def start_log(name, args):
    """Copy all further console output into a new log file and write a run header. Returns its path."""
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"{name}_{datetime.now():%Y%m%d_%H%M%S}.txt")
    log_file = open(path, "w", buffering=1)   # line-buffered: the file is readable while the run is going
    sys.stdout = _Tee(sys.__stdout__, log_file)

    print("=" * 94)
    print(f"Command : python {' '.join(sys.argv)}")
    print(f"Started : {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Device  : {device}")
    print(f"Options : {vars(args)}")
    print(f"Log file: {path}")
    print("=" * 94)
    return path


def result_row(dataset, method, bits, test_acc, history=None, **extra):
    """One line of the end-of-run summary table."""
    row = {"dataset": dataset, "method": method, "bits": bits, "test_acc": f"{test_acc:.4f}"}
    if history is not None:
        row.update(best_val_acc=f"{max(history['val_acc']):.4f}", best_epoch=history["best_epoch"],
                   epochs=history["epochs_run"], time_s=f"{history['train_time']:.2f}")
    row.update(extra)
    return row


def print_summary(rows, started):
    """Print the collected results as an aligned table plus the total run time."""
    print("\n" + "=" * 94)
    print("SUMMARY")
    print("=" * 94)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    widths = {c: max(len(c), *(len(str(row.get(c, "-"))) for row in rows)) for c in columns}
    print("  ".join(c.ljust(widths[c]) for c in columns))
    print("  ".join("-" * widths[c] for c in columns))
    for row in rows:
        print("  ".join(str(row.get(c, "-")).ljust(widths[c]) for c in columns))
    print(f"\nTotal run time: {time.time() - started:.1f}s   Finished: {datetime.now():%Y-%m-%d %H:%M:%S}")


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def save_weights_as_text(tensor, filename):
    with open(filename, 'w') as f:
        np.savetxt(f, tensor.cpu().numpy(), delimiter=', ', newline='\n', fmt='%.15f')
        f.write("\n")


def save_model(model, model_name, dataset):
    """Save the whole model (loaded by ptq.py) and the first two layer weight matrices as text."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    torch.save(model, f"{MODELS_DIR}/{dataset}_{model_name}.pth")

    prefix = dataset if model_name == 'gcn' else f"{dataset}_gat"
    state = model.state_dict()
    save_weights_as_text(state['layers.0.weight'], f"{WEIGHTS_DIR}/{prefix}_weights.txt")
    save_weights_as_text(state['layers.1.weight'], f"{WEIGHTS_DIR}/{prefix}_weights2.txt")


# ---------------------------------------------------------------------------
# Main: train float models
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train float GCN/GAT models")
    parser.add_argument('--model', choices=['gcn', 'gat'], default='gcn')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--save', action='store_true', help="save models to ./models and weights to ./csrData")
    parser.add_argument('--log_every', type=int, default=10, help="print training progress every N epochs (0 = off)")
    parser.add_argument('--split', choices=['semi', 'full'], default='semi')
    args = parser.parse_args()
    start_log(f"train_{args.model}", args)
    started, rows = time.time(), []

    for name in args.datasets:
        print('-' * 94)
        print(name)
        print('-' * 94)
        

        data = load_dataset(name, args.split)
        params = get_params(args.model, name)
        print(f"Params: {params}")
        model, history = train_float_model(args.model, data, params, log_every=args.log_every)

        adj, features, labels, _, _, idx_test = data
        _, test_acc = evaluate(model, adj, features, labels, idx_test)
        print(f"Test accuracy: {test_acc:.4f}")
        rows.append(result_row(name, f"float {args.model}", 32, test_acc, history))

        if args.save:
            save_model(model, args.model, name)

    print_summary(rows, started)
