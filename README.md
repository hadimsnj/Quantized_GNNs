# Quantized GNNs

Quantization of two graph neural networks, **GCN** and **GAT**, for node classification. The models are trained in 32-bit float, then run with **8, 4, 2 and 1-bit** numbers to see how much accuracy each quantization method keeps.

| Method | Script | What it does |
|---|---|---|
| Float | `train.py` | Trains and saves the normal 32-bit model |
| PTQ | `ptq.py` | Quantizes a trained model, no retraining |
| QAT | `qat.py` | Retrains the model while it is quantized |
| PACT + LSQ | `pact_lsq.py` | QAT that also learns the quantization ranges |
| Brevitas | `brevitas_gnn.py` | Trains a model built from [Brevitas](https://github.com/Xilinx/brevitas) quantized layers |

PTQ and QAT try four ways to pick the clipping range (**Max, MSE, KLD, Percentile**). QAT also has a dynamic mode (**EMA**).

**Datasets:** Cora, Citeseer, Pubmed, Amazon Computers and Amazon Photo, downloaded to `./data` on first use. All results use `--split full`: 60% train, 20% validation, 20% test, seed 42.

## Install

```bash
pip install torch torch_geometric scipy numpy brevitas
```

## Run

```bash
python train.py --model gcn --split full --save      # float models (PTQ needs the saved files)
python train.py --model gat --split full --save
python ptq.py   --model gcn --split full
python ptq.py   --model gat --split full
python qat.py   --model gcn --split full
python qat.py   --model gat --split full
python brevitas_gnn.py fixed --model gcn --hidden 16 --lr 0.01  --split full
python brevitas_gnn.py fixed --model gat --hidden 16 --lr 0.005 --split full
python collect_results.py                            # logs/ -> results.csv + results tables
```

Every run saves its output to `logs/`. Use `--datasets`, `--bits` and `--help` for more options.

## Settings

| | GCN | GAT |
|---|---|---|
| Layers / hidden size | 2 / 16 | 2 / 16 per head, 8 heads |
| Learning rate | 0.01 | 0.005 |
| Epochs / patience | 200 / 100 | 200 / 100 |
| Dropout / weight decay | 0.5 / 5e-4 (0.8 / 1e-3 on Computers, Photo) | same |

Settings live in `get_params()` in `train.py`. `brevitas_gnn.py` takes them from the command line and uses a patience of 20.

## Results

Test accuracy (%). All results are also in [results.csv](results.csv). **Bold** = best method for that dataset and bit-width. Very low values (e.g. 12.18 on Cora, 3.42 on Computers) mean the model predicts one class for every node.

### Float baselines

Full-precision (32-bit) models. These are the numbers to compare against.

| Model | Trained by | Cora | Citeseer | Pubmed | Computers | Photo |
|---|---|---:|---:|---:|---:|---:|
| GCN | `train.py` | 90.04 | 74.44 | 86.94 | 88.15 | 92.61 |
| GCN | `qat.py` | 89.11 | 72.93 | 86.96 | 85.49 | 92.42 |
| GAT | `train.py` | 89.11 | 76.24 | 86.58 | 87.31 | 91.18 |
| GAT | `qat.py` | 89.85 | 74.14 | 86.48 | 88.00 | 91.83 |

`train.py` makes the model that PTQ quantizes. `qat.py` trains its own float model before quantizing it, so its numbers are a little different.

### Best result at each bit-width

The highest accuracy any method reached, and which method reached it.

**GCN**

| Bits | Cora | Citeseer | Pubmed | Computers | Photo |
|:---:|---:|---:|---:|---:|---:|
| 8 | 90.04<br><sub>PTQ Max, PTQ MSE, PTQ Percentile</sub> | 74.89<br><sub>QAT KLD</sub> | 87.42<br><sub>QAT EMA</sub> | 89.53<br><sub>QAT EMA</sub> | 92.61<br><sub>PTQ Percentile, QAT MSE</sub> |
| 4 | 89.48<br><sub>PTQ MSE, PTQ KLD</sub> | 74.44<br><sub>QAT KLD</sub> | 86.56<br><sub>PTQ MSE</sub> | 84.11<br><sub>PTQ MSE</sub> | 88.76<br><sub>PTQ MSE</sub> |
| 2 | 87.27<br><sub>Brevitas</sub> | 71.28<br><sub>Brevitas</sub> | 78.59<br><sub>Brevitas</sub> | 50.73<br><sub>QAT MSE</sub> | 77.97<br><sub>Brevitas</sub> |
| 1 | 47.60<br><sub>QAT KLD</sub> | 32.33<br><sub>PTQ KLD</sub> | 46.87<br><sub>QAT KLD</sub> | 23.05<br><sub>PTQ KLD</sub> | 31.96<br><sub>PTQ KLD</sub> |

**GAT**

| Bits | Cora | Citeseer | Pubmed | Computers | Photo |
|:---:|---:|---:|---:|---:|---:|
| 8 | 90.04<br><sub>QAT EMA, QAT KLD</sub> | 76.24<br><sub>PTQ MSE, PTQ KLD</sub> | 86.81<br><sub>QAT Percentile</sub> | 89.71<br><sub>QAT Max</sub> | 92.75<br><sub>QAT MSE</sub> |
| 4 | 89.30<br><sub>QAT Percentile</sub> | 76.54<br><sub>Brevitas</sub> | 86.05<br><sub>PTQ MSE</sub> | 89.05<br><sub>Brevitas</sub> | 91.11<br><sub>Brevitas</sub> |
| 2 | 89.11<br><sub>Brevitas</sub> | 75.79<br><sub>Brevitas</sub> | 84.86<br><sub>PTQ MSE</sub> | 87.27<br><sub>Brevitas</sub> | 88.43<br><sub>Brevitas</sub> |
| 1 | 47.60<br><sub>PTQ KLD</sub> | 43.31<br><sub>QAT KLD</sub> | 41.31<br><sub>QAT KLD</sub> | 37.35<br><sub>Brevitas</sub> | 21.18<br><sub>PTQ Percentile</sub> |

### GCN: all results

#### GCN · Post-training quantization (PTQ)

The trained float model is quantized with no extra training. Each row is a different way to choose the clipping range (calibration).

| Bits | Method | Cora | Citeseer | Pubmed | Computers | Photo |
|:---:|---|---:|---:|---:|---:|---:|
| 8 | Max | **90.04** | 74.29 | 86.94 | 88.18 | 92.48 |
| 8 | MSE | **90.04** | **74.44** | 86.99 | 88.36 | 92.48 |
| 8 | KLD | 89.85 | 74.29 | 87.07 | 88.40 | 92.48 |
| 8 | Percentile | **90.04** | 74.29 | **87.09** | **88.44** | **92.61** |
| 4 | Max | 86.53 | 72.48 | 77.02 | 39.09 | 71.90 |
| 4 | MSE | **89.48** | **73.68** | **86.56** | **84.11** | **88.76** |
| 4 | KLD | **89.48** | 72.78 | 86.10 | 79.64 | 87.78 |
| 4 | Percentile | 89.30 | 73.38 | 85.92 | 79.42 | 87.78 |
| 2 | Max | 20.11 | 11.28 | 21.28 | 4.47 | 6.21 |
| 2 | MSE | **77.68** | **70.38** | **77.81** | 16.58 | **20.78** |
| 2 | KLD | 21.03 | 30.53 | 31.42 | **21.49** | 20.07 |
| 2 | Percentile | 17.16 | 21.20 | 23.05 | 5.53 | 12.42 |
| 1 | Max | 20.11 | 11.28 | 21.15 | 4.47 | 6.21 |
| 1 | MSE | 12.18 | 8.87 | 21.15 | 3.42 | 5.10 |
| 1 | KLD | **38.56** | **32.33** | **37.23** | **23.05** | **31.96** |
| 1 | Percentile | 17.16 | 21.20 | 22.75 | 5.53 | 12.42 |

#### GCN · Quantization-aware training (QAT)

The model is trained again with quantization in the loop. *EMA* follows the range during training; the other rows fix the range once with a calibration method.

| Bits | Method | Cora | Citeseer | Pubmed | Computers | Photo |
|:---:|---|---:|---:|---:|---:|---:|
| 8 | EMA (dynamic) | **89.30** | 74.44 | **87.42** | **89.53** | 92.03 |
| 8 | Max | 88.75 | 73.53 | 87.19 | 88.98 | 92.42 |
| 8 | MSE | 88.93 | 74.59 | 87.14 | 88.80 | **92.61** |
| 8 | KLD | 88.93 | **74.89** | 86.66 | 88.58 | 92.55 |
| 8 | Percentile | 88.93 | 72.18 | 21.15 | 82.76 | 89.93 |
| 4 | EMA (dynamic) | 86.16 | 72.03 | 81.92 | 31.78 | 46.54 |
| 4 | Max | 85.79 | 72.03 | 82.60 | 51.35 | 61.96 |
| 4 | MSE | **89.30** | 72.78 | **86.20** | 69.05 | 78.43 |
| 4 | KLD | 86.35 | **74.44** | 84.12 | **72.11** | 79.67 |
| 4 | Percentile | 86.16 | 60.45 | 21.15 | 65.96 | **81.76** |
| 2 | EMA (dynamic) | 38.19 | 30.08 | 21.38 | 3.42 | 5.49 |
| 2 | Max | **79.70** | **59.10** | 21.33 | 3.42 | 5.23 |
| 2 | MSE | 77.12 | 55.49 | **75.81** | **50.73** | **62.55** |
| 2 | KLD | 20.85 | 11.28 | 32.64 | 28.84 | 18.04 |
| 2 | Percentile | 71.40 | 27.22 | 21.15 | 43.93 | 48.95 |
| 1 | EMA (dynamic) | 23.25 | 8.87 | 21.15 | 3.42 | 5.10 |
| 1 | Max | 12.18 | 8.87 | 21.15 | 3.42 | 5.10 |
| 1 | MSE | 12.18 | 8.87 | 21.15 | 3.42 | 5.10 |
| 1 | KLD | **47.60** | **26.02** | **46.87** | 3.42 | 5.10 |
| 1 | Percentile | 12.18 | 8.87 | 21.15 | 3.42 | 5.10 |

#### GCN · Brevitas, fixed precision

Brevitas layers trained from scratch at a fixed bit-width.

| Bits | Cora | Citeseer | Pubmed | Computers | Photo |
|:---:|---:|---:|---:|---:|---:|
| 8 | 87.08 | 71.13 | 84.05 | 42.95 | 88.50 |
| 4 | 86.72 | 71.73 | 83.69 | 79.31 | 85.03 |
| 2 | 87.27 | 71.28 | 78.59 | 48.95 | 77.97 |
| 1 | 32.47 | 19.40 | 39.03 | 10.84 | 25.75 |

### GAT: all results

#### GAT · Post-training quantization (PTQ)

The trained float model is quantized with no extra training. Each row is a different way to choose the clipping range (calibration).

| Bits | Method | Cora | Citeseer | Pubmed | Computers | Photo |
|:---:|---|---:|---:|---:|---:|---:|
| 8 | Max | **89.48** | 75.94 | 86.63 | **87.42** | **91.11** |
| 8 | MSE | 89.11 | **76.24** | 86.63 | **87.42** | 91.05 |
| 8 | KLD | 89.11 | **76.24** | **86.66** | 85.02 | 89.61 |
| 8 | Percentile | 89.11 | 76.09 | 86.58 | **87.42** | 91.05 |
| 4 | Max | 87.27 | 75.19 | 84.23 | 61.13 | 77.58 |
| 4 | MSE | 88.75 | **75.64** | **86.05** | **85.56** | **88.76** |
| 4 | KLD | 88.75 | 74.89 | 85.59 | 81.05 | 83.92 |
| 4 | Percentile | **88.93** | 74.29 | 85.85 | 82.62 | 86.01 |
| 2 | Max | 12.73 | 10.38 | 21.28 | 3.45 | 5.95 |
| 2 | MSE | **85.61** | **72.78** | **84.86** | 5.89 | 24.12 |
| 2 | KLD | 42.99 | 29.17 | 43.37 | 16.76 | **52.88** |
| 2 | Percentile | 29.15 | 25.26 | 22.72 | **20.98** | 21.18 |
| 1 | Max | 12.73 | 10.38 | 21.15 | 3.45 | 5.95 |
| 1 | MSE | 12.18 | 8.87 | 21.15 | 3.42 | 5.10 |
| 1 | KLD | **47.60** | **34.14** | **39.31** | 3.42 | 5.10 |
| 1 | Percentile | 29.15 | 25.26 | 22.85 | **20.98** | **21.18** |

#### GAT · Quantization-aware training (QAT)

The model is trained again with quantization in the loop. *EMA* follows the range during training; the other rows fix the range once with a calibration method.

| Bits | Method | Cora | Citeseer | Pubmed | Computers | Photo |
|:---:|---|---:|---:|---:|---:|---:|
| 8 | EMA (dynamic) | **90.04** | 73.68 | 86.53 | 88.91 | 89.93 |
| 8 | Max | 89.11 | 73.98 | 86.74 | **89.71** | 92.35 |
| 8 | MSE | 89.30 | 75.04 | 86.51 | 89.53 | **92.75** |
| 8 | KLD | **90.04** | 73.68 | 86.76 | 87.67 | 89.67 |
| 8 | Percentile | 89.30 | **75.34** | **86.81** | 86.91 | 91.18 |
| 4 | EMA (dynamic) | 83.76 | 72.48 | 82.88 | 3.42 | 5.10 |
| 4 | Max | 88.56 | 73.23 | 84.35 | 45.05 | 58.69 |
| 4 | MSE | 88.56 | 73.83 | 85.67 | 80.58 | 82.75 |
| 4 | KLD | 87.64 | **74.59** | 85.57 | 57.56 | 56.99 |
| 4 | Percentile | **89.30** | 73.08 | **86.00** | **83.71** | **86.21** |
| 2 | EMA (dynamic) | 17.16 | 9.17 | 21.15 | 3.42 | 5.10 |
| 2 | Max | 73.80 | **69.77** | 22.37 | 3.42 | 5.10 |
| 2 | MSE | 70.66 | 64.21 | **76.82** | **30.00** | 21.50 |
| 2 | KLD | **74.54** | 62.86 | 60.26 | 22.47 | **27.52** |
| 2 | Percentile | 73.06 | 67.97 | 71.29 | 3.42 | 7.45 |
| 1 | EMA (dynamic) | **13.28** | 12.78 | 21.15 | 3.42 | 5.10 |
| 1 | Max | 12.18 | 8.87 | 21.15 | 3.42 | 5.10 |
| 1 | MSE | 12.18 | 8.87 | 21.15 | 3.42 | 5.10 |
| 1 | KLD | 12.18 | **43.31** | **41.31** | 3.42 | 5.10 |
| 1 | Percentile | 12.18 | 8.87 | 21.15 | 3.42 | 5.10 |

#### GAT · Brevitas, fixed precision

Brevitas layers trained from scratch at a fixed bit-width.

| Bits | Cora | Citeseer | Pubmed | Computers | Photo |
|:---:|---:|---:|---:|---:|---:|
| 8 | 89.30 | 75.94 | 86.53 | 89.05 | 92.16 |
| 4 | 89.11 | 76.54 | 85.27 | 89.05 | 91.11 |
| 2 | 89.11 | 75.79 | 79.71 | 87.27 | 88.43 |
| 1 | 32.47 | 20.15 | 39.03 | 37.35 | 19.80 |

## Code

```
gcn.py, gat.py      models
dataset.py          datasets and splits
train.py            settings, training loop, logging, float training
calibration.py      Max / MSE / KLD / Percentile ranges
quantization.py     fake quantization helpers
ptq.py, qat.py, pact_lsq.py, brevitas_gnn.py   the quantization methods
collect_results.py  turns logs into results.csv and results.md
```
