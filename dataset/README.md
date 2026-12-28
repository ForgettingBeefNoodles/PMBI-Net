# Dataset preparation

Extract [`PMBI-Net-datasets-v1.zip`](https://github.com/ForgettingBeefNoodles/PMBI-Net/releases/download/pretrained-v1/PMBI-Net-datasets-v1.zip) in the repository root. It contains these benchmark files with the capitalization shown below.

| File | Sensors | SHA-256 |
| --- | ---: | --- |
| `PEMS03.npz` | 358 | `34859517425eded66a0014db63de54b95d0428c38890741a1710ed4d3b043de8` |
| `PEMS04.npz` | 307 | `95a3c9b720fffdb85f0330d09bfab41b0b3cad0ca86c0d7d5f3accacb4ac999a` |
| `PEMS07.npz` | 883 | `a07887e610aa986276209bc9384d14ed7858fdcad1ded67f53dca19eb828600b` |
| `PEMS08.npz` | 170 | `e1d03ce74e9fb79149e6e7c37c680214822c4a285baa2f42278cacabcd25c075` |
| `Traffic.csv` | 862 | `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16` |

The underlying traffic observations come from [Caltrans PeMS](https://pems.dot.ca.gov/). These files are benchmark copies used in PMBI-Net. See [TQNet data preparation](https://github.com/ACAT-SCUT/TQNet#data-preparation), the [ASTGCN data directory](https://github.com/Davidham3/ASTGCN-2019-mxnet/tree/master/data), and the [Autoformer data collection](https://github.com/thuml/Autoformer#datasets) for benchmark provenance. See the [Caltrans Conditions of Use](https://dot.ca.gov/conditions-of-use) for the underlying data. The software license applies to the code.

PeMS uses `NPZ["data"][:, :, 0]` and a chronological 60/20/20 split. Traffic uses a chronological 70/10/20 split. Standardization is fit on the training split. `TestPreTrain.py` checks the data against the checksum stored with the weights before running evaluation.
