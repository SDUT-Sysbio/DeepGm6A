# DeepGm6A: A Deep Learning Framework for m6A Site Prediction in Plants

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)](https://pytorch.org/)

**DeepGm6A** is a state-of-the-art deep learning tool designed for the precise identification of N6-methyladenosine (m6A) sites in plant genomes (e.g., *Triticum aestivum*, *Zea mays*, *Diospyros kaki*).

It leverages **Dilated Residual Convolutions** to capture long-range sequence dependencies and integrates **Multi-Instance Learning (MIL)**, outperforming traditional methods like SRAMP or deepSRAMP.

---

## 🛠️ Installation

We recommend using Conda to manage the environment and dependencies.

### 1. Create Environment
```bash
conda create -n DeepGm6A python=3.10 -y
conda activate DeepGm6A
```

### 2. Install Dependencies
```bash
conda install -c conda-forge -c bioconda blast -y
git clone https://github.com/SDUT-Sysbio/DeepGmA.git
cd DeepGmA
pip install -e .
```

---

## 📖 Usage Guide

### 1. Training (Jupyter Notebooks)

The complete training workflows, including data preprocessing and model optimization, are provided in the following interactive notebooks:

* **Single-Species Training (Wheat):** [`data/Triticum_aestivum/Triticum_aestivum-DeepGm6A-mature.ipynb`](data/Triticum_aestivum/Triticum_aestivum-DeepGm6A-mature.ipynb)
* **Multi-Species Mixed Training:** [`data/Multi-Plants/Multi-DeepGm6A-mature.ipynb`](data/Multi-Plants/Multi-DeepGm6A-03-25.ipynb)

### 2. Prediction (CLI)

To perform inference using a pre-trained model:

```bash
deepgm6a predict \
    --fasta data/test_seq.fa \
    --model model/Diospyros_kaki-mature-full.model \
    --out results/prediction.csv \
    --db data/db/your_blast_db \
    --blast /path/to/blast_bin
```

---

## 📂 Project Structure

```text
DeepGmA/
├── deepgm6a/          # Source code
├── model/             # Pre-trained model weights
├── data/              # Datasets and Training Notebooks
│   ├── Triticum_aestivum/  # Wheat training notebook & data
│   └── Multi-Plants/       # Mixed training notebook & data
├── fig/               # Figures and visualizations
├── env.yml            # Conda environment config
└── README.md          # Project documentation
```

---

## 🔗 Citation

```bibtex
@article{DeepGm6A2026,
  title={Genome-encoded constraints shape condition-specific RNA m6A realization across plant lineages},
  author={Jiang, Libo and others},
  journal={aBIOTECH (Under Review)},
  year={2026}
}
```

---

## 📧 Contact

* **Author**: QianKun Liu
* **Email**: dabaiyanglqk@163.com
* **GitHub Issues**: https://github.com/SDUT-Sysbio/DeepGmA/issues

---
**License**: MIT License

<!-- arabidopsis-revision:start -->
## Arabidopsis revision: homology-aware five-fold evaluation

The revision workflow starts from the complete corrected mature v3 CSV
candidate pool. This pool retains the documented upstream margin exclusion
and distal-negative sampling. Homology components define the five outer test
folds; additional site balancing is applied to training subsets only.

- [Build or verify MMseqs2 components](notebooks/01_Arabidopsis_MMseqs80_Components.ipynb)
- [Train and evaluate the three modes](notebooks/02_Arabidopsis_HomologyCV5_Training.ipynb)
- [Configuration, methods, and output files](docs/ARABIDOPSIS_REVISION.md)

The training notebook evaluates Full, Sequence-only, and Position-only modes
on the same folds and exports per-fold scores, five-fold means, and sample
standard deviations for plotting. Fold standard deviations describe variation
across test folds; they are not confidence intervals or biological replicates.
<!-- arabidopsis-revision:end -->
