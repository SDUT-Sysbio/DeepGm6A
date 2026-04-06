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
Create a clean Python 3.10 environment.

```bash
conda create -n DeepGm6A python=3.10 -y
conda activate DeepGm6A
```

### 2. Install Biological Tools
DeepGm6A relies on NCBI BLAST+ for homology search features. Installing via Conda is recommended to avoid version conflicts.

```bash
conda install -c conda-forge -c bioconda blast -y
```

### 3. Install DeepGm6A
Clone the repository and install in editable mode.

```bash
git clone https://github.com/SDUT-Sysbio/DeepGmA.git
cd DeepGmA
pip install -e .
```

---

## 📖 Usage

### 1. Prediction (CLI)

To predict m6A sites from a FASTA sequence:

```bash
deepgm6a predict \
    --fasta data/test_seq.fa \
    --model model/Diospyros_kaki-mature-full.model \
    --out results/prediction.csv \
    --db data/db/your_blast_db \
    --blast /path/to/blast_bin
```

### 2. Training (CLI)

To train a new model via command line:

```bash
python -m deepgm6a.train \
    --data data/training_set.csv \
    --out model/my_new_model.pt \
    --epochs 50 \
    --batch_size 64
```

### 3. Training with Notebooks (Step-by-Step)

For detailed training workflows, we provide interactive Jupyter Notebooks:

* **Single-Species Training (e.g., Wheat):** See [`data/Triticum_aestivum/Triticum_aestivum-DeepGm6A-mature.ipynb`](data/Triticum_aestivum/Triticum_aestivum-DeepGm6A-mature.ipynb)
* **Multi-Species Mixed Training:** See [`data/Multi-Plants/Multi-DeepGm6A-03-25.ipynb`](data/Multi-Plants/Multi-DeepGm6A-03-25.ipynb)

---

## 📂 Project Structure

```text
DeepGmA/
├── deepgm6a/          # Source code (Architecture, Training, Inference)
├── model/             # Pre-trained model weights
├── data/              # Genomic data and Training Notebooks
│   ├── Triticum_aestivum/  # Wheat data and single-species notebook
│   └── Multi-Plants/       # Mixed-species training notebook
├── fig/               # Figures and visualizations
├── env.yml            # Conda environment dependencies
├── setup.py           # Installation script
└── README.md          # This file
```

---

## 🔗 Citation

If you use DeepGm6A in your research, please cite our paper:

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

If you have any questions or run into issues, please contact:

* **Author**: QianKun Liu
* **Email**: dabaiyanglqk@163.com
* **GitHub Issues**: https://github.com/SDUT-Sysbio/DeepGmA/issues

---
**License**: MIT License
