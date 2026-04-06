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

### Prediction

To predict m6A sites from a FASTA sequence using a pre-trained model:

```bash
deepgm6a predict \
    --fasta data/test_seq.fa \
    --model model/Diospyros_kaki-mature-full.model \
    --out results/prediction.csv \
    --db data/db/your_blast_db \
    --blast /path/to/blast_bin
```

**Arguments:**
* `--fasta`: Path to the input RNA/DNA sequence file (FASTA format).
* `--model`: Path to the trained model weights (located in `model/` directory).
* `--out`: Path to save the prediction results (CSV format).
* `--db`: Path to the BLAST database for homology features.
* `--blast`: Path to the BLAST+ executable folder (e.g., inside your conda env bin).

### Training

To train a new model on your own dataset:

```bash
python -m deepgm6a.train \
    --data data/training_set.csv \
    --out model/my_new_model.pt \
    --epochs 50 \
    --batch_size 64
```

---

## 📂 Project Structure

```text
DeepGmA/
├── deepgm6a/          # Source code
│   ├── model.py       # Model architecture (Dilated ResNet)
│   ├── train.py       # Training logic
│   └── predict.py     # Inference logic
├── model/             # Pre-trained model weights
├── data/              # Example datasets and genomic data
├── fig/               # Figures and visualizations
├── env.yml            # Conda environment dependencies
├── download.sh        # Script to download necessary datasets
├── setup_inference.sh # Environment setup script for inference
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
