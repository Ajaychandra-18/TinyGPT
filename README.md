
# TinyGPT - Building a GPT from Scratch

A decoder-only Transformer language model implemented using PyTorch.

## Project Overview

TinyGPT is an educational Generative AI project focused on implementing and training a miniature GPT-style language model from scratch.

The project explores the internal architecture of Large Language Models, including tokenization, embeddings, self-attention, Transformer blocks, model training, evaluation, and autoregressive text generation.

## Objectives

- Understand decoder-only Transformer architecture.
- Implement tokenization and embeddings.
- Build scaled dot-product and multi-head self-attention.
- Implement causal masking and positional embeddings.
- Build Transformer blocks with residual connections and layer normalization.
- Train a next-token prediction model.
- Evaluate model performance.
- Generate text using autoregressive decoding.
- Introduce experiment tracking, testing, CI/CD, and deployment.

## Model Architecture

1. Tokenizer
2. Token Embeddings
3. Positional Embeddings
4. Masked Multi-Head Self-Attention
5. Feed-Forward Network
6. Layer Normalization
7. Residual Connections
8. Transformer Blocks
9. Language Model Head
10. Autoregressive Text Generation

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Programming language |
| PyTorch | Deep learning framework |
| CUDA | GPU acceleration |
| NumPy | Numerical operations |
| Matplotlib | Visualization |
| Pandas | Dataset processing |
| Hugging Face Tokenizers | Text tokenization |
| Pytest | Automated testing |
| Ruff | Code quality |
| Git and GitHub | Version control |
| GitHub Actions | CI/CD |
| MLflow | Experiment tracking |
| FastAPI | Model inference API |
| Docker | Containerization |
| Streamlit | User interface |

## Project Structure

```text
TinyGPT/
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|-- src/
|   |-- tokenizer/
|   |-- model/
|   |-- training/
|   |-- inference/
|   `-- utils/
|-- tests/
|-- configs/
|   `-- config.yaml
|-- checkpoints/
|-- app/
|-- .github/
|   `-- workflows/
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## Development Roadmap

- [x] Development environment setup
- [x] PyTorch and CUDA installation
- [x] GPU verification
- [ ] Dataset preparation and tokenization
- [ ] Token and positional embeddings
- [ ] Attention mechanism
- [ ] Multi-head self-attention
- [ ] Transformer block implementation
- [ ] Complete GPT architecture
- [ ] Model training and evaluation
- [ ] Autoregressive text generation
- [ ] Automated testing
- [ ] Experiment tracking and model versioning
- [ ] CI/CD using GitHub Actions
- [ ] FastAPI inference service
- [ ] Docker containerization
- [ ] Streamlit application and deployment

## Development Environment

- Python: 3.12.10
- PyTorch: 2.14.1+cu130
- CUDA runtime: 13.0
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU (6GB)

## Installation

Clone the repository:

```bash
git clone https://github.com/Ajaychandra-18/TinyGPT.git
cd TinyGPT
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install supporting dependencies:

```bash
pip install -r requirements.txt
```

Install PyTorch with compatible CUDA support using the official installation selector:

https://pytorch.org/get-started/locally/

## Project Status

Current stage: Development environment setup completed.

Model architecture implementation and training are planned development tasks.

## Learning Goals

- Deep Learning
- Generative AI
- Transformer architecture
- Large Language Models
- Model training and evaluation
- MLOps and CI/CD
- Model deployment

---

Built as a hands-on learning project in Generative AI and Machine Learning.
