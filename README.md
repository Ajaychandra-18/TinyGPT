
# TinyGPT - Building a GPT from Scratch

A decoder-only Transformer language model implemented using PyTorch, with a focus on understanding the core architecture, training process, and production-oriented ML engineering practices.

## Project Overview

TinyGPT is an educational Generative AI project that aims to implement and train a miniature GPT-style language model from scratch.

The project covers the complete lifecycle of a language model, from text tokenization and embedding generation to Transformer architecture, model training, evaluation, and autoregressive text generation.

The model will be implemented using PyTorch, with individual architectural components developed and tested to understand how modern LLMs work internally.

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

The planned architecture consists of:

1. Tokenizer
2. Token Embedding
3. Positional Embedding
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
| NumPy | Supporting numerical operations |
| Matplotlib | Visualization |
| Pandas | Dataset processing |
| Hugging Face Tokenizers | Text tokenization |
| Pytest | Automated testing |
| Ruff | Code quality |
| Git & GitHub | Version control |
| GitHub Actions | CI/CD |
| MLflow | Experiment tracking |
| FastAPI | Model inference API |
| Docker | Containerization |
| Streamlit | User interface |

## Project Structure

```text
TinyGPT/
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/
â”‚   â””â”€â”€ processed/
â”œâ”€â”€ notebooks/
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ tokenizer/
â”‚   â”œâ”€â”€ model/
â”‚   â”œâ”€â”€ training/
â”‚   â”œâ”€â”€ inference/
â”‚   â””â”€â”€ utils/
â”œâ”€â”€ tests/
â”œâ”€â”€ configs/
â”œâ”€â”€ checkpoints/
â”œâ”€â”€ app/
â”œâ”€â”€ .github/
â”‚   â””â”€â”€ workflows/
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ README.md
â”œâ”€â”€ .gitignore
â””â”€â”€ config.yaml
```

## Development Roadmap

- [ ] Environment setup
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

## Project Status

**Current stage:** Development environment setup completed.

Core model implementation is planned and will be developed incrementally.

## Learning Goals

This project aims to develop practical knowledge of:

- Deep Learning
- Generative AI
- Transformer architecture
- Large Language Models
- Model training and evaluation
- MLOps and CI/CD
- Model deployment

---

Built as a hands-on learning project in Generative AI and Machine Learning.

