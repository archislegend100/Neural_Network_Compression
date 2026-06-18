# Neural Network Compression - Winter Project, Electrical Engineering Association, Prof. Koteshwar Rao Jerripothula

A full implementation of the **Deep Compression** pipeline from [Han et al. (2016)](https://arxiv.org/abs/1510.00149), achieving up to **13.9× size reduction** on a CNN trained on CIFAR-10 with less than 3% accuracy loss.

The pipeline chains three compression stages sequentially — magnitude-based pruning, K-Means weight quantization, and Huffman encoding — and supports both a CNN operating on raw images and an MLP operating on frozen ResNet-18 feature embeddings.

---

## Pipeline Overview

```
Raw Data / ResNet-18 Features
           │
           ▼
  ┌─────────────────┐
  │ Baseline Training│  (CNN or MLP)
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │  Magnitude Pruning│  Zero out weights below global threshold → fine-tune
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │  K-Means Quant. │  Cluster surviving weights into 16 centroids (4-bit)
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │ Huffman Encoding │  Lossless entropy coding of quantized indices
  └────────┬────────┘
           │
           ▼
  compressed_models/final_compressed.npz
```

---

## Results

Standard run: CNN on CIFAR-10, 90% sparsity, 16 K-Means clusters.

| Stage | Size (KB) | Accuracy | Compression Ratio | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Baseline** | 1051.5 | 74.41% | 1.00× | Dense CNN, 268,650 parameters |
| **Pruned** | 88.0 | 72.66% | 11.95× | 90% of weights zeroed; accuracy recovered via fine-tuning |
| **Quantized** | 75.6 | 71.68% | 13.90× | Weights snapped to 16 centroids (4-bit representation) |
| **Huffman** | 107.0 | 71.68% | 9.83× | Theoretical entropy ≈ 3.7 bits/symbol; lossless, no accuracy change |

---

## Repository Structure

```
.
├── main.py                     # Entry point — runs the full pipeline
├── config.py                   # All hyperparameters and paths in one place
│
├── models/
│   ├── mlp.py                  # MLP architecture + training loop
│   └── cnn.py                  # CNN architecture
│
├── compression/
│   ├── linear.py               # CompressedLinear layer (mask + quantized weight support)
│   ├── conv2d.py               # CompressedConv2d layer
│   ├── pruning.py              # Global magnitude-based pruning
│   ├── quantization.py         # K-Means weight quantization
│   └── huffman.py              # Huffman tree construction and encoding
│
├── data/
│   └── loader.py               # Dataset loaders (CIFAR-10, MNIST) + ResNet-18 feature extractor
│
├── utils/
│   ├── serialization.py        # Save/load sparse masks, centroids, and bitstrings to .npz
│   └── visualization.py        # Training curves, weight distributions, compression summary plots
│
└── compressed_models/          # Output directory for serialized models and plots
```

---

## Requirements

- Python 3.8+
- PyTorch 1.12+ (GPU optional but recommended)
- torchvision
- numpy
- scikit-learn
- matplotlib

Install all dependencies:

```bash
pip install torch torchvision numpy scikit-learn matplotlib
```

For GPU support, follow the [PyTorch installation guide](https://pytorch.org/get-started/locally/) to install the CUDA-enabled build for your system.

---

## Usage

### Default run (CNN on CIFAR-10)

```bash
python main.py
```

### MLP on ResNet-18 features

```bash
python main.py --model mlp
```

On the first run, ResNet-18 features are extracted and cached. Subsequent runs can skip extraction:

```bash
python main.py --model mlp --skip_extraction
```

### Full list of CLI arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--model` | `cnn` | Architecture to use (`cnn` or `mlp`) |
| `--dataset` | `cifar10` | Dataset (`cifar10`, `mnist`) |
| `--epochs` | `40` | Training epochs for the baseline model |
| `--finetune_epochs` | `40` | Training epochs for fine-tuning after pruning |
| `--sparsity` | `0.9` | Target pruning sparsity (e.g. `0.9` = 90%) |
| `--clusters` | `16` | Number of K-Means clusters for quantization |
| `--lr` | `1e-3` | Learning rate |
| `--batch_size` | `64` | Mini-batch size |
| `--skip_extraction` | `False` | Load cached ResNet features instead of re-extracting |

---

## Loading a Compressed Model for Inference

Standard `torch.load()` cannot reconstruct the compressed format. Use the provided serialization utility:

```python
import torch
from models.cnn import create_cnn
from compression.conv2d import replace_conv2d_with_compressed
from compression.linear import replace_linear_with_compressed
from utils.serialization import load_compressed_npz

# 1. Build the empty architecture
model = create_cnn(num_classes=10)

# 2. Swap standard layers for compression-aware layers
model = replace_linear_with_compressed(model)
model = replace_conv2d_with_compressed(model)

# 3. Load and reconstruct weights from the compressed .npz file
model_data = load_compressed_npz("compressed_models/final_compressed.npz")

# 4. Inject reconstructed weights back into each layer
layer_idx = 0
for name, module in model.named_modules():
    if hasattr(module, "mask") and hasattr(module, "weight"):
        layer_dict = model_data[f"layer_{layer_idx}"]
        module.weight.data = torch.tensor(layer_dict["weights"])
        module.mask.data   = torch.tensor(layer_dict["mask"])
        if "bias" in layer_dict:
            module.bias.data = torch.tensor(layer_dict["bias"])
        layer_idx += 1

model.eval()
print("Compressed model loaded and ready for inference.")
```

---

## Output Artifacts

After the pipeline finishes, `compressed_models/` contains:

| File | Description |
| :--- | :--- |
| `baseline_model.npz` | Serialized dense baseline weights |
| `pruned_model.npz` | Weights + binary sparsity masks after pruning |
| `quantized_model.npz` | Quantized weights + K-Means centroids |
| `final_compressed.npz` | Full compressed model (pruning + quantization + Huffman) |
| `baseline_training.png` | Loss / accuracy curves for baseline training |
| `baseline_weights.png` | Weight distribution before compression |
| `pruned_weights.png` | Weight distribution after pruning |
| `quantized_weights.png` | Weight distribution after quantization |
| `sparsity.png` | Per-layer sparsity breakdown |
| `compression_summary.png` | Size and accuracy across all stages |

---

## Reference

```bibtex
@article{han2016deep,
  title   = {Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding},
  author  = {Han, Song and Mao, Huizi and Dally, William J.},
  journal = {International Conference on Learning Representations (ICLR)},
  year    = {2016},
  url     = {https://arxiv.org/abs/1510.00149}
}
```
