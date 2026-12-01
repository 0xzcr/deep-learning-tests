# deep-learning-tests

Small deep-learning experiments, one folder each.

## P1: a neural network using PyTorch

`P1 - neural network using pytorch/torchtest/torchnn.py` is a three-layer CNN (3×3 convolutions 32→64→64, then one linear layer) for MNIST digits.

| | |
|---|---|
| Test accuracy | **98.82%** on the 10,000 MNIST test images (`model_state.pt`, 10 epochs, Adam 1e-3, batch 32) |
| Sample predictions | `img_1.jpg` → 2, `img_2.jpg` → 0, `img_3.jpg` → 9 (all correct) |

```bash
python3 -m venv .venv && .venv/bin/pip install torch torchvision pillow
cd "P1 - neural network using pytorch/torchtest"
../../.venv/bin/python torchnn.py evaluate          # downloads MNIST into ./data on first run
../../.venv/bin/python torchnn.py predict img_1.jpg
../../.venv/bin/python torchnn.py train             # retrain from scratch
```

It uses the Apple GPU (`mps`) when available, then CUDA, then CPU.
