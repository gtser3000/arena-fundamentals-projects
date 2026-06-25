# ARENA Fundamentals Projects

![SimpleMLP training on MNIST](assets/mnist-training.png)

My completed implementations from the fundamentals chapter of
[ARENA 3.0](https://github.com/callummcdougall/ARENA_3.0).

The repository focuses on the code I wrote while working through three
projects:

| Notebook | Topics |
| --- | --- |
| `Einops_training.ipynb` | Tensor indexing, reshaping, broadcasting, and `einops` operations |
| `RayTracing.ipynb` | Batched linear algebra, ray/segment intersections, triangle intersections, and mesh rendering |
| `CNNResNet.ipynb` | PyTorch modules, MLP training, convolutions, batch normalization, residual blocks, and ResNet-34 |

## Highlights

- Implemented tensor operations and image transformations with NumPy,
  PyTorch, and `einops`.
- Built a batched ray tracer and rendered a triangle mesh.
- Implemented core neural-network layers and a ResNet-34-style model from
  lower-level PyTorch components.
- Compared the custom ResNet architecture and predictions against
  `torchvision.models.resnet34`.

## Setup

These notebooks use tests, utilities, and small data files from the upstream
ARENA repository. Clone it next to the notebooks:

```powershell
git clone https://github.com/callummcdougall/ARENA_3.0.git
python -m pip install -r requirements.txt
```

The expected layout is:

```text
arena-fundamentals-projects/
|-- ARENA_3.0/              # ignored upstream dependency
|-- CNNResNet.ipynb
|-- Einops_training.ipynb
|-- RayTracing.ipynb
|-- README.md
`-- requirements.txt
```

Open the notebooks in VS Code or Jupyter and run them from top to bottom.
The CNN/ResNet notebook downloads MNIST through `torchvision` when needed.

## Attribution

The exercises, test utilities, datasets, and project structure were created
by the ARENA program and its contributors. This repository contains my
solutions and completed test cells. The upstream course checkout is intentionally
excluded from this repository to avoid republishing the full course materials.
