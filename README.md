# Neural Style Transfer & Masked Object-Only Stylization

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)

An advanced PyTorch implementation of **Neural Style Transfer (NST)** based on the landmark paper *"A Neural Algorithm of Artistic Style"* by Gatys et al. (2015), extended with **Masked / Object-Only Neural Style Transfer** using **DeepLabV3 semantic segmentation**.

---

## 🌟 Key Features

- 🎨 **Standard Neural Style Transfer**: Synthesizes a new image combining the content representation of a content image with the artistic style representation of a style image using a VGG-19 backbone.
- 🎯 **Masked Object-Only Stylization**: Automatically segments specific objects (cars, dogs, people, etc.) using DeepLabV3 and applies style transfer strictly to the targeted region while preserving the original background untouched.
- 📦 **Clean & Modular Codebase**: Standalone Python modules (`src/`) alongside output-stripped interactive Jupyter Notebooks (`notebooks/`).
- ⚡ **Optimized Performance**: Pre-allocated Gram matrices, L-BFGS optimizer integration, and configurable resolution scaling.

---

## 📐 Mathematical Formulation

### 1. Content Loss
The content loss measures how much the feature representation of the generated image $G$ differs from the content image $C$ at layer $l$:

$$\mathcal{L}_{\text{content}}(\vec{p}, \vec{x}, l) = \frac{1}{2} \sum_{i, j} \left( F_{ij}^l - P_{ij}^l \right)^2$$

### 2. Style Loss & Gram Matrix
Style representation captures feature correlations across channels via the Gram Matrix $G^l \in \mathbb{R}^{N_l \times N_l}$:

$$G_{ik}^l = \sum_j F_{ij}^l F_{kj}^l$$

The style loss at layer $l$ between style image $S$ and generated image $G$ is defined as:

$$E_l = \frac{1}{4 N_l^2 M_l^2} \sum_{i, k} \left( G_{ik}^l - A_{ik}^l \right)^2, \quad \mathcal{L}_{\text{style}}(\vec{a}, \vec{x}) = \sum_l w_l E_l$$

### 3. Total Loss
$$\mathcal{L}_{\text{total}}(\vec{p}, \vec{a}, \vec{x}) = \alpha \mathcal{L}_{\text{content}}(\vec{p}, \vec{x}) + \beta \mathcal{L}_{\text{style}}(\vec{a}, \vec{x})$$

---

## 📁 Repository Structure

```
Neural-Style-Transfer/
├── notebooks/
│   ├── 01_Standard_Neural_Style_Transfer.ipynb    # Standard Gatys NST notebook
│   └── 02_Object_Only_Neural_Style_Transfer.ipynb # DeepLabV3 masked NST notebook
├── src/
│   ├── __init__.py                               # Package entry point
│   ├── style_transfer.py                         # Standard NST solver class
│   ├── masked_transfer.py                        # Object-only NST solver class
│   └── utils.py                                  # Preprocessing, Gram matrix, postprocessing
├── images/
│   ├── content/                                  # Sample content images (content.jpg, car.jpg)
│   └── style/                                    # Sample style images (style.jpg, neural.jpg)
├── results/                                      # Sample output comparisons
├── docs/                                         # Research paper (gatys_nst_paper_2015.pdf)
├── requirements.txt                              # Project dependencies
├── .gitignore                                    # Git ignore rules
└── README.md                                     # Documentation
```

---

## 🚀 Quickstart & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/Neural-Style-Transfer.git
cd Neural-Style-Transfer
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 Usage

### Option A: Python API (`src/`)

#### 1. Standard Neural Style Transfer
```python
from src import StyleTransfer

# Initialize NST solver
nst = StyleTransfer(device='cuda')

# Run style transfer
nst.run(
    content_path="images/content/content.jpg",
    style_path="images/style/style.jpg",
    num_steps=300,
    content_weight=1e0,
    style_weight=1e6,
    save_path="results/my_output.jpg"
)
```

#### 2. Object-Only Masked Style Transfer
```python
from src import MaskedStyleTransfer

# Initialize Masked NST solver
mnst = MaskedStyleTransfer(device='cuda')

# Run object-only style transfer (e.g. category_id=7 for car)
mnst.run(
    content_path="images/content/car.jpg",
    style_path="images/style/style2.jpg",
    category_id=7,  # COCO car class
    num_steps=300,
    save_path="results/masked_car_output.png"
)
```

### Option B: Interactive Jupyter Notebooks (`notebooks/`)

Launch Jupyter Notebook or Google Colab and run:
- `notebooks/01_Standard_Neural_Style_Transfer.ipynb`
- `notebooks/02_Object_Only_Neural_Style_Transfer.ipynb`

---

## 📊 Sample Results

| Content Image | Style Image | Stylized Result |
| :---: | :---: | :---: |
| ![Content](images/content/content.jpg) | ![Style](images/style/style.jpg) | ![Result](results/stylized_output.jpg) |

---

## 📜 References

1. Gatys, L. A., Ecker, A. S., & Bethge, M. (2015). *A Neural Algorithm of Artistic Style*. [arXiv:1508.06576](https://arxiv.org/abs/1508.06576)
2. Chen, L. C., et al. (2017). *Rethinking Atrous Convolution for Semantic Image Segmentation (DeepLabV3)*. [arXiv:1706.05587](https://arxiv.org/abs/1706.05587)

---

## 📄 License
This project is licensed under the [MIT License](LICENSE).
