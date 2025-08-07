# Perceptron Model Demonstration

This project demonstrates the implementation and usage of a perceptron model using both:
- A **custom-built Perceptron from scratch**
- Scikit-learn's **built-in Perceptron class**

The goal is to provide a clear understanding of how the Perceptron works internally and compare it with a standard library implementation.

---

## 🧠 Table of Contents

- [Introduction](#introduction)
- [Dataset Generation](#dataset-generation)
- [Perceptron from Scratch](#perceptron-from-scratch)
- [Scikit-learn Perceptron](#scikit-learn-perceptron)
- [Results and Comparison](#results-and-comparison)
- [Dependencies](#dependencies)
- [Usage](#usage)

---

## 📌 Introduction

The Perceptron is a linear binary classifier that forms the foundation for neural networks. This notebook implements the Perceptron manually to visualize how weights are updated during training, and compares the results with the optimized version from the Scikit-learn library.

---

## 📊 Dataset Generation

A synthetic dataset is created using `sklearn.datasets.make_classification()` with:
- 2 features
- 2 classes
- Clearly separable points (for better visualization and learning)

---

## 🔧 Perceptron from Scratch

A minimal implementation of the Perceptron algorithm is done manually using NumPy:
- Weight initialization
- Step activation function
- Manual weight and bias updates using the Perceptron learning rule

Sample structure:

```python
def step(x):
    return 1 if x >= 0 else 0

def perceptron(x, y):
    x = np.insert(x, 0, 1, axis=1)         # Add bias term
    weights = np.ones(x.shape[1])         # Initialize weights
    lr = 0.1                               # Learning rate

    for i in range(1000):
        j = np.random.randint(0, len(x))  # Random sample
        y_hat = step(np.dot(x[j], weights))
        weights += lr * (y[j] - y_hat) * x[j]

    return weights[0], weights[1:]
```

---

## 🧪 Scikit-learn Perceptron

Scikit-learn’s `Perceptron` class is used to fit the same dataset. It uses:
- Efficient optimization routines
- Optional regularization
- Support for multi-class classification

```python
from sklearn.linear_model import Perceptron
model = Perceptron()
model.fit(X, y)
```

---

## ✅ Results and Comparison

- Accuracy and decision boundaries are compared between the custom and Scikit-learn Perceptron.
- Optional plots can be generated to visualize how each model classifies the dataset.
- Key metrics: accuracy, number of misclassifications, convergence speed.

---

## 📦 Dependencies

Install with:

```bash
pip install numpy matplotlib scikit-learn
```

---

## 🚀 Usage

1. Clone the repo:

```bash
git clone https://github.com/your-username/perceptron-comparison.git
cd perceptron-comparison
```

2. Run the Jupyter notebook:

```bash
jupyter notebook perceptron_comparison.ipynb
```

3. Follow the cells to generate dataset, train both models, and compare outputs.

---

