# MicroGrad: MLP from Scratch  

A **lightweight, from-scratch implementation** of a **Multi-Layer Perceptron (MLP)** with **automatic differentiation (autograd)** — inspired by Andrej Karpathy’s *MicroGrad*.  

Built **entirely with NumPy** — no PyTorch, TensorFlow, or other ML frameworks. Perfect for understanding the **core mechanics of neural networks and backpropagation**.

---

## Features

- **Custom `Tensor`** class with:
  - Value & gradient tracking
  - Arithmetic operations (`+`, `*`, `**`)
  - Activation functions (`ReLU`, `tanh`, `sigmoid`)
  - `.backward()` for gradient computation

- **Neuron**, **Layer**, and **MLP** classes
- Manual **forward & backward pass**
- **Gradient descent training loop**
- Loss visualization (MSE on regression tasks)

---

## Tools & Libraries

```bash
pip install numpy matplotlib
```

- **NumPy** – Array operations, random initialization
- **Matplotlib** – Plotting functions and loss curves

---

## Project Structure

```bash
micrograd-mlp-from-scratch/
│
├── mlp_from_scratch.ipynb    # Main notebook (full implementation)
└── README.md                 # This file
```

---

## How It Works

### 1. Define a Function to Approximate
```python
def f(x): return x**2 + 3*x - 4
```

### 2. Build the MLP
```python
mlp = MLP(n_inputs=1, layer_sizes=[16, 16, 1])
```

### 3. Train on Data
```python
for i in range(100):
    # Forward
    preds = [mlp([x]) for x in xs]
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, preds))
    
    # Backward
    for p in mlp.parameters(): p.grad = 0
    loss.backward()
    
    # Update
    for p in mlp.parameters():
        p.data += -0.01 * p.grad
```

### 4. Watch Loss Drop
```
Epoch 0:  loss = 1.234
...
Epoch 99: loss = 0.01296
```

---

## Sample Output

```python
mlp([0.0])    → Tensor(-3.98)  (target: -4.0)
mlp([1.0])    → Tensor(0.02)   (target: 0.0)
```

> Model learns to approximate `f(x) = x² + 3x - 4` with **<1% error**.

---

## How to Run

1. **Clone the repo**:
   ```bash
   git clone https://github.com/RezaSoltanpour/micrograd-mlp-from-scratch.git
   cd micrograd-mlp-from-scratch
   ```

2. **Install dependencies**:
   ```bash
   pip install numpy matplotlib
   ```

3. **Open in Jupyter or Colab**:
   ```bash
   jupyter notebook mlp_from_scratch.ipynb
   ```

4. Run all cells → see plots, loss curve, and predictions.

---

## Key Insights

- **Backpropagation is just chain rule** — implemented manually
- **Gradients flow correctly** through layers and activations
- **Even small networks can fit smooth functions**
- **No magic** — every weight update is explicit

---

## Next Steps & Ideas

- Add **SGD with momentum**
- Train on **XOR classification**
- Extend to **MNIST (flattened)**
- Add **learning rate scheduling**
- Save/load model parameters

---

## GitHub

`github.com/RezaSoltanpour/micrograd-mlp-from-scratch`  
*Reza Soltanpour — AI & Deep Learning Fundamentals*  
*November 2025*