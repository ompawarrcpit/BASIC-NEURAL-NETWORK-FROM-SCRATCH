# NeuroDigits – Basic Neural Network from Scratch

**NeuroDigits** is a complete, end-to-end handwritten digit recognition (`0–9`) application featuring a **3-layer Artificial Neural Network (ANN) built entirely from scratch using Python and NumPy**. No machine learning or deep learning frameworks (such as TensorFlow, PyTorch, Keras, or Scikit-learn) are used for model initialization, forward propagation, loss calculation, backpropagation, optimization, evaluation, or prediction.

The project also includes an interactive **Streamlit** web dashboard with Dark/Light themes, a custom HTML5 drawing canvas, image upload preprocessing, live training visualization, and performance analytics.

---

## Project Objectives

1. Implement a multi-layer feedforward neural network manually in vectorized NumPy (`784 → 128 → 10`).
2. Load, parse, normalize, and split the canonical MNIST IDX dataset using pure Python and NumPy.
3. Implement ReLU, Softmax, Categorical Cross-Entropy Loss, chain-rule Backpropagation, and Mini-Batch Gradient Descent from first principles.
4. Provide an interactive web dashboard for exploring data, training live, drawing/uploading digits for prediction, and inspecting performance metrics.
5. Persist and reload trained parameters cleanly via compressed `.npz` archives.

---

## Technologies Used

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| Core Math & ANN | **Python 3.10+ & NumPy** | Matrix operations, activations, loss, backpropagation, gradient descent |
| Web Dashboard | **Streamlit** | Multi-page interactive UI, Dark/Light themes, live training progress |
| Drawing Pad | **HTML5 Canvas Component** | Custom zero-dependency bidirectional drawing pad |
| Visualization | **Matplotlib** | Loss curves, accuracy curves, confusion matrix, probability charts |
| Image Processing | **Pillow (PIL) & NumPy** | Image validation, inversion, bounding-box crop, center-of-mass alignment |
| Tabular Analytics | **Pandas** | Training history and per-digit classification metric tables |

---

## Neural Network Architecture

NeuroDigits implements a dense 3-layer Artificial Neural Network:

```text
Input Layer (784)  ───►  Hidden Layer (128, ReLU)  ───►  Output Layer (10, Softmax)
  28×28 pixels             He Initialization               Digits 0–9 probabilities
  Normalized [0,1]         100,480 parameters              1,290 parameters
```

- **Input Layer:** 784 neurons corresponding to flattened `28 × 28` grayscale pixel intensities scaled to `[0.0, 1.0]`.
- **Hidden Layer:** 128 neurons using **He initialization** (`W1 ~ N(0, sqrt(2 / 784))`), zero-initialized biases, and **ReLU** activation.
- **Output Layer:** 10 neurons using **Xavier initialization** (`W2 ~ N(0, sqrt(1 / 128))`), zero-initialized biases, and **Softmax** activation.
- **Total Trainable Parameters:** `(784 × 128 + 128) + (128 × 10 + 10) = 101,770`.

---

## Mathematical Explanation

### 1. Forward Propagation

Given an input batch $X \in \mathbb{R}^{m \times 784}$:

$$Z^{[1]} = X W^{[1]} + b^{[1]}, \qquad A^{[1]} = \text{ReLU}(Z^{[1]}) = \max(0, Z^{[1]})$$

$$Z^{[2]} = A^{[1]} W^{[2]} + b^{[2]}, \qquad A^{[2]} = \text{Softmax}(Z^{[2]})$$

Numerically stable Softmax shifts each row by its maximum logit before exponentiation:

$$\text{Softmax}(z)_k = \frac{\exp(z_k - \max(z))}{\sum_{j=0}^{9} \exp(z_j - \max(z))}$$

### 2. Cross-Entropy Loss

With one-hot target matrix $Y \in \{0, 1\}^{m \times 10}$:

$$\mathcal{L}(Y, A^{[2]}) = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=0}^{9} Y_{i,k} \log\big(\text{clip}(A^{[2]}_{i,k}, \epsilon, 1 - \epsilon)\big)$$

### 3. Backpropagation (Chain Rule)

Combining Softmax and Cross-Entropy gives the clean output-layer error gradient:

$$\frac{\partial \mathcal{L}}{\partial Z^{[2]}} = \frac{A^{[2]} - Y}{m}$$

$$\frac{\partial \mathcal{L}}{\partial W^{[2]}} = (A^{[1]})^T \frac{\partial \mathcal{L}}{\partial Z^{[2]}}, \qquad \frac{\partial \mathcal{L}}{\partial b^{[2]}} = \sum_{i=1}^{m} \left(\frac{\partial \mathcal{L}}{\partial Z^{[2]}}\right)_i$$

Propagating back through $W^{[2]}$ and the ReLU gate:

$$\frac{\partial \mathcal{L}}{\partial A^{[1]}} = \frac{\partial \mathcal{L}}{\partial Z^{[2]}} (W^{[2]})^T, \qquad \frac{\partial \mathcal{L}}{\partial Z^{[1]}} = \frac{\partial \mathcal{L}}{\partial A^{[1]}} \odot \mathbb{I}(Z^{[1]} > 0)$$

$$\frac{\partial \mathcal{L}}{\partial W^{[1]}} = X^T \frac{\partial \mathcal{L}}{\partial Z^{[1]}}, \qquad \frac{\partial \mathcal{L}}{\partial b^{[1]}} = \sum_{i=1}^{m} \left(\frac{\partial \mathcal{L}}{\partial Z^{[1]}}\right)_i$$

### 4. Gradient Descent Update

For learning rate $\eta$:

$$\theta \leftarrow \theta - \eta \frac{\partial \mathcal{L}}{\partial \theta} \quad \forall \theta \in \{W^{[1]}, b^{[1]}, W^{[2]}, b^{[2]}\}$$

---

## Folder Structure

```text
neurodigits/
├── app.py                        # Multi-page Streamlit web dashboard
├── train_and_export.py           # CLI training & artifact export script
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation
│
├── neural_network/
│   ├── __init__.py
│   ├── model.py                  # NeuroDigitsNN class (forward, train, save/load)
│   ├── activations.py            # ReLU, ReLU derivative, stable Softmax
│   ├── loss.py                   # One-hot encoding & Cross-Entropy loss
│   ├── backpropagation.py        # Manual chain-rule gradient computation
│   └── optimizer.py              # GradientDescentOptimizer
│
├── dataset/
│   ├── __init__.py
│   └── dataset_loader.py         # Pure Python/NumPy MNIST IDX downloader & parser
│
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py          # Upload validation & MNIST centering pipeline
│   ├── visualization.py          # Dark/Light Matplotlib figures & logo generator
│   ├── evaluation.py             # Pure NumPy confusion matrix & F1/precision/recall
│   ├── canvas.py                 # Streamlit canvas wrapper
│   └── canvas_component/
│       └── index.html            # Custom interactive HTML5 drawing pad
│
├── models/
│   └── saved_weights.npz         # Trained model parameters & training history
│
├── assets/
│   └── logo.png                  # Project logo
│
├── outputs/
│   ├── loss_curve.png            # Training & test loss plot
│   ├── accuracy_curve.png        # Training & test accuracy plot
│   └── confusion_matrix.png      # 10×10 test set confusion matrix
│
└── tests/
    └── test_neurodigits.py       # Unit tests & finite-difference gradient check
```

---

## Installation & Execution (Windows)

1. **Navigate to the project directory:**
   ```powershell
   cd neurodigits
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
   *(If `pip` is restricted on Windows, run `python -m pip install -r requirements.txt`.)*

4. **(Optional) Train via CLI and export model weights & output plots:**
   ```powershell
   python train_and_export.py
   ```

5. **Launch the Streamlit Dashboard:**
   ```powershell
   streamlit run app.py
   ```
   *(Or `python -m streamlit run app.py`.)*

6. **Run the Unit Test Suite:**
   ```powershell
   python -m pytest tests/test_neurodigits.py -v
   ```

---

## Outputs & Visual Artifacts

Generated outputs from training are saved automatically to `outputs/`:

- **Loss Curve:** `outputs/loss_curve.png`
- **Accuracy Curve:** `outputs/accuracy_curve.png`
- **Confusion Matrix:** `outputs/confusion_matrix.png`

*(Add your Streamlit dashboard screenshots here after running `streamlit run app.py`.)*

---

## Future Enhancements

- Support configurable multi-hidden-layer architectures (e.g., `784 → 256 → 128 → 10`) and L2 weight decay / Dropout regularization in pure NumPy.
- Add Adam and RMSprop optimizers alongside Momentum SGD.
- Export layer-1 `784 → 128` learned receptive-field weight visualizations in the Performance Analytics page.
- Add batch upload evaluation for testing multiple custom handwritten digit images at once.
