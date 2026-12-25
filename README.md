# Handwritten Digit Classifier (MNIST CNN)

A PyTorch Convolutional Neural Network built from scratch to classify handwritten digits ('0–9') from the MNIST dataset, achieving **99.02% test accuracy** after 3 epochs.The notebook also includes an interactive HTML/JS drawing canvas to test the trained model on live mouse input inside Google Colab.

## Project Overview
- **Architecture(`MNISTCNN`):** Two convolutional layers(`1→32→64` filters with `ReLU` and max pooling) followed by two fully connected layers (`3136 → 128 → 10`).
- **Training Setup:** Trained using `CrossEntropyLoss` and the `Adam` optimizer(`lr=0.001`) with a batch size of `64` on a GPU runtime.
- **Sanity Checks:** Includes a dummy-input forward pass(`(1, 1, 28, 28)` → `(1, 10)`) to verify layer dimensions and tensor shape alignment before training.
- **Evaluation:** Tested on the 10,000-image MNIST test set using `model.eval()` and `torch.no_grad()`, reaching **`99.02%` accuracy**.
- **Saved Weights:** Trained model weights are exported as `mnist_cnn.pth` for quick reuse.

## Environment & Hardware
- **Platform:** Google Colab
- **Runtime:** **T4 GPU** (recommended for fast training) 

> **Note:** The HTML/JavaScript/base64 plumbing for the drawing canvas is lightweight AI-assisted boilerplate used purely to pass mouse drawings into the PyTorch model. The core ML pipeline—model architecture, training loop, shape verification, and evaluation was built from scratch.

## How to Run
1. Open `mnist_cnn.ipynb` via the **Open in Colab** badge and select **T4 GPU** (`Runtime→Change runtime type→T4 GPU`).
2. Run all cells top-to-bottom (`Runtime → Run all`).
3. Scroll to the **Interactive Inference Demo** at the bottom, draw a digit, and click **Predict**. *(The canvas doesn't run in GitHub's static preview.)*

## What I Learned
- Tracking tensor shapes end-to-end through convolutional, pooling, and linear layers (`[1, 1, 28, 28]` → `3136` → `128` → `10`).
- Handling PyTorch device placement (CPU vs. CUDA) and debugging shape/device mismatches.
- The difference between training with raw logits (`CrossEntropyLoss`) and inference with `torch.softmax()` + `torch.max()`.
- Why real-world mouse drawings sometimes misclassify on an MNIST-trained model (stroke thickness, bounding-box vs. center-of-mass centering).

## Future Improvements (v2.0)
- **Uncertainty / Abstention:** Right now `torch.max()` forces a guess even on ambiguous or non-digit scribbles. Planned v2.0 work includes confidence thresholding, adding an 11th "unknown" class, or logit calibration (temperature scaling) so the model can say *"I'm not sure."*
- **Center-of-Mass Alignment:** Replacing bounding-box centering with center-of-mass centering to better match the original MNIST dataset.
