# CIFAR-10 Project Notes

This is a first "starter" deep learning project to get myself reacquatined with basic processes. The task is to classify images (each one consisting of three RGB color channels with a spatial resolution of 32 x 32 pixels) as one of ten classes.
### Run 001 — SmallCNN baseline

**Question:** Can a two-block CNN learn useful features for CIFAR-10 classification?

**Setup**
- Data: 45,000 training / 5,000 validation images; split seed 0
- Model: two convolution blocks followed by a fully connected classifier (max pooling in between, ReLU activation)
- Batch size: 64
- Loss: cross-entropy
- Optimizer: SGG, lr = 0.01, momentum=0.9
- Epochs: 20
- Augmentation: none
- Hardware: Apple MPS

**Results**
- Best validation accuracy: 71.72%
- Training accuracy at the selected epoch: found at epoch=6, 80.78%
- Mean epoch time: 4.32s 
- Parameter count: 545,098

**Interpretation:** 
The model learns useful representations udring first six epochs. Subsequent training reduces empirical risk but does not improve generalization! Increasing validation cross-entropy with relatively constant accuracy suggests increasingly confident errors. There is substantial evidence of overfitting.
---

## Architecture notes

### SmallCNN baseline

- **Padding:** Adds pixels around an image before convolution. Here, with a `3×3` kernel, stride 1, and padding 1, a `32×32` feature map remains `32×32`. Without padding, it becomes `30×30`.
- **ReLU:** Adds nonlinearity between layers. Without nonlinear activations, just be a linear mapping.
- **Max pooling:** Reduces spatial resolution and the computation needed by later layers. It also discards spatial detail, so we have to be deliberate about when to use it.

### Choosing an architecture

1. Start with a credible baseline and verify the data and training pipeline.
2. Compare training and validation performance. If both are poor, investigate capacity, optimization, and data quality. If training is strong but validation is weak, investigate generalization before increasing capacity.
3. Change one meaningful factor at a time 
4. Measure computational cost alongside accuracy, for example parameter count, training time, memory use, and inference latency.
5. When application performance is the goal, just compare against established architectures 