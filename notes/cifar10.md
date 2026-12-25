# CIFAR-10 Project Notes

This is a first "starter" deep learning project to get myself reacquatined with basic processes. The task is to classify images (each one consisting of three RGB color channels with a spatial resolution of 32 x 32 pixels) as one of ten classes.

We test the following experiments to familiarize ourselves with basic optimization techniques. The interventions tested and their hypotheses are listed as follows:

Run 001 (Baseline): establish reference performance
Run 002 (Weight Decay): discouraging large weights improves generalization
Run 003 (Dropout): reducing reliance on individual activations improves generalization
Run 004 (Performance baseline): establish training thoroughout
Run 005 (GPU metric accumulation): reduce cpu-gpu synchronization

### Run 001 — SmallCNN baseline

**Question:** Can a two-block CNN learn useful features for CIFAR-10 classification?

**Setup**
- Data: 45,000 training / 5,000 validation images; split seed 0
- Model: two convolution blocks followed by a fully connected classifier (max pooling in between, ReLU activation)
- Batch size: 64
- Loss: cross-entropy
- Optimizer: SGD, lr = 0.01, momentum=0.9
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

### Run 002 - introducing weight decay

**Hypothesis:** L2 regularization improves generalization by encouraging smaller parameter magnitudes.

**Setup**
Same as above, with weight-decay = 0.0005

**Results**
- Best validation accuracy: 73.00%
- Training accuracy at the selected epoch: found at epoch = 20, 99.98%
- Mean epoch time: 4.33s 
- Parameter count: 545,098

**Interpretation:** 
Weight decay improved held-out performance but did not prevent the model from overfitting. Increasingly though, this model with weight decay achieved *higher* final training accuracy. 

This could be because regularization changes the optimization trajectory, encouraging smaller weights, but not neccesairly preventing a network with sufficient capacity from fitting all training examples. It also doesn't guarantee that optimization will follow the same path as the unregularized model.

We also notice that the "best epoch" depends on the metric. By minimal validation loss, this was found at epoch 6. But by greatest validation accuracy, this was found at epoch 20.
---

## L2 Regularization and Weight Decay

Regularized objective:

$$
J(\theta) = \mathcal{L}(\theta)
+ \frac{\lambda}{2}\|\theta\|_2^2
$$

Gradient:

$$
\nabla J(\theta) =
\nabla\mathcal{L}(\theta) + \lambda\theta
$$

Vanilla SGD update:

$$
\theta_{t+1} = (1-\eta\lambda)\theta_t
- \eta\nabla\mathcal{L}(\theta_t)
$$

- Penalizes large parameter magnitudes and can reduce overfitting.
- Introduces a bias-variance tradeoff.
- Excessive regularization can cause underfitting.
- PyTorch SGD supports L2 regularization through `weight_decay`.
- Optimizer-based weight decay is not included in the reported
  criterion loss.
- With adaptive optimizers, L2 regularization and decoupled weight
  decay are not generally equivalent (see AdamW).

## Run 003 - Dropout

**Hypothesis:** Introducing dropout in the fully connected classifier may reduce overfitting.

### Setup
- Dropout probability: 0.3
- Weight Decay: 0
- Remaining hyperparams same as Run 001

### Reuslts
- Peak validation accuracy: ~72.2%
- Min. validation loss: ~0.845
- Final training accuracy: ~94%

### Observations
- dropout slowed training convergence
- delayed deteriotation in validation loss
- increasing validation loss despite stable accuracy suggests increasingly confident misclassifications

Also, dropout was only active during training, not during validation, which complicates a direct comparison. Dropout probability has not been tuned.

## Runs 004-005 - GPU performance optimization

**Hypothesis:** Reducing CPU-GPU synchronization during metric accumulation improves training throughput without affecting model performance

### Setup
- same architecture and hyperparams as Run 001 as per usual
- 10 epochs instead of 25
- hardware: apple mps cuz im lazy
- exclude first epoch from performance summaries to account for warm-up overhead

004: extracts scalar metrics using .item() every batch
005: accumulates metrics on GPU instead and extracts once per epoch

### Background
GPU operations execute asynchronously, allowing the CPU to continue submititng work while the GPU performs computations.

Calling '.item()' on a GPU tensor requires its numerical value to become available to the CPU, potentially forcing synchronization and reducing execution overlap.

Instead, we can accumulate metrics directly on the GPU using scalar tensors, then detaching the loss would prevent uneneccesary retention of the computation graph!

### Benchmarking

- use `perf_counter()` to measure elapsed wall-clock time.
- synchronize GPU operations before and after timed regions
  to ensure all outstanding computations have completed.
- measure training and validation time separately.
- report median performance to reduce sensitivity to outliers.

Throughput:

$$
\text{Throughput} = \frac{N_{\text{train}}}{T_{\text{train}}}
$$

Speedup:

$$
S = \frac{T_{\text{baseline}}}{T_{\text{optimized}}}
$$

### Limitations

- Performance measurements are hardware-dependent.
- Apple silicon uses unified memory, so results may differ
  on discrete GPUs with separate device memory.
- Benchmarking measures end-to-end training performance,
  including data loading and preprocessing.