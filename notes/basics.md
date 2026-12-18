# Cumulative notes on misc. concepts, syntax, or common mistakes

### Data Preparation
*Training*: Estimate model params thru optimization
*Validation*: Select hyperparams, checkpoints, architectures
*Test*: Evaluate final selected model on unseen data

**Data leakage** occurs when information that should be unavailable to the training process influences the model or its selection. For example:

* Calculating normalization statistics using entire dataset instead of just training
* Randomly splitting overlapping time-series windows
* Having observations form the same patient in training and test sets
* Selecting hyperparams based on test performance.

An iid dataset can generally use a random split, but we have to be more careful about splitting strategies with time series, grouped observations, and other dependent data!

### Feature Scaling
Generally can standardize data as 

$$
x'_{ij} = \frac{x_{ij}-\mu_j}{\sigma_j}
$$

Differently scaled features can produce poorly-conditioned objectives, so normalization can improve conditioning of the optimization problem and make gradient-based learning more effective.

Implementation notes:
* fit preprocessing on training data only, then reuse same statistics during inference
* be sure to handle zero-variance features with clipping or replacement

```python
mean = X_train.mean(dim=0, keepdim=True)
std = X_train.std(dim=0, keepdim=True)
std = torch.where(std < 1e-8, torch.ones_like(std), std)
```

### Datasets and DataLoaders

- 'Dataset': defines how to retrieve individual observations
- 'DataLoader': handles batching, shuffling, and parallel data loading
- 'TensorDataset(X, y)': pairs corresponding inputs and targets

| Argument | Purpose |
|---|---|
| `batch_size` | Number of samples per batch |
| `shuffle` | Randomizes sample ordering |
| `num_workers` | Parallel data loading via subprocesses |
| `pin_memory` | Can accelerate CPU-to-CUDA transfers |
| `drop_last` | Discards incomplete final batch |

Shuffle training data to vary stochastic gradient estimates.
Keep validation/test ordering fixed for consistent evaluation.

## Tensor Shapes and Syntax

| Task | Input | Output | Target |
|---|---|---|---|
| Regression | `(B, D)` | `(B, 1)` | `(B, 1)` |
| Multiclass classification | `(B, D)` | `(B, C)` | `(B,)` |
| Image classification | `(B, C_in, H, W)` | `(B, C_out)` | `(B,)` |

Classification targets typically contain integer class IDs (`torch.long`).

| Syntax | Purpose |
|---|---|
| `x.size(0)` | Get batch size |
| `x.unsqueeze(dim)` | Insert a singleton dimension |
| `x.squeeze(dim)` | Remove a singleton dimension |
| `x.mean(dim=0)` | Reduce over samples |
| `x.argmax(dim=1)` | Get predicted class per sample |
| `x.item()` | Convert scalar tensor to Python scalar |
| `x.detach()` | Detach from computation graph |
| `x.to(device)` | Move tensor to specified device |

Common mistakes:
- Combining `(B, 1)` and `(B,)` tensors broadcasts to `(B, B)`.
- `x.size()` returns the entire shape, not batch size.
- `nn.Linear` expects the number of input features, not batch size.
- Model parameters, inputs, and targets must be on compatible devices.

## Training and Optimization

### Standard Training Step

```python
model.train()

for X_batch, y_batch in train_loader:
    optimizer.zero_grad()
    y_pred = model(X_batch)
    loss = loss_fn(y_pred, y_batch)
    loss.backward()
    optimizer.step()
```

- `zero_grad()`: Clear accumulated gradients.
- `backward()`: Compute gradients through the chain rule and populate `.grad`.
- `step()`: Update parameters according to the optimizer's rule.

PyTorch accumulates gradients by default, so we MUST clear them before each independent update unless intentionally using gradient accumulation.

### Gradient Descent

$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}(\theta_t)
$$

Note very large learning rate can overshoot the minimum, causing oscillation or divergence.

### Batch Size

- Epoch: One pass through the training dataset.
- Step: One optimizer update.

$$
\text{steps per epoch}=\left\lceil\frac{N}{B}\right\rceil
$$

Smaller batches produce noisier gradient estimates and more updates per epoch.
Larger batches generally require more memory but may improve throughput.

Changing batch size while fixing epochs also changes the number of optimizer updates.

## Loss Functions and Metrics

| Task | Common losses | Metrics |
|---|---|---|
| Regression | MSE, MAE, Huber | RMSE, MAE, R² |
| Binary classification | Binary cross-entropy | Accuracy, F1, AUROC |
| Multiclass classification | Cross-entropy | Accuracy, precision, recall, F1 |

- RMSE = sqrt(MSE), making the error interpretable in the original target units.
- MSE and RMSE emphasize large errors more strongly than MAE.
- Logits are raw, unnormalized model scores.

```python
logits = model(X_batch)
loss = nn.CrossEntropyLoss()(logits, labels)

predictions = logits.argmax(dim=1)
probabilities = logits.softmax(dim=1)
```

Do not apply softmax before `CrossEntropyLoss` or sigmoid before `BCEWithLogitsLoss`, cuz these losses already handle the corresponding transformations!

Softmax is unnecessary for argmax because it preserves ordering.

## Debugging and Experimentation

| Observation | Possible explanation |
|---|---|
| Both losses decrease and stabilize | Healthy convergence |
| Training improves, validation worsens | Overfitting |
| Both losses remain high | Underfitting, poor optimization, or data issues |
| Loss decreases slowly | Learning rate, scaling, or optimizer issues |
| Loss oscillates or diverges | Potentially excessive learning rate |
| Loss becomes NaN | Numerical instability, invalid inputs, exploding gradients |

### Generalization and Model Confidence

- Empirical risk measures performance on the training dataset.
- Expected risk measures performance over the underlying distribution,
  estimated using held-out data.
- Lower training loss does not guarantee improved generalization.
- The generalization gap measures the difference between training and
  held-out performance.
- Early stopping acts as a form of regularization.
- Cross-entropy may increase while accuracy remains constant if the model
  becomes more confident in incorrect predictions.
- Calibration measures whether predicted probabilities correspond to
  empirical frequencies of correctness.