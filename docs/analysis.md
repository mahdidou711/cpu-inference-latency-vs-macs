# Analysis: does CPU latency follow parameters or MACs?

All latencies in this document come from the frozen snapshot in `data/latency_measurements.csv`, measured with PyTorch 2.15.0+cpu (`PyTorch 2.15.0+cpu`) on an Intel Core i5-1335U (x86-64), one intra-op thread, float32, eager mode; the environment is recorded in `data/measurement_environment.json`. Accuracies come from `data/accuracy_runs.csv` (short training runs, one seed, measured outside this repository). Every statistic below is computed from these two files by `src/cpu_latency/analysis.py` and is checked against this text by `tests/test_documentation.py`. Re-measuring with `make bench` gives different absolute values on any other machine or software stack; the qualitative conclusions are what transfer.

## 1. Models and cost measures

Two families, each scaled by an integer width multiplier `w` (definitions in `src/cpu_latency/architectures.py`):

- **MLP:** flatten, Linear(in, 64 w), ReLU, Linear(64 w, 10).
- **CNN:** Conv3x3(c, 8 w), ReLU, MaxPool2, Conv3x3(8 w, 16 w), ReLU, MaxPool2, flatten, Linear(·, 64 w), ReLU, Linear(64 w, 10).

Parameters measure storage; MACs (multiply-accumulates of one forward pass of one image, Conv2d and Linear layers only) measure arithmetic work. The two differ by a factor of 1.0 to 8.6 across these models (`assets/params_vs_macs.png`): an MLP performs one MAC per weight, a convolution reuses each weight over the whole feature map. At about 52,000 parameters, `MLP-w1` needs 50,816 MACs and `CNN-w1` 333,056.

### Fashion-MNIST against CIFAR-10

Only two layers change with the input shape. `conv1` has three input channels instead of one (weights ×3) and a 32 x 32 instead of 28 x 28 output (MACs ×3.92 in total). `fc1` receives a flattened 8 x 8 map instead of 7 x 7 after two 2 x 2 poolings, so its weights and MACs grow by 64/49 = 1.31. Parameters rise by ×1.30 at both widths, MACs by ×1.75 (w1) and ×1.55 (w2): `fc1` dominates storage, the convolutions dominate arithmetic.

## 2. Accuracy against cost

Float test accuracy (10,000 images, binomial standard error 0.3 to 0.5 point):

| Step | Parameters | MACs | Float test accuracy |
|---|---|---|---|
| MLP-w1 to CNN-w1 (2 epochs) | ×1.02 | ×6.55 | +2.92 points (83.67 to 86.59) |
| MLP-w1 to MLP-w2 (2 epochs) | ×2.00 | ×2.00 | +1.34 points (83.67 to 85.01) |
| CNN-w1 to CNN-w2 (2 epochs) | ×3.97 | ×3.66 | +1.89 points (86.59 to 88.48) |

Changing the layer type buys the largest gain for almost no storage, and `CNN-w1` beats `MLP-w2` with 0.51 times its parameters and +1.58 points, at 3.3 times its MACs. Doubling the width of the wrong architecture is the worst use of storage. For the width-2 Fashion-MNIST CNN, accuracy against training length (1, 2, 3, 5 epochs) is 86.82, 88.48, 89.24 and 89.65 %: the gains shrink from +1.66 points (epoch 1 to 2) to +0.76 (2 to 3) and +0.41 over the last two epochs. CIFAR-10 accuracy (50.53 and 56.16 %) is far below the Fashion-MNIST level after 2 epochs, and doubling the width gains 5.63 points there.

**Post-training INT8 quantization.** The accuracy change between the float and the quantized model lies between -0.46 and +0.11 point for all nine runs, the largest drop (-0.46) being on the 56 % CIFAR-10 model. All other changes are within one binomial standard error of the test set (0.3 to 0.4 point), so float and INT8 models are statistically indistinguishable for these small ReLU networks. These accuracies are inputs to this repository, not outputs (see the limits below).

## 3. Latency protocol

| Element | Setting |
|---|---|
| Model state | `eval()`, `torch.no_grad()`, seeded random weights (latency does not depend on weight values) |
| Input | fixed seeded float32 tensor |
| Threads | 1 intra-op, 1 inter-op |
| Batch 1 | 200 warm-up passes, 2,000 timed passes |
| Batch 64 | 20 warm-up passes, 300 timed passes |
| Timer | `time.perf_counter_ns`, one measurement = one forward pass of the whole batch |
| Rounds | 3 independent rounds per model and batch (model rebuilt, new warm-up) |
| Statistic | median of each round; reported latency = median of the three round medians |

Warm-up removes first-call effects; the median resists scheduler interruptions that inflate the mean and the maximum; one thread makes the result independent of the thread pool.

**Measurement floor** (`assets/latency_spread.png`). The interquartile range of single passes inside a round is 6.3 to 13.3 % of the median at batch 1 and 4.7 to 8.3 % at batch 64. Between rounds the median moves by 2.5 to 13.2 % at batch 1 and by 3.6 to 16.1 % at batch 64, except for `CNN-w1` (Fashion-MNIST) at batch 64, where one round is 49 % above the others. The machine was not idle during the run (1-minute load average 2.28 at start), so differences between models below about 15 % are not significant; the models compared below differ by factors of 1.2 to 167.

## 4. Results

| Model | MACs | Batch 1 (ms) | Batch 64 (ms) | GMAC/s at batch 1 | GMAC/s at batch 64 |
|---|---:|---:|---:|---:|---:|
| fashion-mnist MLP-w1 | 50,816 | 0.0229 | 0.1484 | 2.2 | 21.9 |
| fashion-mnist MLP-w2 | 101,632 | 0.0268 | 0.2587 | 3.8 | 25.1 |
| fashion-mnist CNN-w1 | 333,056 | 0.1210 | 6.8503 | 2.8 | 3.1 |
| cifar10 CNN-w1 | 582,272 | 0.1619 | 8.6756 | 3.6 | 4.3 |
| fashion-mnist CNN-w2 | 1,218,048 | 0.2625 | 18.8576 | 4.6 | 4.1 |
| cifar10 CNN-w2 | 1,885,440 | 0.3378 | 24.8248 | 5.6 | 4.9 |

Throughput = MACs x batch size / median latency (`assets/throughput_gmacs.png`).

### Does latency follow parameters or MACs?

Six distinct models, latency fitted against each cost measure (`assets/latency_vs_macs.png`):

| Batch | Rank correlation | Power law in MACs | Power law in parameters |
|---|---|---|---|
| 1 | Spearman 1.00 with MACs and 0.83 with parameters | MACs: exponent 0.80 (R² 0.97) | parameters: exponent 1.01 (R² 0.39) |
| 64 | Spearman 1.00 with MACs and 0.83 with parameters | MACs: exponent 1.53 (R² 0.94) | parameters: exponent 1.76 (R² 0.32) |

**Latency follows MACs, not parameters.** The latency ranking of the models is exactly their MAC ranking at both batch sizes, while parameters explain less than 40 % of the variance of log-latency. The clearest pair has the same storage: `CNN-w1` has 1.02 times the parameters of `MLP-w1` but is ×5.28 slower at batch 1 and ×46.17 slower at batch 64.

## 5. Interpretation

**Batch 1: a fixed per-call overhead.** A straight-line fit of latency against MACs gives, at batch 1, intercept 0.036 ms, slope 0.17 ms per million MACs (R² 0.96): a near-constant cost per forward call (operator dispatch, tensor allocation for each layer) that dominates the smallest model. Doubling the MLP width doubles its MACs but raises its batch-1 latency by only ×1.17. The power-law exponent below 1 (0.80) and the apparent throughput, which rises with model size (2.2 GMAC/s for `MLP-w1`, 5.6 for `cifar10 CNN-w2`), say the same thing: at batch 1 the measurement reflects the software stack as much as the arithmetic.

**Batch 64: amortisation, and the layer type decides.** At batch 64 the same fit gives intercept 0.396 ms, slope 13.72 ms per million MACs (R² 0.98), with a much smaller relative overhead. The dense MLPs become matrix-matrix products in which every weight is reused 64 times: their throughput reaches 21.9 to 25.1 GMAC/s for the MLPs, and their per-image time falls ×9.88 (`MLP-w1`) and ×6.63 (`MLP-w2`) against batch 1. The CNNs gain little or lose: per-image time changes by ×1.13 and ×1.19 for the two w1 CNNs and ×0.89 and ×0.87 for the two w2 CNNs, and their throughput stays at 3.1 to 4.9 GMAC/s for the CNNs. Convolutions already reuse each weight inside one image, so batching adds no reuse, while the activations of a batch become large (the `conv1` output of the Fashion-MNIST `CNN-w2` alone is 64 x 16 x 28 x 28 float32 values, 3.2 MB). At batch 64 the efficiency order therefore reverses: MLPs execute 4.5 to 8.1 times more MACs per second than CNNs, which is why the exponent against MACs exceeds 1 (1.53): the models with more MACs are also the ones executed less efficiently. The relation between latency and MACs is monotonic but not proportional across layer types.

**Reading through a roofline.** A dense layer at batch 1 has low arithmetic intensity (each weight is used once) and is bandwidth-bound; batching raises the intensity. The batch-64 MLP gain follows that mechanism, but on a CPU whose caches hold all weights here (at most 1.07 MB in float32) and with Python dispatch in the loop, memory traffic and software overhead cannot be separated by these measurements. They illustrate the trend; they do not test a roofline model quantitatively.

## 6. Limits

- One CPU (Intel Core i5-1335U), one thread, float32, PyTorch eager mode, one software version. Absolute values do not transfer to another machine, to multi-threaded execution, to compiled or INT8 inference, or to fixed-function accelerators, whose execution model (compiled instruction stream, no per-call dispatch, channel-parallel MAC arrays, batch 1) differs from the one measured here.
- Six architectures, two input shapes, two widths: the correlations are computed on six points. The ranking result (Spearman 1.00) is a statement about these models, not a general law; the exponents depend on the mix of MLPs and CNNs.
- The machine carried background load during the run; one round of one model is 49 % off the others (kept in the data, absorbed by the median of rounds).
- Accuracies are from 1 to 5 epochs of training with one seed, so accuracy differences of a fraction of a point are within noise. The training and quantization runs are not reproducible from this repository.
- Latency is measured on seeded random weights; for dense float32 kernels this does not matter, for sparsity-sensitive kernels it would.
