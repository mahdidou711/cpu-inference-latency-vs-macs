# cpu-inference-latency-vs-macs

A PyTorch benchmark of CPU inference latency for small MLP and CNN classifiers (Fashion-MNIST and CIFAR-10 input shapes), testing whether latency follows the parameter count or the multiply-accumulate (MAC) count. On one Intel Core i5-1335U thread the latency ranking of six models is exactly their MAC ranking (Spearman 1.00) and only partly their parameter ranking (0.83), at batch 1 and at batch 64.

![Float test accuracy against median CPU latency, batch 1 and batch 64](assets/accuracy_vs_latency.png)

*Accuracy from short training runs (one seed); latency measured on the host described below.*

## What this project shows

- **Latency tracks MACs, not parameters.** Log-log power-law fits give R² 0.97 against MACs and 0.39 against parameters at batch 1 (0.94 and 0.32 at batch 64). `CNN-w1` has 1.02 times the parameters of `MLP-w1` and is 5.28 times slower at batch 1, 46.17 times slower at batch 64.
- **The relation is monotonic, not proportional.** Batch 1 is dominated by a fixed per-call overhead (about 0.04 ms intercept); at batch 64 the dense MLPs reach 21.9 to 25.1 GMAC/s while the CNNs stay at 3.1 to 4.9 GMAC/s, so the layer type changes the cost per MAC.
- **Everything is regenerable.** Closed-form parameter and MAC counts are checked against forward-hook counts; statistics, figures and the table below come from one frozen measurement snapshot, and a test checks this README against it.

## Results

Latency: median of three independent rounds (200 warm-up and 2,000 timed passes at batch 1; 20 and 300 at batch 64), **measured on the host: Intel Core i5-1335U (x86-64), PyTorch 2.15.0+cpu, Python 3.12.3, 1 thread, float32, eager mode** (`data/latency_measurements.csv`, `data/measurement_environment.json`, recorded 2026-12-09 with a 1-minute load average of 2.28). Accuracy: float and post-training INT8 (PTQ) test accuracy of models trained and quantized outside this repository (`data/accuracy_runs.csv`, 10,000 test images, one seed). Nothing here was run on a board or in simulation.

| Dataset | Model | Epochs | Parameters | MACs | Latency batch 1 (ms) | Latency batch 64 (ms) | Float test acc. (%) | PTQ test acc. (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| fashion-mnist | MLP-w1 | 2 | 50,890 | 50,816 | 0.0229 | 0.1484 | 83.67 | 83.51 |
| fashion-mnist | MLP-w2 | 2 | 101,770 | 101,632 | 0.0268 | 0.2587 | 85.01 | 85.10 |
| fashion-mnist | CNN-w1 | 2 | 52,138 | 333,056 | 0.1210 | 6.8503 | 86.59 | 86.56 |
| fashion-mnist | CNN-w2 | 1 | 206,922 | 1,218,048 | 0.2625 | 18.8576 | 86.82 | 86.91 |
| fashion-mnist | CNN-w2 | 2 | 206,922 | 1,218,048 | 0.2625 | 18.8576 | 88.48 | 88.44 |
| fashion-mnist | CNN-w2 | 3 | 206,922 | 1,218,048 | 0.2625 | 18.8576 | 89.24 | 89.01 |
| fashion-mnist | CNN-w2 | 5 | 206,922 | 1,218,048 | 0.2625 | 18.8576 | 89.65 | 89.76 |
| cifar10 | CNN-w1 | 2 | 67,642 | 582,272 | 0.1619 | 8.6756 | 50.53 | 50.47 |
| cifar10 | CNN-w2 | 2 | 268,650 | 1,885,440 | 0.3378 | 24.8248 | 56.16 | 55.70 |

Latency does not depend on the weight values, so the benchmark uses seeded random weights; models of the same architecture share one latency row. Interpretation, protocol and measurement floor: [docs/analysis.md](docs/analysis.md).

![Median latency against MACs and against parameters](assets/latency_vs_macs.png)

More figures: [throughput](assets/throughput_gmacs.png), [run-to-run spread](assets/latency_spread.png), [parameters against MACs](assets/params_vs_macs.png).

## Method

- **Models** (`src/cpu_latency/architectures.py`): one-hidden-layer MLP and two-convolution CNN, scaled by a width multiplier; closed-form parameters and MACs (Conv2d and Linear layers only).
- **Protocol** (`src/cpu_latency/bench.py`): `eval()`, `torch.no_grad()`, fixed seeded input, one intra-op and one inter-op thread, `time.perf_counter_ns()`, median per round, three rounds with the model rebuilt each time.
- **Analysis** (`src/cpu_latency/analysis.py`): median of round medians, Spearman rank correlation, log-log power-law fit, straight-line fit (overhead and slope), effective GMAC/s.

## Quick start

Python 3.12. `requirements.txt` pulls the CPU-only PyTorch wheel from `https://download.pytorch.org/whl/cpu`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make test
```

| Target | Effect |
| --- | --- |
| `make test` | Runs the test suite (closed-form counts against hook counts, timing statistics, analysis functions, data and documentation consistency). |
| `make figures` | Redraws the five PNG files of `assets/` from the committed snapshot in `data/`. |
| `make bench` | Re-measures latency into `results/` (a few minutes; values will differ from the snapshot). |
| `make figures DATA=results ASSETS=results/assets` | Draws the figures from your own measurement. |
| `make clean` | Removes `results/` and caches. |

`results/` is not versioned. Set the interpreter with `make PYTHON=.venv/bin/python test`. The README table and `docs/analysis.md` quote the committed snapshot only; they are not expected to match a fresh `make bench`.

## Repository layout

- `src/cpu_latency/`: architectures, benchmark, analysis, figures, consistency checks.
- `scripts/run_benchmark.py`: command line (`bench`, `figures`, `render`).
- `data/`: latency snapshot, its environment, and the accuracy table.
- `tests/`: unit and consistency tests. `docs/analysis.md`: interpretation. `assets/`: showcase figures.

## Known limits

- Latencies hold for this CPU, one thread, float32, PyTorch eager mode and this PyTorch version; they say nothing about other machines, multi-threaded, compiled or INT8 inference, or accelerators.
- Six architectures give six points per fit: the Spearman 1.00 is a statement about these models, not a general law.
- The host carried background load during the snapshot; one round of one model (`CNN-w1`, batch 64) is 49 % above the others. Differences below about 15 % between models are not significant.
- Accuracies come from 1 to 5 epochs of training, one seed; training and quantization are not reproducible from this repository.

## License

Code under the MIT License, see [LICENSE](LICENSE). Data provenance and third-party software: [NOTICE](NOTICE).
