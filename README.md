# SFA: Stochastic Flow Analysis

Flow matching framework for generative modeling with mixture latent variables across multiple data modalities.

## Additional experiments

Open `notebooks/additional_experiments.ipynb` in Colab (File → Open notebook → GitHub),
run **Setup**, then **Run all experiments**. Setup clones the repository if missing,
installs the existing pip requirements and mounts Drive. Set `REPO_URL`, `PROJECT`
or `DRIVE_PROJECT` if needed. It uses the same Drive folder as `run_colab.ipynb`,
with `results`, `data` and `data_test` symlinked there before any experiments.
Locally, activate `.venv` and open the notebook in your notebook editor.

The one-line `run_all_additional_experiments()` cell runs latent dimensions,
inference-only ODE solvers, frozen MNIST classifiers, confidence intervals and the
reproduction audit in sequence. It **trains missing requested dimensions at full
budgets** and resumes interrupted fits from their last epoch checkpoint. It reuses
compatible completed checkpoints and matching evaluation caches. Each stage also
has its own cell using the same functions; use `train_missing=False` for evaluations
alone. Failures are reported while later stages continue. Per-stage summaries are
saved under `results/additional_experiments/runs/attempt_NNN/`.

Default evaluations use small subsets and are exploratory. Set `EVAL_LIMIT=None`
for configured latent-sensitivity counts and `PROBE_TRAIN=54000`, `PROBE_TEST=10000`
for the full classifier split. Evaluation caches include checkpoint contents,
configuration, observations, device and code. Results/checkpoints are written to
Drive during execution, rather than copied after the run.

The original 93 jobs and `run_colab.ipynb` are unchanged. Pinwheel dimensions
2/4/8 and MNIST 8/16 need at most **five new seed-123 fits**. MNIST 32 is reused
from the original matrix when compatible; if unavailable it is also trained in
separate additional-experiment storage (at most six fits). Seeds 124/125 are
optional. Other missing original models are reported without launching matrix
training. Original checkpoints, evaluations and summaries are preserved. New tables
and plots are saved under `results/additional_experiments/`.

## Project Structure

```
SFA/
├── src_sfa/                # Main source code
│   ├── main.py             # Entry point (training & evaluation)
│   ├── sfa_llk.py          # Unified vector field (LLK) — supports mlp, cnn, cnn_film, resnet, unet
│   ├── sfa.py              # Continuous priors (GaussianPrior, CNF, FlowMatchingLoss)
│   ├── sfa_discrete.py     # Mixture components (CatNF_fixed, GaussianMixtureComponent, FlowMatchingLossMixture)
│   ├── sfa_lds.py          # Sequence models (LatentDynamicalSystem, fullCNF, FlowMatchingLossSeq)
│   ├── runner_continuous.py    # Runners: PinWheel, MNIST, HVG (continuous latent)
│   ├── runner_mixture.py       # Runners: PinWheel, MNIST (mixture latent)
│   ├── runner_pendulum.py      # Runner: Pendulum (sequential latent)
│   ├── callbacks.py        # Lightning callbacks for plotting
│   ├── Scheduler.py        # Learning rate schedulers (warmup)
│   └── utils.py            # Shared utilities (PCA, t-SNE, metrics)
├── configs/                # YAML config files per experiment
├── models/                 # Neural network architectures (MLP, UNet)
└── dataloader/             # Dataset loaders (pinwheel, MNIST, HVG, pendulum, etc.)
```

## Runners

| Runner | Config | Data | Latent |
|--------|--------|------|--------|
| `pinwheel` | `pinwheel.yml` | 2D synthetic pinwheel | Continuous z |
| `mnist` | `mnist.yml` | MNIST images | Continuous z |
| `hvg` | `hvg.yml` | Highly variable genes | Continuous z |
| `pinwheel_mixture` | `pinwheel_discrete.yml` | 2D synthetic pinwheel | Mixture (pi, z) |
| `mnist_mixture` | `mnist.yml` | MNIST images | Mixture (pi, z) |
| `pendulum` | `pendulum.yml` | Pendulum image sequences | Sequential z(t) |

## Training

```bash
# MNIST with mixture latent
python src_sfa/main.py --config mnist.yml --runner mnist_mixture --ni

# MNIST with continuous latent
python src_sfa/main.py --config mnist.yml --runner mnist --ni

# Pinwheel with mixture latent
python src_sfa/main.py --config pinwheel_discrete.yml --runner pinwheel_mixture --ni

# Pinwheel with continuous latent
python src_sfa/main.py --config pinwheel.yml --runner pinwheel --ni

# Pendulum sequences
python src_sfa/main.py --config pendulum.yml --runner pendulum --ni
```

`--ni` suppresses interactive prompts (auto-overwrites existing logs). Logs and checkpoints are saved to `exp/logs/<runner_name>/`.

### Resume training

```bash
python src_sfa/main.py --config mnist.yml --runner mnist_mixture --resume_training --ni
```

### Custom log folder

```bash
python src_sfa/main.py --config mnist.yml --runner mnist_mixture --doc my_experiment --ni
```

## Evaluation

```bash
# Test / evaluation
python src_sfa/main.py --config mnist.yml --runner mnist_mixture --test --ni

# Generate figures
python src_sfa/main.py --config mnist.yml --runner mnist_mixture --figure --ni
```

## Key Config Options

In `configs/*.yml`:

- `model.type`: LLK architecture — `"cnn"` or `"mlp"`
- `flow.z_dim`: Latent dimension
- `flow.pi_dim`: Number of mixture components (mixture runners)
- `flow.beta`: Softmax temperature for mixture assignment
- `training.n_epochs`: Number of training epochs
- `training.alpha`: Regularization weight
- `optim.lr`: Learning rate

## Setup

On macOS, use a standalone Python 3.9–3.12 installation (tested with Python
3.12.3), then create a normal virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/run_all.sh --all --device mps
```

For a quick check, use `bash scripts/run_all.sh --smoke --device mps`.
The macOS pins in `requirements.txt` record the project dependencies audited from
the previous Python 3.9.18 environment, including PyTorch 2.2.2 and Lightning 2.4.0.
Unused packages from that environment are omitted. `environment.yml` is retained
as a historical reference; installation and execution use venv and pip.

In Google Colab, open `run_colab.ipynb`, select a GPU runtime and use Colab's
existing Python environment without creating a venv. The notebook runs
`%pip install -r requirements.txt`; macOS pins do not apply on Linux, so a working
Colab CUDA PyTorch installation is retained. Enable the Drive cell before training
to save results and checkpoints directly to persistent storage. Run:

```bash
bash scripts/run_all.sh --smoke --device cuda
bash scripts/run_all.sh --all --device cuda
```

Changing the Python executable does not invalidate completed jobs. Resume still
checks the configuration, dataset fingerprints, seed, device, mode and saved
checkpoint. Existing MPS results remain reusable from `.venv`; changing device or
scientific configuration still requires a matching run.

## Device compatibility

Runners select CUDA, then Apple Silicon MPS, then CPU. CUDA uses
`DDPStrategy(find_unused_parameters=True)`; MPS uses one device, `strategy="auto"`
and `precision="32-true"`. Model computations use float32 on MPS and retain
float64 in CPU/CUDA experiments. Imports do not change PyTorch's default dtype.
Floating batches are converted before device transfer; labels, indices and masks
retain their integer/boolean dtypes. CPU conversion for plotting is explicit.

ODE integration retains the existing solvers and tolerances. MPS uses float32
solver time calculations. Differentiable MPS ODE solves use direct autograd to
avoid a native PyTorch 2.2 MPS assertion in the flattened adjoint state. This
requires more memory than adjoint differentiation; CPU/CUDA retain the adjoint
method. CPU fallback is not enabled.

Run the focused regressions with:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m unittest discover -s tests -v
```

The suite checks CPU float32/float64 and, when available, real MPS float32,
including distributions, batch transfer, one Lightning optimizer step, sequence
models, ODE likelihoods and analytic ODE gradients. MPS tests skip when unavailable.
The MNIST mixture posterior now sizes its input from `flow.pi_dim`; checkpoints
from the previous incorrectly sized posterior layer will need regeneration.

## Baseline experiments

The baselines use the existing Pinwheel generator, MNIST train/test datasets,
stratified MNIST samplers, preprocessing, Lightning training and device selection.
Their YAML files copy the dataset counts, batch sizes and optimizer settings from
`pinwheel_discrete.yml` and `mnist.yml`. Use the same `--seed` for SFA and each
baseline. The simple baselines use two hidden layers at the corresponding SFA width;
parameter counts are reported rather than claiming capacity equivalence.

```bash
python src_sfa/main.py --config pinwheel_vae.yml --runner pinwheel_vae --seed 123 --ni
python src_sfa/main.py --config mnist_vae.yml --runner mnist_vae --seed 123 --ni
python src_sfa/main.py --config pinwheel_latentfm.yml --runner pinwheel_latentfm --seed 123 --ni
python src_sfa/main.py --config mnist_latentfm.yml --runner mnist_latentfm --seed 123 --ni
python src_sfa/main.py --config pinwheel_fm.yml --runner pinwheel_fm --seed 123 --ni

python src_sfa/main.py --config hvg_vae.yml --runner hvg_vae --seed 123 --ni
python src_sfa/main.py --config hvg_latentfm.yml --runner hvg_latentfm --seed 123 --ni
python src_sfa/main.py --config hvg_fm.yml --runner hvg_fm --seed 123 --ni
python src_sfa/main.py --config pendulum_vae.yml --runner pendulum_vae --seed 123 --ni
python src_sfa/main.py --config pendulum_latentfm.yml --runner pendulum_latentfm --seed 123 --ni
python src_sfa/main.py --config pendulum_fm.yml --runner pendulum_fm --seed 123 --ni
python src_sfa/main.py --config mnist_fm.yml --runner mnist_fm --seed 123 --ni
```

## Unified experiments and structured baselines

Activate `.venv` and install `requirements.txt`, which includes the existing
optional evaluation/RNA requirements. The shell entry point uses the active
`python`; training and evaluation subprocesses use `sys.executable` from that
same environment.

```bash
# Test the whole pipeline quickly (39 tiny jobs, sequentially)
bash scripts/run_all.sh --smoke

# Inspect every resolved full budget and data blocker without training
bash scripts/run_all.sh --all --device mps --dry-run

# Run every experiment on Apple Silicon
bash scripts/run_all.sh --all --device mps

# Run every experiment on CUDA
bash scripts/run_all.sh --all --device cuda

# CUDA, then MPS, then CPU
bash scripts/run_all.sh --all --device auto

# Restrict the same matrix to one dataset
bash scripts/run_all.sh --dataset mnist --device mps
bash scripts/run_all.sh --dataset pendulum --device mps

# Regenerate reports without training
python scripts/make_report.py
```

`scripts/run_experiments.py::experiment_matrix()` is the complete, editable matrix:

| Dataset | Models and estimators | Default seeds |
|---|---|---|
| Pinwheel, MNIST | VAE, VampVAE, FM, deterministic-AE LatentFM, VAE-LatentFM, continuous SFA (`single`, `mean4`, `cross`), Mixture-SVAE, legacy Mixture-SFA (`single`), joint Mixture-SFA (`single`, `mean4`, `cross`) | 123, 124, 125 |
| MNIST only | Deterministic-posterior SFA | 123, 124, 125 |
| RNA-seq | VAE, FM, LatentFM, SFA (`single`) | 123 |
| Pendulum | trajectory VAE, trajectory FM, trajectory LatentFM, GLD-SVAE, legacy mean-history LDS-SFA (`single`), sampled-history LDS-SFA (`single`, `mean4`, `cross`) | 123 |

Full mode runs **93 training/evaluation jobs**, without reducing the configured
optimizer epochs. LatentFM trains its autoencoder, reloads the best validation
checkpoint, freezes it, then fits the latent flow. Unified runs defer legacy
in-training sample/likelihood hooks to explicit checkpoint evaluation; training
and validation objectives and optimizer budgets are retained. The corrected
scheduler cadence is documented below. Standalone runners keep their defaults.

The original 75 jobs retain their configurations and budgets. The additions are
15 Pinwheel/MNIST runs plus three sampled-history Pendulum runs. Keeping the legacy
Pendulum single and a corrected matched triple was explicitly chosen, giving 93
rather than 92. New outputs have distinct model directories; old checkpoints,
metrics and historical CNF files are preserved. `run_colab.ipynb` is unchanged and
its existing CUDA command includes the additions automatically. No new dependency
is required.

### Paper comparisons

`pinwheel_vampvae.yml`, `mnist_vampvae.yml`, `pinwheel_latentfm_vae.yml`,
`mnist_latentfm_vae.yml`, and `mnist_deterministic.yml` define the new models.
The deterministic SFA still trains the conditional SFA vector field, using the
Gaussian encoder mean instead of a posterior draw; it is not a separate AE.
VampVAE uses a learned pseudo-input mixture prior. VAE-LatentFM first fits a VAE,
then jointly trains its ELBO and latent flow. The original deterministic-AE
LatentFM still freezes its encoder/decoder in stage two. Author baseline source
and configurations are unavailable, so these are explicitly labelled local
reconstructions. Table 1's `0.496 (0.145)` refers to deterministic-AE and VAE
LatentFM respectively, not a standard deviation.

`pendulum_sampled.yml` preserves the original architecture and 301-epoch budget.
Its sampler conditions on previous sampled states and keeps recurrent layers
within each trajectory. The separate legacy `pendulum.yml` mean-history sampler
and checkpoints remain unchanged. Mean4 averages four independent complete
trajectory fields; cross multiplies residuals from two independent draws. Both
apply the square/product after the time sum, as in Equation 9.

After each compatible completed fit, the runner saves a separate `paper-v1`
evaluation under `attempt_NNN/paper_v1/<signature>/attempt_NNN/`. Existing fits
receive evaluation only; original completion records and generic metrics are not
rewritten. Failed paper evaluations retry without training. Reports include
`results/paper_comparison.md`, with published values, measured seed aggregates,
protocol differences and links to samples/latent plots. Full and smoke records,
posterior families and incompatible protocols are kept separate. Loss/gradient
variance comparisons resample all three estimators at one fixed parameter
fingerprint, minibatch, source noise and time grid; they make no optimizer update.

Full paper-oriented evaluation uses 10,000 Pinwheel samples, 1,000 MNIST test
images, and 300 Pendulum windows. Pinwheel exact batch EMD is reported with the
released cost rescaling and raw coordinate units, with aggregate-posterior and
fixed-prior generation kept separate. MNIST EMNIST OOD uses the balanced official
test split, digits 0–9 and letters A–J, 50 examples per class. Both official
EMNIST download endpoints failed during local verification. If they remain
unavailable, provide the official balanced IDX files in `data/EMNIST/raw/` and
rerun the same command; valid ID metrics are retained and OOD is retried. The
uncompressed filenames are `emnist-balanced-test-images-idx3-ubyte` and
`emnist-balanced-test-labels-idx1-ubyte`.

Likelihoods sum dimensions and average observations in transformed input space.
Unavailable deterministic densities remain N/A. Literal softNMI Equation 16 has
maximum 0.5, inconsistent with the published Table 3 values; both the literal and
conventional factor-two scores are saved separately, without equating them.
Pendulum cache targets are Cartesian endpoints, so they cannot establish the
paper's angle/angular-velocity RMSE. Raw Cartesian and pixel/row observation RMSE
are separately named. Kang retains all eight labels from the official CPA file,
including generic `T`; the paper's text says seven, but Figure 5 labels 0–7 and
the released loader contains no `T` filter. See the comparison report for the author-code audit.

Pinwheel's main `sfa` experiments use `configs/pinwheel_gaussian.yml` and the
existing `GaussianPrior` implementation for `single`, `mean4` and `cross`.
Appendix B.1 describes this Gaussian posterior, while the released `pinwheel.yml`
selects a CNF with `flow.fix_z: false`. That file remains unchanged for historical
reference, but no continuous Pinwheel CNF jobs are scheduled by `--all`, `--smoke`
or dataset-specific runs. Gaussian SFA keeps all three seeds (123/124/125),
50,000 training points, batch size 256 and 1,000 epochs. All other
Pinwheel model/data/optimizer settings are copied unchanged into the Gaussian YAML.

Gaussian outputs use `results/{full,smoke}/pinwheel/sfa_gaussian/`. Historical CNF
files under `pinwheel/sfa/` and `pinwheel/sfa_cnf/` are never moved or deleted.
Reports link to these historical runs separately and exclude them from the main
comparison tables, plots, aggregates and experiment totals. Gaussian completed-run
and evaluation-only resume behavior is unchanged.
Standalone Gaussian training uses
`python src_sfa/main.py --config pinwheel_gaussian.yml --runner pinwheel --ni`.

| Dataset | Model(s), including all listed estimator variants | Active epochs | Batch | Training examples | Budget source |
|---|---|---|---|---|---|
| Pinwheel | Gaussian SFA, K=1/K=4/cross | 1,000 | 256 | 50,000 (5 × 10,000) | Author `pinwheel.yml` budget; Gaussian posterior per Appendix B.1 |
| Pinwheel | Legacy and joint Mixture-SFA, all variants | 500 | 256 | 50,000 | Author `pinwheel_discrete.yml` |
| Pinwheel | VAE, FM, Mixture-SVAE | 500 | 256 | 50,000 | Local baseline budget matched to author mixture experiment |
| Pinwheel | LatentFM | 100 AE + 400 flow | 256 | 50,000 | Local two-stage allocation of the 500-epoch budget |
| MNIST | SFA and both Mixture-SFA modes, all variants | 201 | 256 | 54,000, all visited each epoch | Author epochs/batch; proposal split adaptation |
| MNIST | VAE, FM, Mixture-SVAE | 201 | 256 | 54,000 | Local baselines matched to author MNIST budget |
| MNIST | LatentFM | 50 AE + 151 flow | 256 | 54,000 | Local two-stage allocation |
| RNA-seq | SFA | 200 | 256 | Every source `split_B=train` cell; 5,000 genes | Author `hvg.yml`; source cell count audited, never capped by legacy `samplesize` |
| RNA-seq | VAE, FM / LatentFM | 200 / 50 AE + 150 flow | 256 | Every source training cell; 5,000 genes | Matched local baseline budgets |
| Pendulum | LDS-SFA, GLD-SVAE, trajectory VAE and FM | 301 | 64 | 200 full source trajectories; 12,200 windows | Author `pendulum.yml`; baseline budgets matched locally |
| Pendulum | LatentFM | 75 AE + 226 flow | 64 | Same 200 trajectories / 12,200 windows | Local two-stage allocation |

The five native YAML files were checked against author revision
[`05e8907`](https://github.com/edenx/StructuredFlowAutoencoder/commit/05e89071f6bae502eedfd3464fad4e8f75f506c1);
the provenance URLs and hashes are in `docs/author_config_audit.json`. The appendix
does not supply complete baseline optimizer budgets. No local baseline allocation
is described as an unpublished author setting. Simple VAE/FM/LatentFM widths are
200 (Pinwheel), 800 (MNIST/RNA) and 1,024 (Pendulum), with two hidden layers.
Structured model sizes and native SFA architecture settings remain explicit in
their corresponding YAMLs and the resolved plan.

The proposal's 15,000/2,000/2,000 Pinwheel split differs from the released
50,000/5,000 counts. Full mode deliberately chooses the larger released training
and validation sizes plus an independent 5,000-point test pool. The proposal's
MNIST 54,000/6,000 split replaces the released per-class resampling from 60,000
train and validation sampling from official test. These are labeled reproduction
choices, not claims that the sources agree. Paper figures mention 64-dimensional
MNIST embeddings; the released YAML uses 32, which this reproduction retains.

`training.n_epochs` is the active native budget. Legacy `n_iters` fields are not
used by these Lightning loops; there is no hidden step cap in full mode. The
native hand-written warmup/cosine wrapper receives one call per epoch. Unified
runs correct its `len_loader` to 1 so cosine advances at that same epoch cadence;
the old wrapper divided epoch calls by a per-class batch count. This schedule
correction is an explicit adaptation; warmup counts, initial learning rates,
AdamW settings and total epochs are retained. Simple baseline optimizers use
constant learning rates, as documented local designs. Native ODE integration
retains adaptive `dopri5`, `atol=rtol=1e-5` for observation decoding/likelihoods
(`1e-8` for historical CNF posteriors); baseline FM uses its configured
100-step midpoint sampler. Native MNIST uses the released runner's 784-wide
input context (the YAML `hidden_dim=512` is unused), and native SCFM uses its
released setup's default `sig_min=1e-4` (YAML `flow.sig_min` is unused).

Dry-run saves `results/full_plan.md` and `full_plan.json` with all 93 effective
configurations, seed lists, sample counts, dimensions, optimizers, schedules,
training commands, evaluation commands and data blockers. The checkpoint name in
evaluation commands is selected by validation during training, not guessed in
advance. Dry-run loads no model or checkpoint and starts no optimizer.

Kang requires the complete processed `kang_normalized_hvg.h5ad`, preserving all
source cells, 5,000 genes, eight cell types, treated/control `condition` metadata
and original `split_B` memberships. Full mode checks schema, split coverage, counts,
a file fingerprint and all eight labels in training and validation. The `split_B` OOD set intentionally
contains treated B cells only; it is not required to contain every class. No
normalization, HVG selection, labels or source H5AD contents are changed. The released repository does not supply the processed
cohort or an executable filtering recipe, so historical filtering/cohort
completeness cannot be certified from a filename or shape alone; this limitation
and a missing source file are reported explicitly. No synthetic replacement is
used in full mode.

Each training stage records completed epochs, optimizer steps, batch count and
stopping reason. Full jobs ending before their required epoch budget are marked
failed, even if a partial checkpoint exists. Retries preserve earlier attempts;
completed jobs are skipped for matching mode, configuration, device,
dataset fingerprints and an existing checkpoint. Code hashes remain provenance;
a reporting/dependency repair does not force compatible completed jobs to retrain.
If the saved training summary confirms the full budget finished but evaluation
failed, the next attempt reuses that checkpoint and reruns evaluation only.
Reports and invocation status update after each completed/failed job, and terminal
counters show progress. Earlier attempts are preserved. Reports include the complete
planned matrix, pending/data-blocked comparisons and measured stopping progress.

Mixture-SVAE protects the Gumbel sampler against exact-zero exponential draws
on older MPS backends and stops on a non-finite training loss. Existing finite
best checkpoints remain loadable. NaN endpoints in older training histories are
saved as `null` with an explicit training warning; non-finite model predictions
still fail evaluation. The full Pendulum caches generated with the existing
`PENDULUM` generator use 200/50/50 trajectories, 100 frames, 10x10 observations
and independent seeds 42/43/44. The generator now respects its seed argument.

Results are saved below
`results/{smoke|full}/{dataset}/{model}/{estimator_if_applicable}/seed_N/attempt_NNN/`.
Each attempt has an effective YAML, process logs, checkpoint, metrics, samples,
latent diagnostics and loss curves. Generated `results/` artifacts are ignored by
Git and remain available on disk. A completion record includes the configuration,
source hash, seed, device and mode. Matching successful runs with a checkpoint are
skipped; failures are recorded and the remaining jobs continue. `--force` creates a
new attempt and preserves previous attempts. `--output PATH` selects the output root. Dataset-specific runs allow
`--models ...` and seed/evaluation overrides. `--all` rejects dataset/model filters,
smoke mode, reduced evaluation counts and primary seed lists shorter than three. Training and evaluation subprocesses
run sequentially. An unavailable explicitly requested device fails rather than
falling back; CUDA retains DDP with unused-parameter detection and MPS uses one
device, automatic strategy and true float32 precision.

The runner automatically writes `results/summary.md`, `summary.tex` (booktabs plus
graphicx), `summary.csv` (per seed), and `summary_aggregated.csv` (means, sample SD
only for at least two measured seeds). Tables, model/estimator panels, sample
quality versus time, diversity, parameter counts and gradient-variability figures
come from saved measurements. Empty cells mean unavailable/not applicable. Raw
losses from different model objectives are not quality rankings. MPS memory is
allocation after fit, **not peak memory**; CUDA records peak allocated memory.

Smoke mode uses one seed, two optimization batches per stage (native SFA has a
two-step cap), smaller hidden layers, 16 evaluation/generated samples and four
gradient draws. It uses real MNIST and the existing Pinwheel generator. RNA uses a
clearly labeled synthetic H5AD fixture in the existing format; Pendulum uses short,
independently simulated train/validation/test caches from the existing generator.
These are execution checks, not scientific results. Full mode never uses these
fixtures. Supply the real `data/kang_normalized_hvg.h5ad` with existing `split_B`
memberships, and the original Pendulum `data/pendulum.npz` and
`data_test/pendulum.npz` caches. `--data-root` changes the RNA/Pendulum source root.
Full test evaluation additionally requires `data_final_test/pendulum.npz` (50
independent trajectories), or `--pendulum-test-root PATH`. Missing caches are
recorded as blockers; validation is never relabeled as test. The complete original
100-frame caches are used through all configured 40-frame sliding windows.

The unified MNIST protocol splits the official 60,000-image training pool into
54,000 training / 6,000 validation images with fixed split seed 123. The official
10,000-image test set is untouched; a fixed 1,000-image test subset is used for
comparison. Full training samplers visit all 54,000 images each epoch. Standalone
legacy sampling remains available. Pinwheel final test draws are independent of
train/validation. Evaluation seed 123 is fixed across all model training seeds;
full comparison counts are Pinwheel 5,000, MNIST 1,000, RNA 500 and Pendulum 300,
with 128 projections. These are evaluation subsets, never training subsets. Different model capacities and retained training
budgets are recorded, not claimed equivalent.

Run the new structured baselines individually with:

```bash
python src_sfa/main.py --config pinwheel_mixture_svae.yml --runner pinwheel_mixture_svae --ni
python src_sfa/main.py --config mnist_mixture_svae.yml --runner mnist_mixture_svae --ni
python src_sfa/main.py --config pendulum_gld_svae.yml --runner pendulum_gld_svae --ni

# Estimator selection also works directly with the existing continuous runners
python src_sfa/main.py --config mnist.yml --runner mnist --scfm-estimator cross --ni
```

The implementation follows [the SFA paper and Appendix B](https://proceedings.iclr.cc/paper_files/paper/2026/file/f6fbaf131fa71b036d7b8c49379f3af4-Paper-Conference.pdf)
where specified, with explicit adaptations:

- Mixture-SVAE has categorical inference, component-conditioned diagonal Gaussian
  posteriors, a Gaussian MLP decoder and an ELBO. Following the paper's fixed-prior
  setting, `pi` is conditioned at the configured Dirichlet mean; **no variational
  global `q(pi)` is learned or integrated out**. Component means/scales are fixed
  configuration choices because the appendix does not provide their constants.
  Reconstruction uses hard straight-through Gumbel draws; the forward draw is
  categorical, while its gradient is a biased relaxation. Analytic categorical
  and class-weighted Gaussian KL terms are used. Local MNIST latent size is 32,
  matching this repository rather than claiming exact appendix capacity.
- GLD-SVAE reuses the fixed linear Gaussian LDS prior. An MLP embeds observations,
  a GRU represents previously sampled latents, and cross-attention sees the whole
  observed trajectory. Its diagonal Gaussian sequential posterior and Gaussian
  observation decoder train with a sequential ELBO. Physical sequence position
  is separate from flow interpolation time. This is amortized sequential inference,
  not a natural-gradient SVAE solver. Its Gaussian decoder is a plain Tanh MLP,
  rather than the paper's FiLM observation network. The existing trajectory VAE/LatentFM/FM
  baselines make no LDS assumption.
- All SCFM estimators share observations, source noise and interpolation time
  within a step. Each draws independent reparameterized latents. The repository's
  **mean over vector coordinates** is retained, so the stated squared-norm formulas
  are scaled by `1/d`. Cross products can be negative and are never clipped.
  Joint Mixture-SFA samples an independent hard Gumbel class then a Gaussian
  conditional on that class, preserving class identity. The legacy sorted-logit
  conditioning remains separately selectable. For joint K=4/cross, the existing
  adaptive entropy regularizer uses mean individual squared residual energy for
  its scale, avoiding reversal when the cross term is negative.
- Gradient variability is sample variance across posterior draws on a fixed
  minibatch, source and time grid (16 repetitions in full mode), without optimizer
  updates. Matched-noise conditioned/shuffled-code diagnostics are saved separately
  from unconditional generation and posterior predictive samples.
- Pinwheel W1 uses empirical Euclidean transport in repository coordinates.
  Existing `soft_nmi` is explicitly labeled `repository` because its normalization
  differs from the appendix. Pendulum saves pooled pixel RMSE and the existing
  repository reduction separately. Raw state RMSE uses **no alignment**. Current
  generator caches contain Cartesian endpoints, so angle/velocity plots are not
  fabricated; those physical-state comparisons need caches exposing those states.

No exact reproduction or full-run scientific conclusion is claimed by smoke
results. The independent paper-only implementation is not imported or modified.
The native continuous Pinwheel vector field also needed its input-context width
set explicitly to the two observed coordinates; the previous inferred width
expected nonexistent extra features. Checkpoints with that broken layer shape
cannot load into the corrected runner.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m unittest discover -s tests -v
```

The additional numerical checks cover analytic Gaussian KL, structured-posterior
shapes, finite gradients, tiny fitting runs, the K-sample variance identity,
cross-product unbiasedness/negative values, both posterior/vector-field gradients,
legacy K=1 equality, matrix coverage, resume/failure records and measured-only
reports. Device-specific tests skip when that device is unavailable.
