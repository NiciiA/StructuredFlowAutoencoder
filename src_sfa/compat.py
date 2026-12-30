"""Local dtype/device handling for the runners and ODE solvers."""

import os
import json
from pathlib import Path
import torch
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy
from torch.distributions import Normal
from torchdiffeq import odeint as _odeint, odeint_adjoint as _odeint_adjoint


def select_device(requested=None):
    requested = requested or os.environ.get('SFA_DEVICE', 'auto')
    if requested not in ('auto', 'cpu', 'cuda', 'mps'):
        raise ValueError(f'Unsupported device: {requested}')
    if requested != 'auto':
        if requested == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        if requested == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('MPS requested but unavailable')
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def floating_dtype(device, dtype=torch.float64):
    # The existing experiments use double precision on CPU and CUDA.
    return torch.float32 if torch.device(device).type == "mps" else dtype


def trainer_device_kwargs():
    device = select_device()
    if device.type == "cuda":
        return dict(accelerator="gpu", devices="auto",
                    strategy=DDPStrategy(find_unused_parameters=True))
    if device.type == "mps":
        return dict(accelerator="mps", devices=1, strategy="auto", precision="32-true")
    return dict(accelerator="cpu", devices="auto", strategy="auto")


def prepare_models(runner):
    """Retain the runners' double precision without changing torch defaults."""
    dtype = floating_dtype(runner.config.device)
    for name in ("vt", "rt", "Rt", "priorz", "prior", "embx"):
        model = getattr(runner, name, None)
        if isinstance(model, torch.nn.Module):
            model.to(dtype=dtype)


class DeviceLightningModule(pl.LightningModule):
    def on_before_backward(self, loss):
        if getattr(self.config, 'protocol', None) == 'paper_mac_v1' and not torch.isfinite(loss).all():
            raise FloatingPointError(f'Non-finite training loss at global step {self.global_step}')

    def on_validation_batch_end(self, outputs, batch, batch_idx, dataloader_idx=0):
        if (getattr(self.config, 'protocol', None) == 'paper_mac_v1'
                and torch.is_tensor(outputs) and not torch.isfinite(outputs).all()):
            raise FloatingPointError(f'Non-finite validation loss at batch {batch_idx}')

    def on_save_checkpoint(self, checkpoint):
        if getattr(self.config, 'protocol', None) == 'paper_mac_v1':
            from hashlib import sha256
            checkpoint['paper_mac'] = dict(
                runner=self.args.runner, seed=self.args.seed,
                config_sha256=sha256(Path(self.args.config_path).read_bytes()).hexdigest(),
                smoke=bool(self.args.smoke_test), dtype=str(next(self.parameters()).dtype))

    def on_load_checkpoint(self, checkpoint):
        if getattr(self.config, 'protocol', None) == 'paper_mac_v1':
            validate_paper_checkpoint(checkpoint, self.args.config_path, self.args.smoke_test)

    def setup(self, stage=None):
        # Lightning calls setup before moving the model to the accelerator.
        device = self._trainer.strategy.root_device if self._trainer else self.device
        dtype = next(self.parameters()).dtype
        self.to(device=device, dtype=floating_dtype(device, dtype))
        # Distribution parameters are not nn.Module buffers and do not follow .to().
        prior = getattr(self, "priorz", None)
        if isinstance(prior, Normal):
            self.priorz = Normal(prior.loc.to(device=device, dtype=self.dtype),
                                 prior.scale.to(device=device, dtype=self.dtype))

    def standard_normal(self, *shape):
        return Normal(torch.zeros(shape, device=self.device, dtype=self.dtype),
                      torch.ones(shape, device=self.device, dtype=self.dtype))

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        # Cast before transferring: numpy float64 batches cannot first move to MPS.
        def transfer(value):
            if isinstance(value, torch.Tensor):
                dtype = self.dtype if value.is_floating_point() else value.dtype
                return value.to(device=device, dtype=dtype)
            if isinstance(value, dict):
                return {key: transfer(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return type(value)(transfer(item) for item in value)
            return value
        return transfer(batch)


def _ode_kwargs(y0, kwargs, adjoint=False):
    state = y0[0] if isinstance(y0, (tuple, list)) else y0
    if state.device.type == "mps":
        # Adaptive torchdiffeq solvers otherwise create float64 time tensors.
        kwargs["options"] = {**(kwargs.get("options") or {}), "dtype": torch.float32}
        if adjoint:
            kwargs["adjoint_options"] = {
                **(kwargs.get("adjoint_options") or kwargs["options"]), "dtype": torch.float32}
    return kwargs


def odeint(func, y0, t, **kwargs):
    return _odeint(func, y0, t, **_ode_kwargs(y0, kwargs))


def odeint_adjoint(func, y0, t, **kwargs):
    state = y0[0] if isinstance(y0, (tuple, list)) else y0
    if state.device.type == "mps" and torch.is_grad_enabled():
        # torchdiffeq's flattened adjoint state triggers a native MPS view
        # assertion on PyTorch 2.2. Differentiate the same ODE solve directly
        # on MPS; this uses more memory but retains the vector field, solver,
        # tolerances and objective, and never transfers computations to CPU.
        kwargs = {key: value for key, value in kwargs.items()
                  if not key.startswith("adjoint_")}
        return odeint(func, y0, t, **kwargs)
    return _odeint_adjoint(func, y0, t, **_ode_kwargs(y0, kwargs, adjoint=True))


def trainer_runtime_kwargs(args):
    kwargs = {}
    if getattr(args, 'record_comparison', False):
        from pytorch_lightning.loggers import CSVLogger
        kwargs.update(default_root_dir=args.log_path, logger=CSVLogger(args.log_path, name='metrics'))
    if getattr(args, 'smoke_test', False):
        kwargs.update(max_steps=2, limit_train_batches=2, limit_val_batches=1,
                      num_sanity_val_steps=0, enable_progress_bar=False, log_every_n_steps=1)
    return kwargs

def resolve_checkpoint(args, resume=False):
    """Select a recorded validation winner, or the latest state for a restart."""
    folder = Path(args.log_path)
    explicit = getattr(args, 'checkpoint', None)
    if explicit:
        source = Path(explicit)
    elif resume:
        source = folder / 'last.ckpt'
    else:
        summary = folder / 'comparison_summary.json'
        winner = json.loads(summary.read_text()).get('checkpoint') if summary.is_file() else None
        if winner:
            source = folder / Path(winner).name
        else:
            candidates = list(folder.glob('best-checkpoint-*.ckpt'))
            if len(candidates) != 1:
                raise ValueError('Specify --checkpoint explicitly. No unique validation winner in ' + str(folder))
            source = candidates[0]
    if not source.is_file():
        raise FileNotFoundError(source)
    return str(source.resolve())


def fit_checkpoint(args):
    return resolve_checkpoint(args, resume=True) if args.resume_training else None

def validate_paper_checkpoint(checkpoint, config_path, smoke):
    from hashlib import sha256
    mark = checkpoint.get('paper_mac', {})
    if mark.get('dtype') != 'torch.float64':
        raise ValueError('Paper profiles on this Mac require float64 checkpoints')
    if mark.get('smoke') != smoke or mark.get('config_sha256') != sha256(Path(config_path).read_bytes()).hexdigest():
        raise ValueError('Checkpoint mode/profile mismatch. Keep smoke and formal runs separate.')
