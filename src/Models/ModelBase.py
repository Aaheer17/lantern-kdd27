# standard python libraries
import numpy as np
import torch
import torch.nn as nn
import os
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from matplotlib.backends.backend_pdf import PdfPages
from conflictfree.grad_operator import ConFIG_update
from conflictfree.utils import apply_gradient_vector, get_gradient_vector
from conflictfree.length_model import TrackSpecific
from conflictfree.grad_operator import PCGradOperator, IMTLGOperator
import sys
import h5py
# Other functions of project
from Util.util import *
from datasets import *
from documenter import Documenter
from plotting_util import *
from transforms import *
from challenge_files import *
from challenge_files import evaluate # avoid NameError: 'evaluate' is not defined
from challenge_files.compute_metrics_helper import calculate_correlation_voxel

import Models
from Models import *
import time
from itertools import islice

import pandas as pd

from Models.multi_objective import create_mo_optimizer
from Models.step_log import StepRecorder
from lemurs_energy import (get_loaders_lemurs, LEMURSEnergyDataset,
                           sample_lemurs_conditions)
from lemurs_shape import get_loaders_lemurs_shape, sample_n_lemurs_shape
class GenerativeModel(nn.Module):
    """
    Base Class for Generative Models to inherit from.
    Children classes should overwrite the individual methods as needed.
    Every child class MUST overwrite the methods:

    def build_net(self): should register some NN architecture as self.net
    def batch_loss(self, x): takes a batch of samples as input and returns the loss
    def sample_n_parallel(self, n_samples): generates and returns n_samples new samples

    See tbd.py for an example of child class

    Structure:

    __init__(params)      : Read in parameters and register the important ones
    build_net()           : Create the NN and register it as self.net
                            HAS TO BE OVERWRITTEN IN CHILD CLASS
    prepare_training()    : Read in the appropriate parameters and prepare the model for training
                            Currently this is called from run_training(), so it should not be called on its own
    run_training()        : Run the actual training.
                            Necessary parameters are read in and the training is performed.
                            This calls on the methods train_one_epoch() and validate_one_epoch()
    train_one_epoch()     : Performs one epoch of model training.
                            This calls on the method batch_loss(x)
    validate_one_epoch()  : Performs one epoch of validation.
                            This calls on the method batch_loss(x)
    batch_loss(x)         : Takes one batch of samples as input and returns the loss.
                            HAS TO BE OVERWRITTEN IN CHILD CLASS
    sample_n(n_samples)   : Generates and returns n_samples new samples as a numpy array
                            HAS TO BE OVERWRITTEN IN CHILD CLASS
    sample_and_plot       : Generates n_samples and makes plots with them.
                            This is meant to be used during training if intermediate plots are wanted

    """
    def __init__(self, params, device, doc):
        """
        :param params: file with all relevant model parameters
        """
        super().__init__()
        self.doc = doc
        self.params = params
        self.device = device
        self.shape = self.params['shape']
        self.conditional = get(self.params,'conditional',False)
        self.single_energy = get(self.params, 'single_energy', None)
        self.eval_mode = get(self.params, 'eval_mode', 'all')

        self.batch_size = self.params["batch_size"]
        self.batch_size_sample = get(self.params, "batch_size_sample", 10_000)
        print("in modelbase")
        self.net = self.build_net()
        param_count = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        print(f'init model: Model has {param_count} parameters')
        self.params['parameter_count'] = param_count

        self.epoch = get(self.params, "total_epochs", 0)
        self.iterations = get(self.params,"iterations", 1)
        self.regular_loss = []
        self.kl_loss = []
        self.global_step = 0
        self.runs = get(self.params, "runs", 0)
        self.iterate_periodically = get(self.params, "iterate_periodically", False)
        self.validate_every = get(self.params, "validate_every", 50)

        # ── Gradient conflict diagnostic frequency ────────────────────────────
        # Every grad_diag_every optimizer steps, compute per-loss gradient
        # vectors and log conflict statistics to CSV/TensorBoard.
        # Set to 0 to disable entirely.
        self.grad_diag_every = get(self.params, 'grad_diag_every', 50)

        # augment data
        self.aug_transforms = get(self.params, "augment_batch", False)

        # load autoencoder for latent modelling
        self.ae_dir = get(self.params, "autoencoder", None)
        if self.ae_dir is None:
            self.transforms = get_transformations(
                params.get('transforms', None), doc=self.doc
            )
            self.latent = False
        else:
            self.ae = self.load_other(self.ae_dir)
            self.transforms = self.ae.transforms
            self.latent = True

        # ========================================
        # Voxel-wise CFD validation config
        # ========================================
        self.validate_voxel_CFD = get(self.params, "validate_voxel_CFD", False)
        self.validate_voxel_CFD_every = get(self.params, "validate_voxel_CFD_every", 0)

        self.use_laplacian_loss = get(self.params, 'use_laplacian_loss', False)
        self.lambda_laplacian   = get(self.params, 'lambda_laplacian', 0.01)

        self.val_voxel_cfd_epoch = np.array([], dtype=np.float64)
        if self.validate_voxel_CFD:
            self.val_CFD_hdf5_file = get(self.params, "val_CFD_hdf5_file", None)
            self.voxel_CFD_ref_file = get(self.params, "voxel_CFD_ref", None)

            if self.val_CFD_hdf5_file is None or self.voxel_CFD_ref_file is None:
                raise ValueError(
                    "validate_voxel_CFD=True but CFD paths not fully provided."
                )

            print(
                f"[Voxel CFD] Enabled | every {self.validate_voxel_CFD_every} epochs\n"
                f"[Voxel CFD] val_CFD_hdf5_file = {self.val_CFD_hdf5_file}\n"
                f"[Voxel CFD] voxel_CFD_ref    = {self.voxel_CFD_ref_file}"
            )

            with h5py.File(self.voxel_CFD_ref_file, "r") as f:
                self.C_ref_voxel = f["C_ref_voxel"][:]
                fro = f["fro_norm_ref"][:]

            self.fro_norm_ref = float(fro[0] if fro.ndim > 0 else fro)
            self._build_voxel_cfd_cond_loader()
        else:
            self.val_CFD_hdf5_file = None
            self.voxel_CFD_ref_file = None
            self.C_ref_voxel = None
            self.fro_norm_ref = None

        # Multi-objective optimization setup
        self.mo_method = get(self.params, 'mo_method', 'weighted_sum')
        self.use_energy_loss = get(self.params, 'use_energy_loss', False)
        self.use_moment_matching = get(self.params, 'use_moment_matching', False)
        self.use_sparsity = get(self.params, 'use_sparsity', False)
        self.use_voxel_energy_loss = get(self.params, 'use_voxel_energy_loss', False)
        self.lambda_energy = get(self.params, 'lambda_energy', 0.1)
        self.lambda_moment = get(self.params, 'lambda_moment', 0.0)
        self.lambda_sparsity = get(self.params, 'lambda_sparsity', 1e-4)
        self.lambda_voxel_energy = get(self.params, 'lambda_voxel_energy', 1e-4)
        self.mo_optimizer = None

        self.use_voxel_shape_loss = get(self.params, 'use_voxel_shape_loss', False)
        self.lambda_voxel_shape  = get(self.params, 'lambda_voxel_shape', 1e-4)

        # ── GradNorm ──────────────────────────────────────────────────────────
        self.gradnorm_alpha    = get(self.params, 'gradnorm_alpha', 1.5)
        self.gradnorm_lr       = get(self.params, 'gradnorm_lr',   1e-3)
        self.gradnorm_balancer = None

        # ── Gradient Blending ─────────────────────────────────────────────────
        self.blend_alpha                  = get(self.params, 'blend_alpha',                  1.0)
        self.blend_fallback_threshold     = get(self.params, 'blend_fallback_threshold',     150.0)
        self.blend_alpha_decay_start      = get(self.params, 'blend_alpha_decay_start',      120.0)
        self.blend_use_gradnorm           = get(self.params, 'blend_use_gradnorm',           True)
        self.use_unweighted_loss_for_grad = get(self.params, 'use_unweighted_loss_for_grad', False)
        # REBUTTAL: floor on cos(phi_align) in the g_ref magnitude rule (was hardcoded 0.05)
        self.blend_gref_floor             = get(self.params, 'blend_gref_floor',             0.05)

        # ── Cosine gating (Du et al. 2018, arXiv:1812.02224) ─── REBUTTAL ────
        # 'unweighted' (Alg. 1): g = g_d + g_a  if cos(g_d, g_a) >= threshold, else g_d
        # 'weighted'   (Alg. 2): g = g_d + max(0, cos) * g_a
        # cos_gate_ema > 0 smooths the cosine before gating (paper's Atari variant: 0.999)
        self.cos_gate_mode      = get(self.params, 'cos_gate_mode',      'unweighted')
        self.cos_gate_threshold = get(self.params, 'cos_gate_threshold', 0.0)
        self.cos_gate_ema       = get(self.params, 'cos_gate_ema',       0.0)
        self._cos_gate_ema_state = {}

        # ── AdamW update logging ─────────────────────────────── REBUTTAL ────
        # Every adam_log_every steps, log the actual parameter update and Adam
        # counterfactuals. 0 disables. Set equal to grad_diag_every so the
        # none / weighted_sum / uncertainty branches have g_diff available.
        self.adam_log_every = get(self.params, 'adam_log_every', 0)
        self._last_g_d      = None

        # ── E2: update-space diagnostics (Adam-direction study) ──────────────
        # e2_track=True: every step keep EMAs of g_d and g_a (beta1 of AdamW);
        # every adam_log_every steps log h_d, h_a, three conflict angles and the
        # low-v share of the auxiliary's preconditioned norm. Under
        # mo_method='none' it also computes g_a every step (one extra backward
        # through the aux loss; the applied gradient is unchanged).
        self.e2_track   = get(self.params, 'e2_track', False)
        self._last_g_a  = None
        self._e2_m_d    = None
        self._e2_m_a    = None
        self._e2_layout = None

        # ── diag_extra: Step-0 controls for the Adam-direction study ─────────
        # (needs adam_log_every > 0; sample-to-sample angles also need e2_track)
        #  1. adam_cos_mhat_gb / adam_cos_step_mhat: split AdamW's rotation into
        #     momentum (g_b -> m_hat) and per-coordinate scaling (m_hat -> step).
        #  2. per-layer gradient RMS, update RMS / lr and eps-dominated fraction
        #     (Wortsman et al. ICLR 2024 diagnostic).
        #  3. cos between consecutive minibatches' g_d (and g_a): the noise
        #     floor for every conflict angle (Elich et al. control).
        self.diag_extra      = get(self.params, 'diag_extra', False)
        self._diag_groups    = None
        self._diag_prev_gd   = None
        self._diag_prev_ga   = None
        # ── step_log: per-step rule-vs-step record (H1/H2), needs e2_track + adam_log_every
        self.step_log        = get(self.params, 'step_log', False)
        self.step_recorder   = (StepRecorder(self.doc.get_file("step_log.jsonl"))
                                if self.step_log else None)
        self._last_rule_info = None

        # ── Uncertainty weighting (Kendall et al. 2018) ───────────────────────
        self.use_uncertainty_weighting = get(self.params, 'use_uncertainty_weighting', False)
        self.uw_use_schedule_envelope  = get(self.params, 'uw_use_schedule_envelope', True)
        if self.use_uncertainty_weighting:
            self.s_diff = nn.Parameter(torch.zeros((), device=self.device))
            self.s_aux  = nn.Parameter(torch.zeros((), device=self.device))

    def build_net(self):
        pass

    def prepare_training(self):

        print("train_model: Preparing model training")
        if self.params.get('dataset') == 'lemurs' and self.params.get('model_type') == 'shape':
            self.train_loader, self.val_loader, self.bounds = get_loaders_lemurs_shape(
                self.params['lemurs_train_files'],
                self.params['lemurs_val_files'],
                self.params.get('batch_size'),
                self.transforms,
                device=self.device,
                shuffle=True,
                max_showers_per_file=self.params.get('lemurs_max_showers_per_file', None),
                data_device=self.params.get('lemurs_data_device', None),
                max_inmemory_gb=self.params.get('lemurs_max_inmemory_gb', 16.0),
            )
        elif self.params.get('dataset') == 'lemurs':
            self.train_loader, self.val_loader, self.bounds = get_loaders_lemurs(
                self.params['lemurs_train_files'],
                self.params['lemurs_val_files'],
                self.params.get('batch_size'),
                self.transforms,
                device=self.device,
                shuffle=True,
                max_showers_per_file=self.params.get('lemurs_max_showers_per_file', None),
            )
        else:
            self.train_loader, self.val_loader, self.bounds = get_loaders(
                self.params.get('hdf5_file'),
                self.params.get('particle_type'),
                self.params.get('xml_filename'),
                self.params.get('val_frac'),
                self.params.get('batch_size'),
                self.transforms,
                self.params.get('eps', 1.e-10),
                device=self.device,
                shuffle=True,
                width_noise=self.params.get('width_noise', 1.e-6),
                single_energy=self.params.get('single_energy', None),
                aug_transforms=self.aug_transforms
            )

        # self.train_loader, self.val_loader, self.bounds = get_loaders(
        #     self.params.get('hdf5_file'),
        #     self.params.get('particle_type'),
        #     self.params.get('xml_filename'),
        #     self.params.get('val_frac'),
        #     self.params.get('batch_size'),
        #     self.transforms,
        #     self.params.get('eps', 1.e-10),
        #     device=self.device,
        #     shuffle=True,
        #     width_noise=self.params.get('width_noise', 1.e-6),
        #     single_energy=self.params.get('single_energy', None),
        #     aug_transforms=self.aug_transforms
        # )

        self.use_scheduler = get(self.params, "use_scheduler", False)

        self.n_trainbatches = len(self.train_loader)
        self.n_traindata = self.n_trainbatches * self.batch_size
        self.set_optimizer(steps_per_epoch=self.n_trainbatches)

        # ========================================
        # Multi-Objective Optimizer
        # ========================================
        has_aux_losses = (
            self.use_energy_loss or
            self.use_moment_matching or
            self.use_sparsity or
            self.use_voxel_energy_loss or
            self.use_voxel_shape_loss or
            self.use_laplacian_loss
        )

        if not has_aux_losses:
            print("✓ No auxiliary losses enabled - using simple diffusion loss only")
            self.mo_optimizer = None
            self.mo_method = 'none'
        elif self.mo_method not in ('none', 'config', 'grad_blend', 'pcgrad', 'imtlg', 'gradnorm','uncertainty', 'cos_gate'):
            mo_kwargs = {}

            if self.mo_method == 'weighted_sum':
                mo_kwargs['weights'] = {
                    'diffusion_loss':    get(self.params, 'lambda_diffusion', 1.0),
                    'energy_loss':       self.lambda_energy,
                    'moment_loss':       self.lambda_moment,
                    'sparsity_loss':     self.lambda_sparsity,
                    'voxel_energy_loss': 1.0,   # REBUTTAL FIX: already multiplied by w(s) in batch_loss
                    'voxel_shape_loss':  self.lambda_voxel_shape,
                    'laplacian_loss':    1.0,   # REBUTTAL FIX: already multiplied by w(s) in batch_loss
                }
            elif self.mo_method == 'dwa':
                mo_kwargs['temperature'] = get(self.params, 'dwa_temperature', 2.0)
            elif self.mo_method == 'grad_norm':
                mo_kwargs['target_loss'] = 'diffusion_loss'

            self.mo_optimizer = create_mo_optimizer(
                self.mo_method,
                self.net,
                self.optimizer,
                **mo_kwargs
            )
            print(f"✓ Multi-objective optimizer: {self.mo_method}")
        else:
            if self.mo_method == 'config':
                print(f"✓ Multi-objective optimizer: ConFIG (gradient-based)")
            elif self.mo_method == 'grad_blend':
                print(f"✓ Multi-objective optimizer: Gradient Blending "
                      f"(professor's method, alpha={self.blend_alpha})")
                if self.blend_use_gradnorm:
                    from Models.gradnorm import GradNormBalancer
                    _blend_use_flags = {
                        'diffusion_loss':    True,
                        'voxel_energy_loss': get(self.params, 'use_voxel_energy_loss', False),
                        'laplacian_loss':    get(self.params, 'use_laplacian_loss',     False),
                        'energy_loss':       get(self.params, 'use_energy_loss',        False),
                        'moment_loss':       get(self.params, 'use_moment_matching',    False),
                        'sparsity_loss':     get(self.params, 'use_sparsity',           False),
                    }
                    _blend_objectives = [k for k, v in _blend_use_flags.items() if v]
                    self.gradnorm_balancer = GradNormBalancer(
                        num_tasks=len(_blend_objectives),
                        alpha=self.gradnorm_alpha,
                        lr=self.gradnorm_lr,
                        device=self.device,
                    )
                    self.gradnorm_objectives = _blend_objectives
                    print(f"  ↳ GradNorm magnitude balancer: tasks={_blend_objectives}")
                else:
                    print(f"  ↳ GradNorm magnitude balancer: disabled")
            elif self.mo_method == 'pcgrad':
                print(f"✓ Multi-objective optimizer: PCGrad (gradient surgery)")
            elif self.mo_method == 'cos_gate':
                print(f"✓ Multi-objective optimizer: Cosine gating (Du et al. 2018, "
                      f"mode={self.cos_gate_mode}, threshold={self.cos_gate_threshold}, "
                      f"ema={self.cos_gate_ema})")
            elif self.mo_method == 'imtlg':
                print(f"✓ Multi-objective optimizer: IMTL-G (impartial multi-task learning)")
            elif self.mo_method == 'uncertainty':
                print("✓ Multi-objective optimizer: Uncertainty Weighting "
                      "(Kendall et al. 2018, learned log-variances s_diff, s_aux)")
            elif self.mo_method == 'gradnorm':
                from Models.gradnorm import GradNormBalancer
                _gradnorm_use_flags = {
                    'diffusion_loss':    True,
                    'voxel_energy_loss': get(self.params, 'use_voxel_energy_loss', False),
                    'laplacian_loss':    get(self.params, 'use_laplacian_loss',     False),
                    'energy_loss':       get(self.params, 'use_energy_loss',        False),
                    'moment_loss':       get(self.params, 'use_moment_matching',    False),
                    'sparsity_loss':     get(self.params, 'use_sparsity',           False),
                }
                objectives = [k for k, v in _gradnorm_use_flags.items() if v]

                self.gradnorm_balancer = GradNormBalancer(
                    num_tasks=len(objectives),
                    alpha=self.gradnorm_alpha,
                    lr=self.gradnorm_lr,
                    device=self.device,
                )
                self.gradnorm_objectives = objectives
                print(f"✓ Multi-objective optimizer: GradNorm "
                      f"(alpha={self.gradnorm_alpha}, tasks={objectives})")

        if hasattr(self, 'setup_ema'):
            print("Setting up EMA model...")
            self.setup_ema()

        self.sample_periodically = get(self.params, "sample_periodically", False)
        if self.sample_periodically:
            self.sample_every = get(self.params, "sample_every", 1)
            self.sample_every_n_samples = get(self.params, "sample_every_n_samples", 100000)
            print(f'train_model: sample_periodically set to True. Sampling {self.sample_every_n_samples} every'
                  f' {self.sample_every} epochs. This may significantly slow down training!')

        self.log = get(self.params, "log", True)
        if self.log:
            log_dir = self.doc.basedir
            self.logger = SummaryWriter(log_dir)
            print(f"train_model: Logging to log_dir {log_dir}")
        else:
            print("train_model: log set to False. No logs will be written")

    def set_optimizer(self, steps_per_epoch=1, params=None):
        if params is None:
            params = self.params

        uw_params = []
        if getattr(self, 'use_uncertainty_weighting', False):
            uw_params = [self.s_diff, self.s_aux]

        self.optimizer = torch.optim.AdamW(
            list(self.net.parameters()) + uw_params,
            lr=params.get("lr", 0.0002),
            betas=params.get("betas", [0.9, 0.999]),
            eps=params.get("optimizer_eps", 1e-6),
            weight_decay=params.get("weight_decay", 0.)
        )

        # self.optimizer = torch.optim.AdamW(
        #     self.net.parameters(),
        #     lr=params.get("lr", 0.0002),
        #     betas=params.get("betas", [0.9, 0.999]),
        #     eps=params.get("optimizer_eps", 1e-6),
        #     weight_decay=params.get("weight_decay", 0.)
        # )
        self.scheduler = set_scheduler(self.optimizer, params, steps_per_epoch, last_epoch=-1)

    def _build_voxel_cfd_cond_loader(self):
        batch_size_sample = get(self.params, "batch_size_sample", 100)

        ds = CaloChallengeDataset(
            self.val_CFD_hdf5_file,
            self.params.get('particle_type'),
            self.params.get('xml_filename'),
            transform=self.transforms,
            device=self.device,
            single_energy=self.single_energy
        )

        transformed_cond = ds.energy

        self.voxel_cfd_cond = DataLoader(
            dataset=transformed_cond,
            batch_size=batch_size_sample,
            shuffle=False
        )

        try:
            n = len(transformed_cond)
            cdim = transformed_cond.shape[1] if hasattr(transformed_cond, "shape") and transformed_cond.dim() == 2 else None
            print(f"[Voxel CFD] Condition tensor: N={n}, cond_dim={cdim}, batch_size_sample={batch_size_sample}")
            print(f"[Voxel CFD] Using CFD HDF5: {self.val_CFD_hdf5_file}")
        except Exception:
            print(f"[Voxel CFD] Built condition loader from: {self.val_CFD_hdf5_file}")

    def _compute_voxel_cfd_scalar(self, x_gen_all, cond_all):
        if not isinstance(x_gen_all, torch.Tensor):
            raise TypeError(f"x_gen_all must be a torch.Tensor, got {type(x_gen_all)}")
        if not isinstance(cond_all, torch.Tensor):
            raise TypeError(f"cond_all must be a torch.Tensor, got {type(cond_all)}")

        x = x_gen_all.to(self.device)
        c = cond_all.to(self.device)
        if not torch.is_floating_point(c):
            c = c.float()

        for fn in self.transforms[::-1]:
            x, c = fn(x, c, rev=True)

        if x.dim() != 2 or x.shape[1] != 45 * 16 * 9:
            raise ValueError(f"Expected physical showers shape (N,6480), got {tuple(x.shape)}")

        vox = x.detach().cpu().numpy().reshape(-1, 45, 16, 9)
        C_gen = calculate_correlation_voxel(vox)

        diff = C_gen - self.C_ref_voxel
        fro_diff = float(np.sqrt(np.sum(diff * diff)))
        voxel_cfd = fro_diff / (float(self.fro_norm_ref) + 1e-12)

        return voxel_cfd

    def run_training(self):

        self.prepare_training()

        samples = []
        n_epochs = get(self.params, "n_epochs", 100)

        past_epochs = get(self.params, "total_epochs", 0)
        resume_ckpt = get(self.params, "resume_checkpoint", None)
        if resume_ckpt:
            past_epochs = self.resume(resume_ckpt)
            n_epochs    = n_epochs - past_epochs      # n_epochs stays the TOTAL (e.g. 800) in the YAML
            self._metrics_epoch_offset = past_epochs
        elif past_epochs != 0:
            self.load(epoch=past_epochs)
            self.scheduler = set_scheduler(self.optimizer, self.params, self.n_trainbatches, last_epoch=self.params.get("total_epochs", -1)*self.n_trainbatches)
        print(f"train_model: Model has been trained for {past_epochs} epochs before.")
        print(f"train_model: Beginning training. n_epochs set to {n_epochs}")
        t_0 = time.time()
        for e in range(n_epochs):
            t0 = time.time()

            self.epoch = past_epochs + e
            self.net.train()
            one_s = time.time()
            self.train_one_epoch()
            print("One epoch time: ", time.time()-one_s)
            if (self.epoch + 1) % self.validate_every == 0:
                self.eval()
                self.validate_one_epoch()

            # REBUTTAL: write train_val_metrics.csv during training, not only at the end,
            # so short diagnostic runs (e.g. gradient-angle checks) can be read while running.
            _csv_every = int(get(self.params, 'csv_save_every', 0) or 0)
            if _csv_every > 0 and (self.epoch + 1) % _csv_every == 0:
                self.save_all_metrics()

            if self.sample_periodically:
                if (self.epoch + 1) % self.sample_every == 0:
                    self.eval()
                    if get(self.params, "reconstruct", False):
                        samples, c = self.reconstruct_n()
                    else:
                        samples, c = self.sample_n()
                    self.plot_samples(samples=samples, conditions=c, name=self.epoch, energy=self.single_energy)

            voxel_cfd_value = np.nan

            if self.validate_voxel_CFD and self.validate_voxel_CFD_every > 0:
                if (self.epoch + 1) % self.validate_voxel_CFD_every == 0:
                    self.eval()
                    self.net.eval()

                    ddim_steps = get(self.params, "voxel_CFD_ddim_steps", 400)
                    eta = get(self.params, "voxel_CFD_ddim_eta", 0.0)

                    gen_chunks = []
                    cond_chunks = []

                    with torch.inference_mode():
                        for cond_batch in self.voxel_cfd_cond:
                            if not isinstance(cond_batch, torch.Tensor):
                                raise TypeError(f"Expected Tensor from voxel_cfd_cond loader, got {type(cond_batch)}")

                            cond_batch = cond_batch.to(self.device)
                            if not torch.is_floating_point(cond_batch):
                                cond_batch = cond_batch.float()

                            x_gen = self.ddim_sample(cond_batch, eta=eta, ddim_steps=ddim_steps)

                            gen_chunks.append(x_gen.detach().cpu())
                            cond_chunks.append(cond_batch.detach().cpu())

                    x_gen_all = torch.cat(gen_chunks, dim=0)
                    cond_all  = torch.cat(cond_chunks, dim=0)

                    voxel_cfd_value = self._compute_voxel_cfd_scalar(
                        x_gen_all=x_gen_all,
                        cond_all=cond_all
                    )

                    print(f"[Voxel CFD] Epoch {self.epoch+1}: voxel_CFD = {voxel_cfd_value:.6f}")

            self.val_voxel_cfd_epoch = np.append(self.val_voxel_cfd_epoch, voxel_cfd_value)

            if get(self.params, "save_periodically", False):
                if (self.epoch + 1) % get(self.params, "save_every", 10) == 0 or self.epoch == 0:
                    self.save(epoch=f"{self.epoch}")
            print(f"Epoch {self.epoch}: LR = {self.scheduler.get_last_lr()[0]}")
            if e == 0:
                t1 = time.time()
                dtEst = (t1-t0) * n_epochs
                print(f"Training time estimate: {dtEst/60:.2f} min = {dtEst/60**2:.2f} h")
            sys.stdout.flush()
        t_1 = time.time()
        traintime = t_1 - t_0
        self.params['train_time'] = traintime
        print(
            f"train_model: Finished training {n_epochs} epochs after {traintime:.2f} s = {traintime / 60:.2f} min = {traintime / 60 ** 2:.2f} h.", flush=True)

        print("train_model: Saving diagnostics", flush=True)
        self.save_all_metrics()

        self.save()
        if get(self.params, "sample", True):
            if get(self.params, "reconstruct", False):
                samples, c = self.reconstruct_n()
            else:
                samples, c = self.sample_n()
            self.plot_samples(samples=samples, conditions=c, energy=self.single_energy)

    def combine_losses(self, loss_tensors):
        """
        Combine losses using the selected multi-objective method.
        """

        if getattr(self, 'use_uncertainty_weighting', False):
            L_diff = loss_tensors['diffusion_loss']            # already unweighted
            
            if self.use_laplacian_loss:
                L_aux = loss_tensors.get('laplacian_loss_unweighted',
                                         loss_tensors['laplacian_loss'])
                lam_t = self.get_laplacian_loss_weight()
            elif self.use_voxel_energy_loss:
                L_aux = loss_tensors.get('voxel_energy_loss_unweighted',
                                         loss_tensors['voxel_energy_loss'])
                lam_t = self.get_voxel_loss_weight()
            else:
                return L_diff, {}
    
            p_diff = torch.exp(-self.s_diff)
            p_aux  = torch.exp(-self.s_aux)
    
            aux_term = 0.5 * p_aux * L_aux + 0.5 * self.s_aux
            if self.uw_use_schedule_envelope:
                aux_term = lam_t * aux_term        # same warmup/decay timing as other methods
    
            total_loss = 0.5 * p_diff * L_diff + 0.5 * self.s_diff + aux_term
    
            mo_info = {
                'uw_weight_diff':   float((0.5 * p_diff).detach()),
                'uw_weight_aux':    float((0.5 * p_aux).detach()),
                'uw_lambda_env':    float(lam_t),
                's_diff':           float(self.s_diff.detach()),
                's_aux':            float(self.s_aux.detach()),
            }
            return total_loss, mo_info
        
        if self.mo_method == 'none' or self.mo_optimizer is None:
            return loss_tensors['diffusion_loss'], {}

        if self.mo_method in ('config', 'grad_blend', 'pcgrad', 'imtlg', 'cos_gate'):
            return loss_tensors['diffusion_loss'], {}

        use_flags = {
            'diffusion_loss':    True,
            'energy_loss':       self.use_energy_loss,
            'moment_loss':       self.use_moment_matching,
            'sparsity_loss':     self.use_sparsity,
            'voxel_energy_loss': self.use_voxel_energy_loss,
            'voxel_shape_loss':  self.use_voxel_shape_loss,
            'laplacian_loss':    self.use_laplacian_loss,
        }

        # REBUTTAL FIX: pass only enabled objectives; '*_unweighted' keys were
        # previously summed at weight 1.0 by WeightedSumMethod.combine.
        active = {k: loss_tensors[k] for k, on in use_flags.items() if on and k in loss_tensors}
        total_loss, mo_info = self.mo_optimizer.combine(active, use_flags)

        return total_loss, mo_info

    def _get_config_objectives(self, loss_tensors: dict) -> list[str]:
        """
        Decide which objectives participate in gradient-based MO methods.
        """
        cfg = getattr(self, "params", {}) or {}
        requested = cfg.get("config_objectives", None)

        if requested is not None:
            return [k for k in requested if k in loss_tensors]

        default_order = [
            "diffusion_loss",
            "residual_loss",
            "energy_loss",
            "moment_loss",
            "sparsity_loss",
            'voxel_energy_loss',
            'voxel_shape_loss',
            "laplacian_loss",
        ]
        return [k for k in default_order if k in loss_tensors]

    # ============================================================
    # GRADIENT CONFLICT DIAGNOSTICS
    # ============================================================

    def _compute_conflict_diagnostics_only(self, loss_tensors: dict) -> dict:
        """
        Compute gradient conflict diagnostics WITHOUT affecting optimization.

        Calls backward(retain_graph=True) on each loss separately, collects
        flat gradient vectors, computes norms / cosines / conflict flags,
        then zeros all gradients. The computation graph remains intact for
        the main backward() call that follows.

        Keys returned use '_' not '/' so CSV column names are valid pandas
        identifiers. All keys are prefixed 'grad_diag_' for easy filtering.

        Losses diagnosed (in order, only those present in loss_tensors):
            diffusion_loss, voxel_energy_loss, laplacian_loss,
            energy_loss, moment_loss, sparsity_loss

        Returns
        -------
        dict  — empty dict if fewer than 2 losses are present or if any
                backward() call fails (training is not interrupted).
        """
        params = [p for p in self.net.parameters() if p.requires_grad]

        def _get_grad_vec(loss):
            # zero before backward
            for p in params:
                if p.grad is not None:
                    p.grad.zero_()
            loss.backward(retain_graph=True)
            vecs = []
            for p in params:
                if p.grad is not None:
                    vecs.append(p.grad.detach().clone().flatten())
                else:
                    vecs.append(torch.zeros(p.numel(), device=loss.device))
            # zero after collection — leave graph alive
            for p in params:
                if p.grad is not None:
                    p.grad.zero_()
            return torch.cat(vecs)

        # canonical order: diffusion always first
        diag_order = [
            "diffusion_loss",
            "voxel_energy_loss",
            "laplacian_loss",
            "energy_loss",
            "moment_loss",
            "sparsity_loss",
        ]
        present = [k for k in diag_order if k in loss_tensors]

        if len(present) < 2:
            return {}

        # collect gradient vectors
        grads = {}
        for name in present:
            try:
                grads[name] = _get_grad_vec(loss_tensors[name])
            except Exception as e:
                print(f"[GradDiag] backward failed for {name}: {e}")
                return {}

        info = {}
        g_diff    = grads["diffusion_loss"]
        self._last_g_d = g_diff          # REBUTTAL: for AdamW update logging
        norm_diff = float(g_diff.norm().item()) + 1e-10
        info["grad_diag_norm_diffusion"] = norm_diff

        # ── diffusion vs each auxiliary ───────────────────────────────────────
        for name in present[1:]:
            g_aux    = grads[name]
            norm_aux = float(g_aux.norm().item())
            dot      = float(torch.dot(g_diff, g_aux).item())
            cos      = float(np.clip(dot / (norm_diff * (norm_aux + 1e-10)), -1.0, 1.0))
            angle    = float(np.degrees(np.arccos(cos)))

            # sanitize name for CSV: replace any special chars
            tag = name.replace("/", "_")

            info[f"grad_diag_norm_{tag}"]              = norm_aux
            info[f"grad_diag_ratio_{tag}_over_diff"]   = norm_aux / norm_diff
            info[f"grad_diag_cos_diff__{tag}"]         = cos
            info[f"grad_diag_angle_deg_diff__{tag}"]   = angle
            info[f"grad_diag_conflict_diff__{tag}"]    = float(cos < 0)

        # ── pairwise among auxiliary losses ───────────────────────────────────
        aux_names = present[1:]
        for i in range(len(aux_names)):
            for j in range(i + 1, len(aux_names)):
                na, nb   = aux_names[i], aux_names[j]
                ga, gb   = grads[na], grads[nb]
                na_n     = float(ga.norm().item()) + 1e-10
                nb_n     = float(gb.norm().item()) + 1e-10
                cos_ab   = float(np.clip(
                    float(torch.dot(ga, gb).item()) / (na_n * nb_n), -1.0, 1.0
                ))
                tag_a = na.replace("/", "_")
                tag_b = nb.replace("/", "_")
                info[f"grad_diag_cos_{tag_a}__{tag_b}"]      = cos_ab
                info[f"grad_diag_conflict_{tag_a}__{tag_b}"] = float(cos_ab < 0)

        return info

    # ============================================================
    # GRADIENT STEP HELPERS
    # ============================================================

    def _compute_per_objective_grads(self, loss_tensors: dict, objectives: list):
        """
        Backpropagate each objective separately and collect flat gradient vectors.

        Returns
        -------
        grads    : list[Tensor]  one flat gradient vector per objective
        grad_ok  : bool          False if any gradient contains NaN or Inf
        """
        grads   = []
        grad_ok = True

        for i, name in enumerate(objectives):
            self.optimizer.zero_grad(set_to_none=True)
            retain = (i < len(objectives) - 1)
            loss_tensors[name].backward(retain_graph=retain)
            g = get_gradient_vector(self.net)
            grads.append(g)
            if i == 0:
                self._last_g_d = g.detach().clone()   # REBUTTAL: raw diffusion grad; clone so later clipping of p.grad cannot alias it
            elif i == 1:
                self._last_g_a = g.detach().clone()   # E2: raw auxiliary grad (unweighted if use_unweighted_loss_for_grad)

            if torch.isnan(g).any() or torch.isinf(g).any():
                grad_ok = False

        return grads, grad_ok

    def _compute_gradient_diagnostics(self, grads: list, objectives: list,
                                       g_combined=None) -> dict:
        """
        Compute gradient diagnostics. All angles in degrees, cosines clipped to [-1,1].
        Norm ratios use objectives[0] (diffusion_loss) as denominator.
        """
        info  = {}
        norms = [float(torch.linalg.vector_norm(g).item()) for g in grads]

        for name, n in zip(objectives, norms):
            info[f"gnorm_{name}"] = n

        norm_diff = norms[0] + 1e-10
        for name, n in zip(objectives[1:], norms[1:]):
            info[f"gnorm_ratio_{name}_over_diff"] = n / norm_diff

        for i in range(len(objectives)):
            for j in range(i + 1, len(objectives)):
                denom  = (norms[i] * norms[j]) + 1e-10
                cos_ij = float(np.clip(
                    float(torch.dot(grads[i], grads[j]).item()) / denom,
                    -1.0, 1.0
                ))
                info[f"cos_{objectives[i]}__{objectives[j]}"]       = cos_ij
                info[f"angle_deg_{objectives[i]}__{objectives[j]}"] = float(np.degrees(np.arccos(cos_ij)))

        if g_combined is not None:
            norm_combined = float(torch.linalg.vector_norm(g_combined).item())
            info["gnorm_combined"] = norm_combined
            for name, g, n in zip(objectives, grads, norms):
                cos_ci = float(np.clip(
                    float(torch.dot(g_combined, g).item()) / ((norm_combined + 1e-10) * (n + 1e-10)),
                    -1.0, 1.0
                ))
                info[f"cos_combined__{name}"]       = cos_ci
                info[f"angle_deg_combined__{name}"] = float(np.degrees(np.arccos(cos_ci)))

        # ── Unified MO comparison aliases (identical keys across all methods) ──
        # mo_conflict_angle_{i}_{j} is the angle between objectives[i] and
        # objectives[j], indexed by position in the objectives list.
        # objectives[0] is always diffusion_loss, so mo_conflict_angle_0_1 is
        # diffusion vs the first physics loss. mo_conflict_angle_primary is the
        # diffusion-vs-first-aux shortcut. mo_magnitude_ratio is the applied
        # combined-step norm relative to the pure diffusion gradient norm.
        for i in range(len(objectives)):
            for j in range(i + 1, len(objectives)):
                info[f"mo_conflict_angle_{i}_{j}"] = \
                    info[f"angle_deg_{objectives[i]}__{objectives[j]}"]

        if len(objectives) >= 2:
            info["mo_conflict_angle_primary"] = \
                info[f"angle_deg_{objectives[0]}__{objectives[1]}"]

        if g_combined is not None:
            info["mo_magnitude_ratio"] = info["gnorm_combined"] / (norms[0] + 1e-10)

        # Write the index->name legend once so the numeric columns are
        # self-documenting. Assumes the enabled objective set is fixed for the
        # run (it is, since it comes from the config flags).
        if not getattr(self, "_mo_legend_logged", False):
            self._mo_legend_logged = True
            legend = {
                "objective_index": {i: name for i, name in enumerate(objectives)},
                "conflict_pairs": {
                    f"mo_conflict_angle_{i}_{j}": f"{objectives[i]}__{objectives[j]}"
                    for i in range(len(objectives))
                    for j in range(i + 1, len(objectives))
                },
                "mo_conflict_angle_primary": (
                    f"{objectives[0]}__{objectives[1]}" if len(objectives) >= 2 else None
                ),
            }
            try:
                import json
                with open(self.doc.get_file("mo_conflict_angle_legend.json"), "w") as _f:
                    json.dump(legend, _f, indent=2)
                print(f"[MO legend] objectives order: {list(enumerate(objectives))}")
                print(f"[MO legend] saved mo_conflict_angle_legend.json")
            except Exception as _e:
                print(f"[MO legend] could not save legend: {_e}")

        return info

    # ─────────────────────────────────────────────────────────────────────────
    # Gate guard for schedule-gated runs (S2/S3)  — REBUTTAL
    # ─────────────────────────────────────────────────────────────────────────

    def _drop_inactive_aux(self, grads: list, objectives: list):
        """
        When w_aux(s) = 0 (S2 warmup, S3 terminal phase) the aux gradient is
        exactly zero. ConFIG / IMTL-G normalize by its length (0/0 -> NaN), so
        zero-norm aux gradients are removed before the operator runs.

        Returns (grads, objectives, closed). closed=True means every aux
        gradient was zero: the caller applies grads[0] (pure denoising, same as
        grad_blend with the gate closed) and skips the operator.
        Diffusion (index 0) is always kept.
        """
        keep = [0] + [i for i in range(1, len(grads))
                      if float(torch.linalg.vector_norm(grads[i]).item()) > 0.0]
        grads      = [grads[i] for i in keep]
        objectives = [objectives[i] for i in keep]
        return grads, objectives, (len(keep) == 1)

    # ─────────────────────────────────────────────────────────────────────────
    # ConFIG
    # ─────────────────────────────────────────────────────────────────────────

    def _step_with_config(self, loss_tensors: dict) -> dict:
        """
        ConFIG update: combined gradient is the unit bisector of all objective
        gradients, scaled by the length model.
        """
        info       = {}
        objectives = self._get_config_objectives(loss_tensors)

        assert objectives[0] == "diffusion_loss", (
            f"ConFIG requires diffusion_loss at index 0, got: {objectives}"
        )
        if len(objectives) < 2:
            return {"config_used": 0.0}

        grads, grad_ok = self._compute_per_objective_grads(loss_tensors, objectives)

        if not grad_ok:
            apply_gradient_vector(self.net, grads[0])
            return {"config_used": 0.0}

        grads, objectives, _gate_closed = self._drop_inactive_aux(grads, objectives)
        if _gate_closed:
            apply_gradient_vector(self.net, grads[0])
            return {"config_used": 0.0, "gate_closed": 1.0, "aux_active": 0.0}

        g_config = ConFIG_update(grads, use_least_square=False, rtol=0.0001)
        apply_gradient_vector(self.net, g_config)
        _verify_info = self._verify_mo_applied(grads, g_config, "config")
        

        # ── pinv diagnostic + gradient saver ────────────────────────────────
        step_log_epoch_diag = getattr(self, "params", {}).get("step_log_epoch", -1)
        current_epoch_diag  = getattr(self, "epoch", -1)
        if step_log_epoch_diag >= 0 and current_epoch_diag == step_log_epoch_diag:
            import math as _math, os as _os
            with torch.no_grad():
                _grads_st = torch.stack(grads)
                _norms    = _grads_st.norm(dim=1)
                _units    = torch.nan_to_num(_grads_st / _norms.unsqueeze(1), 0)
                _best     = torch.linalg.pinv(_units) @ torch.ones(2, device=_units.device)
                _dot_u0   = float(torch.dot(_best, _units[0]).item())
                _dot_u1   = float(torch.dot(_best, _units[1]).item())
                _cos_u0u1 = float(torch.dot(_units[0], _units[1]).item())
                _angle_u  = float(_math.acos(max(-1.0, min(1.0, _cos_u0u1))) * 180 / _math.pi)
                _norm_u1  = float(_units[1].norm().item())
                _is_healthy = abs(_dot_u0) > 0.5 and abs(_dot_u1) > 0.5
                print(
                    f"[pinv_diag] step={self.global_step:6d} | "
                    f"angle_units={_angle_u:7.3f}° | "
                    f"norm_u1={_norm_u1:.6f} | "
                    f"dot(best,u0)={_dot_u0:+.6f} | "
                    f"dot(best,u1)={_dot_u1:+.6f} | "
                    f"{'HEALTHY' if _is_healthy else 'BROKEN '}"
                )
                # Save gradients for up to 5 healthy and 5 broken steps
                _save_root = self.doc.get_file("grad_saves")
                _os.makedirs(_save_root, exist_ok=True)
                _category  = "healthy" if _is_healthy else "broken"
                _cat_dir   = _os.path.join(_save_root, _category)
                _os.makedirs(_cat_dir, exist_ok=True)
                _existing  = len([f for f in _os.listdir(_cat_dir) if f.endswith('.pt')])
                if _existing < 5:
                    _save_path = _os.path.join(_cat_dir, f"step_{self.global_step:06d}.pt")
                    torch.save({
                        "step":         self.global_step,
                        "angle_units":  _angle_u,
                        "dot_best_u0":  _dot_u0,
                        "dot_best_u1":  _dot_u1,
                        "category":     _category,
                        "g_diff":       grads[0].cpu(),
                        "g_vox":        grads[1].cpu(),
                        "g_config":     g_config.cpu(),
                        "u_diff":       _units[0].cpu(),
                        "u_vox":        _units[1].cpu(),
                        "best_dir":     _best.cpu(),
                        "norm_diff":    float(_norms[0].item()),
                        "norm_vox":     float(_norms[1].item()),
                    }, _save_path)
                    print(f"[grad_save]  Saved {_category} step {self.global_step} -> {_save_path}")
        # ─────────────────────────────────────────────────────────────────────

        info = self._compute_gradient_diagnostics(grads, objectives, g_combined=g_config)
        info["config_used"]           = 1.0
        info["config_num_objectives"] = float(len(objectives))
        info["gate_closed"]           = 0.0
        info["aux_active"]            = 1.0
        info.update(_verify_info)

        # ── Step-level angle logger (set step_log_epoch in YAML to enable) ──
        step_log_epoch = getattr(self, "params", {}).get("step_log_epoch", -1)
        current_epoch  = getattr(self, "epoch", -1)
        if step_log_epoch >= 0 and current_epoch == step_log_epoch:
            import csv
            log_path = self.doc.get_file(f"step_angles_epoch{step_log_epoch}.csv")
            write_header = not os.path.exists(log_path)
            with open(log_path, "a", newline="") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow([
                        "global_step",
                        "angle_diff_vox",
                        "angle_combined_diff",
                        "angle_combined_vox",
                        "bisector_gap",
                        "norm_diff",
                        "norm_vox",
                        "norm_combined",
                    ])
                writer.writerow([
                    self.global_step,
                    info.get("angle_deg_diffusion_loss__voxel_energy_loss", float("nan")),
                    info.get("angle_deg_combined__diffusion_loss",          float("nan")),
                    info.get("angle_deg_combined__voxel_energy_loss",       float("nan")),
                    info.get("angle_deg_combined__diffusion_loss",          float("nan"))
                    - info.get("angle_deg_combined__voxel_energy_loss",     float("nan")),
                    info.get("gnorm_diffusion_loss",    float("nan")),
                    info.get("gnorm_voxel_energy_loss", float("nan")),
                    info.get("gnorm_combined",          float("nan")),
                ])
        # ────────────────────────────────────────────────────────────────────

        return info

    # ─────────────────────────────────────────────────────────────────────────
    # Gradient Blending
    # ─────────────────────────────────────────────────────────────────────────

    def _step_with_grad_blend(self, loss_tensors: dict) -> dict:
        """
        Gradient blending with:
          - Adaptive alpha: bisector direction with linear decay toward diffusion
            as conflict grows between blend_alpha_decay_start and blend_fallback_threshold.
          - GradNorm adaptive magnitude: w_diff*||g_diff|| + w_vox*||g_vox||.
          - Unweighted loss for gradient: uses raw loss tensor when
            use_unweighted_loss_for_grad=True (avoids lambda schedule bias).
          - Conflict fallback: pure diffusion gradient above blend_fallback_threshold.
          - NaN logging: tracks grad_ok failures for diagnostics.
        """
        info       = {}
        objectives = self._get_config_objectives(loss_tensors)

        assert objectives[0] == "diffusion_loss", (
            f"grad_blend requires diffusion_loss at index 0, got: {objectives}"
        )
        if len(objectives) < 2:
            return {"blend_used": 0.0}

        # ── Use unweighted losses for gradient computation if flag set ────────
        use_unweighted = getattr(self, 'use_unweighted_loss_for_grad', False)
        # ── Step 1: GradNorm FIRST (before graph is freed) ──────────────────
        # GradNorm uses autograd.grad with retain_graph=True internally,
        # so the graph stays intact. _compute_per_objective_grads runs after
        # and frees the graph normally.
        gradnorm_info  = {}
        beta_magnitude = None   # filled after norms are computed below
        self.blend_anchor_magnitude_to_diff = get(self.params, 'blend_anchor_magnitude_to_diff', False)
        
        if self.gradnorm_balancer is not None:
            losses_for_gradnorm = []
            for k in objectives:
                unweighted_key = k + '_unweighted'
                if use_unweighted and unweighted_key in loss_tensors:
                    losses_for_gradnorm.append(loss_tensors[unweighted_key])
                else:
                    losses_for_gradnorm.append(loss_tensors[k])
            shared_params = list(self.net.parameters())
            _, gradnorm_info, _ = self.gradnorm_balancer.step(
                losses=losses_for_gradnorm,
                objectives=objectives,
                shared_params=shared_params,
                all_params=None,
            )
        # ── Step 2: Per-objective grads (frees graph) ─────────────────────────
        grad_loss_tensors = {}
        for k in objectives:
            unweighted_key = k + '_unweighted'
            if use_unweighted and unweighted_key in loss_tensors:
                grad_loss_tensors[k] = loss_tensors[unweighted_key]
            else:
                grad_loss_tensors[k] = loss_tensors[k]

        grads, grad_ok = self._compute_per_objective_grads(grad_loss_tensors, objectives)

        if not grad_ok:
            if not hasattr(self, '_grad_nan_count'):
                self._grad_nan_count = 0
            self._grad_nan_count += 1
            apply_gradient_vector(self.net, grads[0])
            return {
                "blend_used":     0.0,
                "grad_nan":       1.0,
                "grad_nan_total": float(self._grad_nan_count),
            }

        alpha = self.blend_alpha
        norms = [float(torch.linalg.vector_norm(g).item()) for g in grads]
        units = [g / (n + 1e-10) for g, n in zip(grads, norms)]

        # ── Step 3a: Magnitude control ────────────────────────────────────────
        use_gref_clipping = get(self.params, 'blend_use_gref_clipping', False)

        if use_gref_clipping:
            # professor's framework: g_ref = ||g_diff|| x cos(theta_combined_diff)
            # compute combined unit direction first (before clipping)
            g_dir_pre = units[0].clone()
            aux_w_pre = self.blend_alpha / max(len(objectives) - 1, 1)
            for u in units[1:]:
                g_dir_pre = g_dir_pre + aux_w_pre * u
            dir_norm_pre    = float(torch.linalg.vector_norm(g_dir_pre).item())
            g_combined_unit = g_dir_pre / (dir_norm_pre + 1e-10)

            cos_diff = float(torch.dot(units[0],
                             g_combined_unit).clamp(-1, 1).item())
            g_ref    = norms[0] * max(cos_diff, self.blend_gref_floor)   # floor (default 0.05)

            # clip both gradients to g_ref scale
            scale_diff = min(1.0, g_ref / (norms[0] + 1e-8))
            scale_vox  = min(1.0, g_ref / (norms[1] + 1e-8))

            grads[0] = grads[0] * scale_diff
            grads[1] = grads[1] * scale_vox

            # recompute norms and units after clipping
            norms = [float(torch.linalg.vector_norm(g).item()) for g in grads]
            units = [g / (n + 1e-10) for g, n in zip(grads, norms)]

            beta_magnitude = norms[0]   # magnitude now controlled by clipping
            #beta_magnitude = min(norms[0], norms[1])

            # log clipping diagnostics
            info['blend_gref']       = g_ref
            info['blend_scale_diff'] = scale_diff
            info['blend_scale_vox']  = scale_vox
            info['blend_cos_diff']   = cos_diff

        elif self.gradnorm_balancer is not None and not self.blend_anchor_magnitude_to_diff:
            w = self.gradnorm_balancer.weights.detach()
            beta_magnitude = float(sum(w[i] * norms[i] for i in range(len(norms))))
        else:
            beta_magnitude = norms[0]

        # ── ensure gref keys always exist for consistent CSV columns ──────────
        info.setdefault('blend_gref',       float('nan'))
        info.setdefault('blend_scale_diff', float('nan'))
        info.setdefault('blend_scale_vox',  float('nan'))
        info.setdefault('blend_cos_diff',   float('nan'))   
        # save gref info before overwrite
        gref_info = {k: info[k] for k in
                     ['blend_gref','blend_scale_diff','blend_scale_vox','blend_cos_diff']
                     if k in info}
          
        # ── Step 3b: magnitude ratio logging ─────────────────────────────────
        _mag_ratio  = beta_magnitude / (norms[0] + 1e-8)
        _mag_capped = 0.0   # clipping handled in Step 3a
                
        # ── Step 4: Compute conflict angle ────────────────────────────────────
        import math as _math
        cos_theta = float(torch.dot(units[0], units[1]).clamp(-1, 1).item())
        theta_deg = _math.acos(cos_theta) * 180.0 / _math.pi

        fallback_threshold = getattr(self, 'blend_fallback_threshold', 150.0)
        alpha_decay_start  = getattr(self, 'blend_alpha_decay_start',  120.0)

        # ── REBUTTAL: angle-regime logging ────────────────────────────────────
        # aux_active = 0 when w_aux(s) = 0 (gate closed): g_a = 0, theta reads a
        # meaningless 90 deg, and all regime flags are 0. Fraction of ACTIVE
        # steps in each regime = mean(regime) / mean(aux_active), computed per
        # epoch in train_one_epoch (keys *_frac_active).
        _aux_active = float(norms[1] > 0.0)
        regime_info = {
            "aux_active":            _aux_active,
            "blend_regime_full":     _aux_active * float(theta_deg <= alpha_decay_start),
            "blend_regime_decay":    _aux_active * float(alpha_decay_start < theta_deg <= fallback_threshold),
            "blend_regime_fallback": _aux_active * float(theta_deg > fallback_threshold),
        }
        if _aux_active == 0.0:
            _reg = "inactive"
        elif theta_deg <= alpha_decay_start:
            _reg = "full"
        elif theta_deg <= fallback_threshold:
            _reg = "decay"
        else:
            _reg = "fallback"
        self._last_rule_info = {"regime": _reg, "theta_deg": theta_deg}

        # ── Step 5: Adaptive alpha ────────────────────────────────────────────
        if theta_deg <= alpha_decay_start:
            effective_alpha = alpha
        elif theta_deg <= fallback_threshold:
            t = (theta_deg - alpha_decay_start) / (fallback_threshold - alpha_decay_start)
            effective_alpha = alpha * (1.0 - t)
        else:
            effective_alpha = 0.0

        g_direction = units[0].clone()
        aux_weight  = effective_alpha / max(len(objectives) - 1, 1)
        for u in units[1:]:
            g_direction = g_direction + aux_weight * u

        dir_norm = float(torch.linalg.vector_norm(g_direction).item())

        # ── Step 6: Conflict fallback ─────────────────────────────────────────
        if theta_deg > fallback_threshold or dir_norm < 1e-3:
            if _aux_active != 0.0:
                self._last_rule_info["regime"] = "fallback"   # path taken, incl. dir_norm < 1e-3
            g_blend = norms[0] * units[0]
            apply_gradient_vector(self.net, g_blend) 
            info = self._compute_gradient_diagnostics(grads, objectives, g_combined=g_blend)
            info.update(gref_info)
            info["blend_used"]              = 1.0
            info["blend_alpha"]             = alpha
            info["blend_effective_alpha"]   = 0.0
            info["blend_beta"]              = norms[0]
            info["blend_theta_deg"]         = theta_deg
            info["blend_conflict_fallback"] = 1.0
            info["config_num_objectives"]   = float(len(objectives))
            info["grad_nan"]                = 0.0
            info["grad_nan_total"]          = float(getattr(self, '_grad_nan_count', 0))
            info["blend_magnitude_ratio"]  = _mag_ratio
            info["blend_magnitude_capped"] = _mag_capped
            info.update({f"blend_{k}": v for k, v in gradnorm_info.items()})
            info.update(regime_info)
            return info

        beta    = beta_magnitude / (dir_norm + 1e-10)
        g_blend = beta_magnitude * (g_direction / (dir_norm + 1e-10))
        apply_gradient_vector(self.net, g_blend)

        info = self._compute_gradient_diagnostics(grads, objectives, g_combined=g_blend)
        info.update(gref_info)
        info["blend_used"]              = 1.0
        info["blend_alpha"]             = alpha
        info["blend_effective_alpha"]   = effective_alpha
        info["blend_beta"]              = beta
        info["blend_theta_deg"]         = theta_deg
        info["config_num_objectives"]   = float(len(objectives))
        info["blend_conflict_fallback"] = 0.0
        info["grad_nan"]                = 0.0
        info["grad_nan_total"]          = float(getattr(self, '_grad_nan_count', 0))
        info["blend_magnitude_ratio"]  = _mag_ratio
        info["blend_magnitude_capped"] = _mag_capped
        info.update({f"blend_{k}": v for k, v in gradnorm_info.items()})
        info.update(regime_info)

        return info

    # ─────────────────────────────────────────────────────────────────────────
    # Cosine gating (Du et al. 2018)  — REBUTTAL baseline
    # ─────────────────────────────────────────────────────────────────────────

    def _step_with_cos_gate(self, loss_tensors: dict) -> dict:
        """
        Cosine gating — Du et al., "Adapting Auxiliary Losses Using Gradient
        Similarity" (arXiv:1812.02224).

        unweighted (Alg. 1): g = g_d + sum_i 1[cos(g_d, g_i) >= threshold] * g_i
        weighted   (Alg. 2): g = g_d + sum_i max(0, cos(g_d, g_i)) * g_i

        No magnitude control: g_i enters at its own (scheduled) scale, as in the
        paper. Gradients come from the same tensors as grad_blend (weighted by
        w_aux(s) unless use_unweighted_loss_for_grad), so the S-schedule gate
        is identical: w_aux(s) = 0 gives g_i = 0 and a pure denoising step.
        """
        info       = {}
        objectives = self._get_config_objectives(loss_tensors)

        assert objectives[0] == "diffusion_loss", (
            f"cos_gate requires diffusion_loss at index 0, got: {objectives}"
        )
        if len(objectives) < 2:
            return {"cos_gate_used": 0.0}

        use_unweighted = getattr(self, 'use_unweighted_loss_for_grad', False)
        grad_loss_tensors = {}
        for k in objectives:
            unweighted_key = k + '_unweighted'
            if use_unweighted and unweighted_key in loss_tensors:
                grad_loss_tensors[k] = loss_tensors[unweighted_key]
            else:
                grad_loss_tensors[k] = loss_tensors[k]

        grads, grad_ok = self._compute_per_objective_grads(grad_loss_tensors, objectives)

        if not grad_ok:
            if not hasattr(self, '_grad_nan_count'):
                self._grad_nan_count = 0
            self._grad_nan_count += 1
            apply_gradient_vector(self.net, grads[0])
            return {
                "cos_gate_used":  0.0,
                "grad_nan":       1.0,
                "grad_nan_total": float(self._grad_nan_count),
            }

        mode      = getattr(self, 'cos_gate_mode', 'unweighted')
        threshold = float(getattr(self, 'cos_gate_threshold', 0.0))
        ema_beta  = float(getattr(self, 'cos_gate_ema', 0.0))

        g_d      = grads[0]
        norm_d   = float(torch.linalg.vector_norm(g_d).item())
        g_gate   = g_d.clone()
        gate_log = {}

        for name, g_i in zip(objectives[1:], grads[1:]):
            norm_i = float(torch.linalg.vector_norm(g_i).item())
            active = norm_i > 0.0
            cos_i  = float(np.clip(
                float(torch.dot(g_d, g_i).item()) / (norm_d * norm_i + 1e-10), -1.0, 1.0
            ))

            # EMA of the cosine; only updated while the aux loss is active
            if ema_beta > 0.0 and active:
                prev = self._cos_gate_ema_state.get(name, cos_i)
                self._cos_gate_ema_state[name] = ema_beta * prev + (1.0 - ema_beta) * cos_i
            cos_used = (self._cos_gate_ema_state.get(name, cos_i)
                        if ema_beta > 0.0 else cos_i)

            if mode == 'unweighted':
                coef = 1.0 if cos_used >= threshold else 0.0
            elif mode == 'weighted':
                coef = max(0.0, cos_used)
            else:
                raise ValueError(f"Unknown cos_gate_mode: '{mode}' (use 'unweighted' or 'weighted')")

            g_gate = g_gate + coef * g_i

            gate_log[f"cos_gate_cos_{name}"]      = cos_i
            gate_log[f"cos_gate_cos_used_{name}"] = cos_used
            gate_log[f"cos_gate_coef_{name}"]     = coef
            gate_log[f"cos_gate_open_{name}"]     = float(active and coef > 0.0)
            gate_log[f"aux_active_{name}"]        = float(active)

        apply_gradient_vector(self.net, g_gate)
        _verify_info = self._verify_mo_applied(grads, g_gate, "cos_gate")

        info = self._compute_gradient_diagnostics(grads, objectives, g_combined=g_gate)
        info.update(gate_log)
        info.update(_verify_info)

        # primary-aux shortcuts (objectives[1]), same role as blend_theta_deg etc.
        prim = objectives[1]
        info["cos_gate_cos"]  = gate_log[f"cos_gate_cos_{prim}"]
        info["cos_gate_coef"] = gate_log[f"cos_gate_coef_{prim}"]
        info["cos_gate_open"] = gate_log[f"cos_gate_open_{prim}"]
        info["aux_active"]    = gate_log[f"aux_active_{prim}"]

        info["cos_gate_used"]         = 1.0
        info["config_num_objectives"] = float(len(objectives))
        info["grad_nan"]              = 0.0
        info["grad_nan_total"]        = float(getattr(self, '_grad_nan_count', 0))

        return info

    # ─────────────────────────────────────────────────────────────────────────
    # PCGrad
    # ─────────────────────────────────────────────────────────────────────────
    def _verify_mo_applied(self, grads, g_combined, method):
        """
        Confirm the gradient sitting in p.grad equals g_combined (the method's
        output) and quantify how far it is from pure diffusion (grads[0]).
        Returns a dict of verify_* scalars for the CSV. Cheap-ish: one flatten.
        """
        if not get(self.params, "verify_mo", False):
            return {}
        import torch
        with torch.no_grad():
            applied = torch.cat([
                (p.grad.detach().flatten()
                 if p.grad is not None
                 else torch.zeros(p.numel(), device=g_combined.device))
                for p in self.net.parameters()
            ])
            g_diff = grads[0]

            match = torch.allclose(applied, g_combined, atol=1e-6, rtol=1e-4)
            rel_to_combined = float((applied - g_combined).norm()
                                    / (g_combined.norm() + 1e-12))
            cos_applied_diff = float(torch.dot(applied, g_diff)
                                     / (applied.norm() * g_diff.norm() + 1e-12))
            rel_to_diff = float((applied - g_diff).norm()
                                / (g_diff.norm() + 1e-12))
            # raw conflict of the first aux objective for context
            cos_diff_aux = float("nan")
            if len(grads) > 1:
                cos_diff_aux = float(torch.dot(grads[0], grads[1])
                                     / (grads[0].norm() * grads[1].norm() + 1e-12))

            tag = "OK" if match else "MISMATCH!!"
            print(f"[verify_mo:{method}] step={self.global_step:6d} {tag} | "
                  f"applied==combined: {match} (rel={rel_to_combined:.2e}) | "
                  f"vs g_diff: cos={cos_applied_diff:+.4f} rel={rel_to_diff:.3f} | "
                  f"cos(diff,aux)={cos_diff_aux:+.4f}")

            return {
                "verify_applied_eq_combined": 1.0 if match else 0.0,
                "verify_rel_to_combined":     rel_to_combined,
                "verify_cos_applied_diff":    cos_applied_diff,
                "verify_rel_to_diff":         rel_to_diff,
                "verify_cos_diff_aux":        cos_diff_aux,
            }
    def _step_with_pcgrad(self, loss_tensors: dict) -> dict:
        """
        PCGrad — Gradient Surgery (Yu et al., NeurIPS 2020).

        For each gradient g_i, remove the projection onto g_j when they conflict:
            if dot(g_i, g_j) < 0:
                g_i = g_i - ( dot(g_i, g_j) / ||g_j||^2 ) * g_j

        Projected gradients are summed and applied.
        """
        info       = {}
        objectives = self._get_config_objectives(loss_tensors)

        assert objectives[0] == "diffusion_loss", (
            f"pcgrad requires diffusion_loss at index 0, got: {objectives}"
        )
        if len(objectives) < 2:
            return {"pcgrad_used": 0.0}

        grads, grad_ok = self._compute_per_objective_grads(loss_tensors, objectives)

        if not grad_ok:
            apply_gradient_vector(self.net, grads[0])
            return {"pcgrad_used": 0.0}

        grads, objectives, _gate_closed = self._drop_inactive_aux(grads, objectives)
        if _gate_closed:
            apply_gradient_vector(self.net, grads[0])
            return {"pcgrad_used": 0.0, "gate_closed": 1.0, "aux_active": 0.0}

        g_pc = PCGradOperator().calculate_gradient(grads)
        apply_gradient_vector(self.net, g_pc)

        info = self._compute_gradient_diagnostics(grads, objectives, g_combined=g_pc)

        # pre-projection conflict count (how many pairs PCGrad had to handle)
        n_conflicts = sum(
            1 for i in range(len(grads)) for j in range(i + 1, len(grads))
            if float(torch.dot(grads[i], grads[j]).item()) < 0
        )
        info["pcgrad_used"]           = 1.0
        info["pcgrad_conflict_pairs"] = float(n_conflicts)
        info["gate_closed"]           = 0.0
        info["aux_active"]            = 1.0
        info["config_num_objectives"] = float(len(objectives))

        return info

    # ─────────────────────────────────────────────────────────────────────────
    # IMTL-G
    # ─────────────────────────────────────────────────────────────────────────

    def _step_with_imtlg(self, loss_tensors: dict) -> dict:
        """
        IMTL-G — Impartial Multi-Task Learning via Gradient (Liu et al., ICLR 2021).
        Finds weights α_i such that û_i · g_combined is equal for all i.
        """
        info       = {}
        objectives = self._get_config_objectives(loss_tensors)

        assert objectives[0] == "diffusion_loss", (
            f"imtlg requires diffusion_loss at index 0, got: {objectives}"
        )
        if len(objectives) < 2:
            return {"imtlg_used": 0.0}

        grads, grad_ok = self._compute_per_objective_grads(loss_tensors, objectives)

        if not grad_ok:
            apply_gradient_vector(self.net, grads[0])
            return {"imtlg_used": 0.0}

        grads, objectives, _gate_closed = self._drop_inactive_aux(grads, objectives)
        if _gate_closed:
            apply_gradient_vector(self.net, grads[0])
            return {"imtlg_used": 0.0, "gate_closed": 1.0, "aux_active": 0.0}

        g_imtlg = IMTLGOperator().calculate_gradient(grads)
        apply_gradient_vector(self.net, g_imtlg)

        info = self._compute_gradient_diagnostics(grads, objectives, g_combined=g_imtlg)

        # impartiality check: û_i · g_imtlg should be equal for all i
        grads_stack = torch.stack(grads)
        norms_vec   = grads_stack.norm(dim=1, keepdim=True).clamp(min=1e-10)
        units       = grads_stack / norms_vec
        for name, u in zip(objectives, units):
            info[f"imtlg_proj_{name}"] = float(torch.dot(u, g_imtlg).item())

        info["imtlg_used"]            = 1.0
        info["gate_closed"]           = 0.0
        info["aux_active"]            = 1.0
        info["config_num_objectives"] = float(len(objectives))

        return info

    # ─────────────────────────────────────────────────────────────────────────
    # GradNorm
    # ─────────────────────────────────────────────────────────────────────────

    def _step_with_gradnorm(self, loss_tensors: dict) -> dict:
        """
        GradNorm adaptive task weighting (Chen et al., ICML 2018).

        Logging matched to grad_blend: emits the shared gradient diagnostics
        (gnorm_*, gnorm_ratio_*, cos_*__*, angle_deg_*__*, gnorm_combined,
        cos_combined__*) via _compute_gradient_diagnostics, the per-task
        GradNorm weights (gradnorm_weight_*), config_num_objectives, and the
        balancer's own info (prefixed gradnorm_*).

        The applied gradient is sum_i w_i * g_i, identical to backprop through
        L_total = sum_i w_i * L_i with detached w_i. It is built explicitly so
        the same per-objective flat gradients used by ConFIG / PCGrad / IMTL-G
        / grad_blend are available for the diagnostics.
        """
        if self.gradnorm_balancer is None:
            loss_tensors['diffusion_loss'].backward()
            return {"gradnorm_used": 0.0}

        objectives = getattr(self, 'gradnorm_objectives', None)
        if objectives is None:
            loss_tensors['diffusion_loss'].backward()
            return {"gradnorm_used": 0.0}

        objectives = [k for k in objectives if k in loss_tensors]

        if not objectives or objectives[0] != "diffusion_loss":
            loss_tensors['diffusion_loss'].backward()
            return {"gradnorm_used": 0.0}

        if len(objectives) < 2:
            loss_tensors['diffusion_loss'].backward()
            return {"gradnorm_used": 0.0}

        if len(objectives) != self.gradnorm_balancer.num_tasks:
            loss_tensors['diffusion_loss'].backward()
            return {"gradnorm_used": 0.0, "gradnorm_task_mismatch": 1.0}

        # ── REBUTTAL gate guard ───────────────────────────────────────────────
        # Gate closed (w_aux(s) = 0): every aux tensor is w(s)*L = 0 exactly.
        # Skip the balancer entirely, so its L0 (first-batches mean) is only
        # ever measured with the gate open and L_i / L0 never divides by 0.
        if all(float(loss_tensors[k].detach()) == 0.0 for k in objectives[1:]):
            loss_tensors['diffusion_loss'].backward()
            self._last_g_d = None
            return {"gradnorm_used": 0.0, "gate_closed": 1.0, "aux_active": 0.0}

        # gradnorm_use_unweighted: true -> balancer and gradients use the raw
        # aux losses, so the S2 ramp does not distort L_i / L0 (the balancer
        # sets the scale itself, as grad_blend's unit vectors do). Default
        # false = previous behaviour, reproduces the existing S1 runs.
        _gn_unw = get(self.params, 'gradnorm_use_unweighted', False)
        losses = [
            loss_tensors[k + '_unweighted']
            if (_gn_unw and k != 'diffusion_loss' and (k + '_unweighted') in loss_tensors)
            else loss_tensors[k]
            for k in objectives
        ]
        _gn_loss_tensors = dict(zip(objectives, losses))

        # ── Step 1: GradNorm weight update FIRST (keeps graph alive) ─────────
        # balancer.step uses autograd.grad(retain_graph=True) internally, so
        # the graph stays intact for the per-objective backward calls below.
        # shared_params is the full network, matching _step_with_grad_blend so
        # the baseline and grad_blend update task weights on the same params.
        shared_params = list(self.net.parameters())

        _, gradnorm_info, _ = self.gradnorm_balancer.step(
            losses=losses,
            objectives=objectives,
            shared_params=shared_params,
            all_params=None,
        )

        # ── Step 2: Per-objective full-network grads (frees graph) ───────────
        grads, grad_ok = self._compute_per_objective_grads(_gn_loss_tensors, objectives)

        if not grad_ok:
            if not hasattr(self, '_grad_nan_count'):
                self._grad_nan_count = 0
            self._grad_nan_count += 1
            apply_gradient_vector(self.net, grads[0])
            info = {
                "gradnorm_used":  0.0,
                "grad_nan":       1.0,
                "grad_nan_total": float(self._grad_nan_count),
            }
            info.update({f"gradnorm_{k}": v for k, v in gradnorm_info.items()})
            return info

        # ── Step 3: Build GradNorm-weighted combined gradient ────────────────
        w = self.gradnorm_balancer.weights.detach()
        g_combined = torch.zeros_like(grads[0])
        for i in range(len(objectives)):
            g_combined = g_combined + float(w[i]) * grads[i]

        apply_gradient_vector(self.net, g_combined)

        # ── Step 4: Diagnostics matched to grad_blend ────────────────────────
        info = self._compute_gradient_diagnostics(grads, objectives, g_combined=g_combined)
        info["gradnorm_used"]         = 1.0
        info["gate_closed"]           = 0.0
        info["aux_active"]            = 1.0
        info["config_num_objectives"] = float(len(objectives))
        info["grad_nan"]              = 0.0
        info["grad_nan_total"]        = float(getattr(self, '_grad_nan_count', 0))
        for i, name in enumerate(objectives):
            info[f"gradnorm_weight_{name}"] = float(w[i])
        info.update({f"gradnorm_{k}": v for k, v in gradnorm_info.items()})

        return info

    # ============================================================
    # OPTIMIZER STEP (clip + AdamW + EMA + scheduler)  — REBUTTAL
    # ============================================================

    @torch.no_grad()
    def _flat_net(self, which: str) -> torch.Tensor:
        """Flatten self.net params ('data') or grads ('grad'; None -> zeros), in net.parameters() order."""
        out = []
        for p in self.net.parameters():
            t = p.data if which == 'data' else p.grad
            out.append(t.detach().flatten() if t is not None
                       else torch.zeros(p.numel(), device=p.device, dtype=p.dtype))
        return torch.cat(out)

    @torch.no_grad()
    def _adam_direction(self, g_flat: torch.Tensor) -> torch.Tensor:
        """
        AdamW step direction u for gradient g under the CURRENT optimizer state,
        without mutating it:  theta_new = theta*(1 - lr*wd) - lr*u.
        Params with no grad are skipped by AdamW, so u = 0 there.
        """
        grp = self.optimizer.param_groups[0]
        b1, b2 = grp['betas']
        eps    = grp['eps']
        out, i = [], 0
        for p in self.net.parameters():
            n = p.numel()
            if p.grad is None:
                out.append(torch.zeros(n, device=p.device, dtype=p.dtype))
                i += n
                continue
            g  = g_flat[i:i + n].view_as(p)
            i += n
            st = self.optimizer.state.get(p, {})
            t  = int(float(st.get('step', 0))) + 1
            m  = st.get('exp_avg',    torch.zeros_like(p))
            v  = st.get('exp_avg_sq', torch.zeros_like(p))
            m1 = b1 * m + (1.0 - b1) * g
            v1 = b2 * v + (1.0 - b2) * g * g
            u  = (m1 / (1.0 - b1 ** t)) / ((v1 / (1.0 - b2 ** t)).sqrt() + eps)
            out.append(u.flatten())
        return torch.cat(out)

    # ── E2 helpers ────────────────────────────────────────────────────────────
    _E2_AUX_KEYS = ("voxel_energy_loss", "laplacian_loss")

    def _e2_backward_none(self, loss_tensors: dict, total_loss: torch.Tensor):
        """
        mo_method='none' with e2_track: put dL_diff into p.grad (identical to
        total_loss.backward()) and also compute g_a from the aux loss
        (unweighted key preferred, so a zero schedule weight does not zero it).
        Falls back to plain backward if no aux loss is present.
        """
        want    = get(self.params, 'e2_aux_key', None)      # force 'laplacian_loss' / 'voxel_energy_loss'
        keys    = (want,) if want else self._E2_AUX_KEYS
        aux_key = next((k for k in keys if k in loss_tensors), None)
        if aux_key is None:
            total_loss.backward()
            return
        L_a = loss_tensors.get(aux_key + '_unweighted', loss_tensors[aux_key])
        if not (torch.is_tensor(L_a) and L_a.requires_grad):
            total_loss.backward()          # aux has no graph (e.g. constant): no g_a this step
            return

        all_p = list(self.net.parameters())
        req   = [p for p in all_p if p.requires_grad]
        g_d_t = torch.autograd.grad(total_loss, req, retain_graph=True,  allow_unused=True)
        g_a_t = torch.autograd.grad(L_a,        req, retain_graph=False, allow_unused=True)

        gd_map = {id(p): g for p, g in zip(req, g_d_t)}
        ga_map = {id(p): g for p, g in zip(req, g_a_t)}
        vd, va = [], []
        for p in all_p:
            gd, ga = gd_map.get(id(p)), ga_map.get(id(p))
            if gd is not None:                                       # same as backward(): accumulate
                if p.grad is None:
                    p.grad = gd.detach().clone()
                else:
                    p.grad.add_(gd.detach())
            vd.append(gd.detach().flatten() if gd is not None else torch.zeros(p.numel(), device=p.device, dtype=p.dtype))
            va.append(ga.detach().flatten() if ga is not None else torch.zeros(p.numel(), device=p.device, dtype=p.dtype))
        self._last_g_d = torch.cat(vd)
        self._last_g_a = torch.cat(va)

    def _e2_get_layout(self):
        """(top-level module name, start, end) slices of the flat param vector."""
        if self._e2_layout is None:
            owner = {}
            for name, p in self.net.named_parameters():
                owner[id(p)] = name.split('.')[0]
            spans, i = {}, 0
            for p in self.net.parameters():
                n, k = p.numel(), owner.get(id(p), 'other')
                spans.setdefault(k, []).append((i, i + n))
                i += n
            self._e2_layout = spans
        return self._e2_layout

    @torch.no_grad()
    def _e2_vhat(self) -> torch.Tensor:
        """Bias-corrected AdamW second moment, flat, in net.parameters() order (after step)."""
        b2  = self.optimizer.param_groups[0]['betas'][1]
        out = []
        for p in self.net.parameters():
            st = self.optimizer.state.get(p, {})
            v  = st.get('exp_avg_sq', None)
            if v is None:
                out.append(torch.zeros(p.numel(), device=p.device, dtype=p.dtype))
                continue
            t = max(int(float(st.get('step', 1))), 1)
            out.append((v / (1.0 - b2 ** t)).flatten())
        return torch.cat(out)

    @torch.no_grad()
    def _e2_update_ema(self, g_d: torch.Tensor, g_a: torch.Tensor):
        b1 = self.optimizer.param_groups[0]['betas'][0]
        if self._e2_m_d is None:
            self._e2_m_d = torch.zeros_like(g_d)
            self._e2_m_a = torch.zeros_like(g_a)
        self._e2_m_d.mul_(b1).add_(g_d, alpha=1.0 - b1)
        self._e2_m_a.mul_(b1).add_(g_a, alpha=1.0 - b1)

    @torch.no_grad()
    def _e2_metrics(self, g_d, g_a, dth_grad, lr) -> dict:
        """
        h_d, h_a   = g^T dtheta_grad / lr   (>0: applied step raises that loss to first order)
        cos_raw    = cos(g_d, g_a)                minibatch conflict
        cos_filt   = cos(m_d, m_a)                momentum-filtered conflict
        cos_P_*    = <x, P y> / (|x|_P |y|_P)     conflict in Adam's metric, P = 1/(sqrt(vhat)+eps)
        frac_P*_lowv  share of |P^1/2 g|^2 on coords with vhat below its median
                      (eps-dominated coords excluded; their share logged separately)
        """
        eps  = self.optimizer.param_groups[0]['eps']
        vhat = self._e2_vhat()
        sv   = vhat.sqrt()
        P    = 1.0 / (sv + eps)
        epsd = sv < eps                                   # eps-dominated coordinates
        live = ~epsd

        def _cos(a, b):
            return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))

        def _pcos(a, b):
            return float(torch.dot(a, P * b) /
                         (torch.sqrt(torch.dot(a, P * a) * torch.dot(b, P * b)) + 1e-30))

        h_d = float(torch.dot(g_d, dth_grad)) / (lr + 1e-20)
        h_a = float(torch.dot(g_a, dth_grad)) / (lr + 1e-20)

        out = {
            "e2_h_d":          h_d,
            "e2_h_a":          h_a,
            "e2_h_d_pos":      float(h_d > 0),
            "e2_h_a_pos":      float(h_a > 0),
            "e2_cos_step_ga":  _cos(-dth_grad, g_a),
            "e2_cos_raw":      _cos(g_d, g_a),
            "e2_cos_filt":     _cos(self._e2_m_d, self._e2_m_a),
            "e2_cos_P_raw":    _pcos(g_d, g_a),
            "e2_cos_P_filt":   _pcos(self._e2_m_d, self._e2_m_a),
            "e2_norm_ratio_raw":  float(g_a.norm() / (g_d.norm() + 1e-12)),
            "e2_norm_ratio_filt": float(self._e2_m_a.norm() / (self._e2_m_d.norm() + 1e-12)),
            "e2_frac_eps_dominated": float(epsd.float().mean()),
        }

        Pga2, Pgd2 = P * g_a * g_a, P * g_d * g_d
        out["e2_frac_Pga_epsdom"] = float(Pga2[epsd].sum() / (Pga2.sum() + 1e-30))
        out["e2_frac_Pgd_epsdom"] = float(Pgd2[epsd].sum() / (Pgd2.sum() + 1e-30))
        if live.any():
            med  = vhat[live].median()
            low  = live & (vhat < med)
            out["e2_frac_Pga_lowv"] = float(Pga2[low].sum() / (Pga2[live].sum() + 1e-30))
            out["e2_frac_Pgd_lowv"] = float(Pgd2[low].sum() / (Pgd2[live].sum() + 1e-30))
            for mod, spans in self._e2_get_layout().items():
                idx  = torch.cat([torch.arange(s, e, device=vhat.device) for s, e in spans])
                l_m, lw_m = live[idx], low[idx]
                den  = Pga2[idx][l_m].sum()
                out[f"e2_frac_Pga_lowv__{mod}"] = float(Pga2[idx][lw_m].sum() / (den + 1e-30))
        return out

    # ── diag_extra helpers ─────────────────────────────────────────────────────
    def _diag_get_groups(self, device):
        """Per-layer index tensors: 'blocks.3' for numbered blocks, else top-level module."""
        if self._diag_groups is None:
            owner    = {}
            children = dict(self.net.named_children())
            for name, p in self.net.named_parameters():
                parts = name.split('.')
                is_list = isinstance(children.get(parts[0]), nn.ModuleList)
                key = (parts[0] + '.' + parts[1]) if (is_list and len(parts) > 2 and parts[1].isdigit()) else parts[0]
                owner[id(p)] = key
            spans, i = {}, 0
            for p in self.net.parameters():
                n = p.numel()
                spans.setdefault(owner.get(id(p), 'other'), []).append((i, i + n))
                i += n
            self._diag_groups = {k: torch.cat([torch.arange(a, b, device=device) for a, b in v])
                                 for k, v in spans.items()}
        return self._diag_groups

    @torch.no_grad()
    def _diag_mhat(self) -> torch.Tensor:
        """Bias-corrected AdamW first moment (after step), flat, net.parameters() order."""
        b1  = self.optimizer.param_groups[0]['betas'][0]
        out = []
        for p in self.net.parameters():
            st = self.optimizer.state.get(p, {})
            m  = st.get('exp_avg', None)
            if m is None:
                out.append(torch.zeros(p.numel(), device=p.device, dtype=p.dtype))
                continue
            t = max(int(float(st.get('step', 1))), 1)
            out.append((m / (1.0 - b1 ** t)).flatten())
        return torch.cat(out)

    @torch.no_grad()
    def _diag_extra_metrics(self, g_app, dth_grad, lr) -> dict:
        def _cos(a, b):
            return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))
        eps  = self.optimizer.param_groups[0]['eps']
        mhat = self._diag_mhat()
        sv   = self._e2_vhat().sqrt()
        u    = dth_grad / (lr + 1e-20)                    # = -u(g_b)
        out = {
            # 1. momentum vs scaling split of cos(-dtheta, g_b)
            "adam_cos_mhat_gb":   _cos(mhat, g_app),       # momentum: g_b -> m_hat
            "adam_cos_step_mhat": _cos(-dth_grad, mhat),   # scaling:  m_hat -> step
            # independent check: AdamW's gradient step is exactly -lr * P * m_hat
            "adam_cos_step_Pmhat_check": _cos(-dth_grad, mhat / (sv + eps)),   # should be 1
        }
        # 2. per-layer RMS diagnostics
        for k, idx in self._diag_get_groups(g_app.device).items():
            g, uu, s = g_app[idx], u[idx], sv[idx]
            out[f"diag_grad_rms__{k}"]       = float(g.pow(2).mean().sqrt())
            out[f"diag_sqrt_vhat_rms__{k}"]  = float(s.pow(2).mean().sqrt())
            out[f"diag_update_rms_lr__{k}"]  = float(uu.pow(2).mean().sqrt())
            out[f"diag_frac_epsdom__{k}"]    = float((s < eps).float().mean())
        out["diag_eps"] = float(eps)
        return out

    def _optimizer_step(self, loss_scalars: dict) -> float:
        """
        Shared post-gradient step for every mo_method branch:
        clip -> (optional AdamW logging) -> optimizer.step -> EMA -> scheduler.
        Behaviour is identical to the previous inline blocks; only logging is added.

        Logged every step:
            clip_bound       1 if clip_grad_norm_ actually rescaled (epoch mean = fraction)
            clip_total_norm  pre-clip global norm of the applied gradient
        Logged every adam_log_every steps (needs g_diff from this step):
            adam_cos_step_gd       cos(-dtheta_grad, g_diff)  vs  cos_combined__diffusion_loss
            adam_cos_step_grule    cos(-dtheta_grad, g_applied)  (rotation added by Adam)
            adam_cos_u_rule_u_d    cos(u(g_applied), u(g_diff)), same Adam state
            adam_scale_gain_2x     ||u(2 g_applied)|| / ||u(g_applied)||  (1 = scale erased, 2 = linear)
            adam_step_norm_over_lr ||dtheta_grad|| / lr
            adam_step_check        ||dtheta_grad + lr*u(g_applied)|| / ||lr*u||  (~0 if model of AdamW is right)
        dtheta_grad = dtheta + lr*wd*theta_before removes the decoupled weight decay.
        """
        clip = self.params.get("clip_gradients_to", None)
        if clip:
            total_norm = float(nn.utils.clip_grad_norm_(self.net.parameters(), clip))
            loss_scalars["clip_total_norm"] = total_norm
            loss_scalars["clip_bound"]      = float(total_norm > clip)

        every = int(getattr(self, "adam_log_every", 0) or 0)
        g_d   = getattr(self, "_last_g_d", None)
        log_adam = (every > 0 and self.global_step % every == 0 and g_d is not None)

        if log_adam:
            n_total = sum(p.numel() for p in self.net.parameters())
            if g_d.numel() != n_total:
                # flattening mismatch (e.g. params with no grad dropped); skip, never guess
                loss_scalars["adam_log_skipped"] = 1.0
                log_adam = False

        if log_adam:
            def _cos(a, b):
                return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))
            grp   = self.optimizer.param_groups[0]
            lr    = float(grp['lr'])
            wd    = float(grp.get('weight_decay', 0.0))
            g_d   = g_d.to(dtype=torch.get_default_dtype())
            g_app = self._flat_net('grad')
            th0   = self._flat_net('data').clone()
            # AdamW skips params whose grad is None (no update, no decay)
            stepped = torch.cat([torch.full((p.numel(),), float(p.grad is not None),
                                            device=p.device, dtype=th0.dtype)
                                 for p in self.net.parameters()])
            u_app = self._adam_direction(g_app)
            u_d   = self._adam_direction(g_d)
            u_2x  = self._adam_direction(2.0 * g_app)

        # ── E2: EMAs every step; metrics on adam-log steps ──────────────────
        g_a  = getattr(self, "_last_g_a", None)
        e2_on = (self.e2_track and g_d is not None and g_a is not None
                 and g_a.numel() == g_d.numel()
                 and float(g_a.norm()) > 0.0)          # gate closed with weighted aux -> skip
        if e2_on:
            g_d_e2 = g_d.to(dtype=torch.get_default_dtype())
            g_a_e2 = g_a.to(dtype=torch.get_default_dtype())
            self._e2_update_ema(g_d_e2, g_a_e2)
        if self.e2_track:
            loss_scalars["e2_aux_seen"] = float(e2_on)

        self.optimizer.step()

        if log_adam:
            dth_grad = (self._flat_net('data') - th0) + lr * wd * th0 * stepped
            if e2_on:
                loss_scalars.update(self._e2_metrics(g_d_e2, g_a_e2, dth_grad, lr))
            if self.diag_extra:
                loss_scalars.update(self._diag_extra_metrics(g_app, dth_grad, lr))
                # 3. sample-to-sample control: this minibatch vs the previous one
                if self._diag_prev_gd is not None and self._diag_prev_gd.numel() == g_d.numel():
                    loss_scalars["diag_cos_gd_consecutive"] = _cos(g_d, self._diag_prev_gd)
                if e2_on and self._diag_prev_ga is not None and self._diag_prev_ga.numel() == g_a_e2.numel():
                    loss_scalars["diag_cos_ga_consecutive"] = _cos(g_a_e2, self._diag_prev_ga)
            if e2_on and self.step_recorder is not None:
                self.step_recorder.record(
                    step=self.global_step, epoch=self.epoch, lr=lr,
                    g_d=g_d_e2, g_a=g_a_e2,
                    g_b=g_app.to(dtype=g_d_e2.dtype),
                    dth_grad=dth_grad, rule_info=self._last_rule_info)
            loss_scalars.update({
                "adam_log_skipped":       0.0,
                "adam_lr":                lr,     # lr used for this step (read before scheduler.step)
                "adam_cos_step_gd":       _cos(-dth_grad, g_d),
                "adam_cos_step_grule":    _cos(-dth_grad, g_app),
                "adam_cos_u_rule_u_d":    _cos(u_app, u_d),
                "adam_scale_gain_2x":     float(u_2x.norm() / (u_app.norm() + 1e-12)),
                "adam_step_norm_over_lr": float(dth_grad.norm() / (lr + 1e-20)),
                "adam_step_check":        float((dth_grad + lr * u_app).norm()
                                                / (lr * u_app.norm() + 1e-20)),
            })
        # keep this step's raw gradients for the next step's consecutive-batch control
        if self.diag_extra:
            gd_now = getattr(self, "_last_g_d", None)
            ga_now = getattr(self, "_last_g_a", None)
            self._diag_prev_gd = gd_now.detach().to(dtype=torch.get_default_dtype()).clone() if gd_now is not None else None
            self._diag_prev_ga = (ga_now.detach().to(dtype=torch.get_default_dtype()).clone()
                                  if (ga_now is not None and float(ga_now.norm()) > 0.0) else None)
        self._last_g_d = None
        self._last_g_a = None
        self._last_rule_info = None

        if hasattr(self, "update_ema"):
            self.update_ema()

        if getattr(self, "use_scheduler", False) and getattr(self, "scheduler_step_per_batch", True):
            self.scheduler.step()

        return 1.0

    # ============================================================
    # TRAINING LOOP
    # ============================================================

    def train_one_epoch(self):
        """Train for one epoch. batch_loss must return (loss_tensors:dict, loss_scalars:dict)."""
        self.net.train()

        batch_metrics = {}
        skipped  = 0
        n_batches = 0

        mo_method = getattr(self, "mo_method", "weighted_sum")

        for batch_id, x in enumerate(self.train_loader):

            n_batches += 1
            self.global_step += 1
            self.optimizer.zero_grad(set_to_none=True)

            loss_tensors, loss_scalars = self.batch_loss(x)

            loss_scalars = {
                k: (float(v.detach().item()) if hasattr(v, "detach") else float(v))
                for k, v in (loss_scalars or {}).items()
            }

            did_step = 0.0
            mo_info  = {}

            # ==========================================
            # Branch 1: NO MULTI-OBJECTIVE — pure diffusion
            # Gradient conflict diagnostics run here
            # every grad_diag_every optimizer steps.
            # ==========================================
            if mo_method == "none":
                total_loss = loss_tensors['diffusion_loss']
                loss_scalars["total_loss"] = float(total_loss.detach().item())

                if np.isfinite(loss_scalars["total_loss"]):

                    # ── gradient conflict diagnostics ────────────────────────
                    # Fires every grad_diag_every steps (0 disables).
                    # Calls backward(retain_graph=True) per aux loss, then
                    # zeros grads. Graph stays alive for main backward below.
                    if (self.grad_diag_every > 0
                            and self.global_step % self.grad_diag_every == 0):
                        diag = self._compute_conflict_diagnostics_only(loss_tensors)
                        # keys already use '_' not '/' — safe CSV column names
                        loss_scalars.update(diag)
                    # ─────────────────────────────────────────────────────────

                    if self.e2_track:
                        self._e2_backward_none(loss_tensors, total_loss)
                    else:
                        total_loss.backward()

                    did_step = self._optimizer_step(loss_scalars)
                else:
                    skipped += 1
                    print(f"Unstable loss at epoch {self.epoch}, batch {batch_id} (skipping step)")

            # ==========================================
            # Branch 2: Weighted sum
            # ==========================================
            elif mo_method == "weighted_sum":
                total_loss, mo_info = self.combine_losses(loss_tensors)

                mo_info = {
                    k: (float(v.detach().item()) if hasattr(v, "detach") else float(v))
                    for k, v in (mo_info or {}).items()
                }

                total_loss_scalar = float(total_loss.detach().item())
                loss_scalars["total_loss"] = total_loss_scalar
                loss_scalars.update(mo_info)

                if np.isfinite(total_loss_scalar):

                    # ── pre-backward conflict diagnostics ────────────────────
                    # Computes per-loss gradients via retain_graph=True, logs
                    # raw conflict stats, then zeros grads before the combined
                    # backward below. Produces identical grad_diag_* columns
                    # as Branch 1 for direct comparison across runs.
                    if (self.grad_diag_every > 0
                            and self.global_step % self.grad_diag_every == 0):
                        diag = self._compute_conflict_diagnostics_only(loss_tensors)
                        loss_scalars.update(diag)
                    # ────────────────────────────────────────────────────────

                    total_loss.backward()

                    did_step = self._optimizer_step(loss_scalars)
                else:
                    skipped += 1
                    print(f"Unstable loss at epoch {self.epoch}, batch {batch_id} (skipping step)")
            # ==========================================
            # Branch: Uncertainty Weighting (Kendall et al. 2018)
            # ==========================================
            elif mo_method == "uncertainty":
                total_loss, mo_info = self.combine_losses(loss_tensors)

                mo_info = {
                    k: (float(v.detach().item()) if hasattr(v, "detach") else float(v))
                    for k, v in (mo_info or {}).items()
                }

                total_loss_scalar = float(total_loss.detach().item())
                loss_scalars["total_loss"] = total_loss_scalar
                loss_scalars.update(mo_info)

                if np.isfinite(total_loss_scalar):

                    if (self.grad_diag_every > 0
                            and self.global_step % self.grad_diag_every == 0):
                        diag = self._compute_conflict_diagnostics_only(loss_tensors)
                        loss_scalars.update(diag)

                    total_loss.backward()

                    did_step = self._optimizer_step(loss_scalars)
                else:
                    skipped += 1
                    print(f"Unstable loss at epoch {self.epoch}, batch {batch_id} (skipping step)")
            # ==========================================
            # Branch 3: ConFIG
            # ==========================================
            elif mo_method == "config":
                report_total, report_info = self.combine_losses(loss_tensors)
                report_info = {
                    k: (float(v.detach().item()) if hasattr(v, "detach") else float(v))
                    for k, v in (report_info or {}).items()
                }
                loss_scalars["total_loss"] = float(report_total.detach().item())
                loss_scalars.update(report_info)

                if np.isfinite(loss_scalars["total_loss"]):

                    # ── pre-method conflict diagnostics ──────────────────────
                    # Logs raw gradient conflict BEFORE ConFIG transforms the
                    # gradients. config_info below logs the post-method stats
                    # (gnorm_combined, cos_combined__*) separately.
                    if (self.grad_diag_every > 0
                            and self.global_step % self.grad_diag_every == 0):
                        diag = self._compute_conflict_diagnostics_only(loss_tensors)
                        loss_scalars.update(diag)
                    # ────────────────────────────────────────────────────────

                    config_info = self._step_with_config(loss_tensors)

                    did_step = self._optimizer_step(loss_scalars)

                    loss_scalars.update(config_info)
                else:
                    skipped += 1
                    loss_scalars["config_used"] = 0.0
                    print(f"Unstable total_loss at epoch {self.epoch}, batch {batch_id} (skipping step)")

            # ==========================================
            # Branch 4: Gradient Blending
            # ==========================================
            elif mo_method == "grad_blend":
                report_total, report_info = self.combine_losses(loss_tensors)
                report_info = {
                    k: (float(v.detach().item()) if hasattr(v, "detach") else float(v))
                    for k, v in (report_info or {}).items()
                }
                loss_scalars["total_loss"] = float(report_total.detach().item())
                loss_scalars.update(report_info)

                if np.isfinite(loss_scalars["total_loss"]):

                    # ── pre-method conflict diagnostics ──────────────────────
                    # Logs raw gradient conflict BEFORE blending transforms the
                    # gradients. blend_info below logs post-method stats
                    # (gnorm_combined, cos_combined__*, blend_beta) separately.
                    if (self.grad_diag_every > 0
                            and self.global_step % self.grad_diag_every == 0):
                        diag = self._compute_conflict_diagnostics_only(loss_tensors)
                        loss_scalars.update(diag)
                    # ────────────────────────────────────────────────────────

                    blend_info = self._step_with_grad_blend(loss_tensors)

                    did_step = self._optimizer_step(loss_scalars)

                    loss_scalars.update(blend_info)
                else:
                    skipped += 1
                    loss_scalars["blend_used"] = 0.0
                    print(f"Unstable total_loss at epoch {self.epoch}, batch {batch_id} (skipping step)")

            # ==========================================
            # Branch 5: PCGrad
            # ==========================================
            elif mo_method == "pcgrad":
                report_total, report_info = self.combine_losses(loss_tensors)
                report_info = {
                    k: (float(v.detach().item()) if hasattr(v, "detach") else float(v))
                    for k, v in (report_info or {}).items()
                }
                loss_scalars["total_loss"] = float(report_total.detach().item())
                loss_scalars.update(report_info)

                if np.isfinite(loss_scalars["total_loss"]):
                    pcgrad_info = self._step_with_pcgrad(loss_tensors)

                    did_step = self._optimizer_step(loss_scalars)

                    loss_scalars.update(pcgrad_info)
                else:
                    skipped += 1
                    loss_scalars["pcgrad_used"] = 0.0
                    print(f"Unstable total_loss at epoch {self.epoch}, batch {batch_id} (skipping step)")

            # ==========================================
            # Branch 6: IMTL-G
            # ==========================================
            elif mo_method == "imtlg":
                report_total, report_info = self.combine_losses(loss_tensors)
                report_info = {
                    k: (float(v.detach().item()) if hasattr(v, "detach") else float(v))
                    for k, v in (report_info or {}).items()
                }
                loss_scalars["total_loss"] = float(report_total.detach().item())
                loss_scalars.update(report_info)

                if np.isfinite(loss_scalars["total_loss"]):
                    imtlg_info = self._step_with_imtlg(loss_tensors)

                    did_step = self._optimizer_step(loss_scalars)

                    loss_scalars.update(imtlg_info)
                else:
                    skipped += 1
                    loss_scalars["imtlg_used"] = 0.0
                    print(f"Unstable total_loss at epoch {self.epoch}, batch {batch_id} (skipping step)")

            # ==========================================
            # Branch 7: GradNorm
            # ==========================================
            elif mo_method == "gradnorm":
                report_total, report_info = self.combine_losses(loss_tensors)
                report_info = {
                    k: (float(v.detach().item()) if hasattr(v, "detach") else float(v))
                    for k, v in (report_info or {}).items()
                }
                loss_scalars["total_loss"] = float(report_total.detach().item())
                loss_scalars.update(report_info)

                if np.isfinite(loss_scalars["total_loss"]):
                    gradnorm_info = self._step_with_gradnorm(loss_tensors)

                    did_step = self._optimizer_step(loss_scalars)

                    loss_scalars.update(gradnorm_info)
                else:
                    skipped += 1
                    loss_scalars["gradnorm_used"] = 0.0
                    print(f"Unstable total_loss at epoch {self.epoch}, batch {batch_id} (skipping step)")

            # ==========================================
            # Branch 8: Cosine gating (Du et al. 2018) — REBUTTAL
            # ==========================================
            elif mo_method == "cos_gate":
                report_total, report_info = self.combine_losses(loss_tensors)
                report_info = {
                    k: (float(v.detach().item()) if hasattr(v, "detach") else float(v))
                    for k, v in (report_info or {}).items()
                }
                loss_scalars["total_loss"] = float(report_total.detach().item())
                loss_scalars.update(report_info)

                if np.isfinite(loss_scalars["total_loss"]):

                    # same pre-method diagnostics as grad_blend, for direct comparison
                    if (self.grad_diag_every > 0
                            and self.global_step % self.grad_diag_every == 0):
                        diag = self._compute_conflict_diagnostics_only(loss_tensors)
                        loss_scalars.update(diag)

                    cos_gate_info = self._step_with_cos_gate(loss_tensors)

                    did_step = self._optimizer_step(loss_scalars)

                    loss_scalars.update(cos_gate_info)
                else:
                    skipped += 1
                    loss_scalars["cos_gate_used"] = 0.0
                    print(f"Unstable total_loss at epoch {self.epoch}, batch {batch_id} (skipping step)")

            else:
                raise ValueError(f"Unknown mo_method: '{mo_method}'. "
                     f"Valid options: none, weighted_sum, config, grad_blend, pcgrad, imtlg, gradnorm, uncertainty, cos_gate")

            loss_scalars["did_step"] = float(did_step)

            for k, v in loss_scalars.items():
                batch_metrics.setdefault(k, []).append(float(v))

        # Epoch means
        epoch_stats = {
            k: float(np.mean(v)) if len(v) > 0 else float("nan")
            for k, v in batch_metrics.items()
        }
        epoch_stats["num_batches"] = float(n_batches)
        epoch_stats["num_skipped"] = float(skipped)

        # ── REBUTTAL: regime fractions over ACTIVE steps + angle percentiles ──
        # Keys absent for a method are simply skipped.
        _active = np.asarray(batch_metrics.get("aux_active", []), dtype=np.float64)
        _n_active = float(_active.sum()) if _active.size else 0.0
        epoch_stats["aux_active_steps"] = _n_active
        for _k in ("blend_regime_full", "blend_regime_decay", "blend_regime_fallback",
                   "cos_gate_open"):
            _v = np.asarray(batch_metrics.get(_k, []), dtype=np.float64)
            if _v.size and _v.size == _active.size:
                _vv = _v * _active if _k == "cos_gate_open" else _v   # regime flags already gated
                epoch_stats[f"{_k}_frac_active"] = (float(_vv.sum()) / _n_active
                                                    if _n_active > 0 else float("nan"))
        for _k in ("blend_theta_deg", "cos_gate_cos"):
            _v = np.asarray(batch_metrics.get(_k, []), dtype=np.float64)
            if _v.size and _v.size == _active.size and _n_active > 0:
                _v = _v[_active > 0]
                _v = _v[np.isfinite(_v)]
                if _v.size:
                    for _q in (10, 50, 90):
                        epoch_stats[f"{_k}_active_p{_q}"] = float(np.percentile(_v, _q))

        self._append_epoch_metrics(prefix="train", epoch_stats=epoch_stats)

        if getattr(self, "use_scheduler", False) and not getattr(self, "scheduler_step_per_batch", True):
            self.scheduler.step()

        if getattr(self, "log", False):
            for k, v in epoch_stats.items():
                self.logger.add_scalar(f"train/{k}", v, self.epoch)
            if getattr(self, "use_scheduler", False):
                try:
                    self.logger.add_scalar("train/learning_rate", self.scheduler.get_last_lr()[0], self.epoch)
                except Exception:
                    pass

        if hasattr(self, "_print_epoch_summary"):
            self._print_epoch_summary(epoch_stats)

        if getattr(self, "step_recorder", None) is not None:
            self.step_recorder.flush()

        return epoch_stats

    def _append_epoch_metrics(self, prefix: str, epoch_stats: dict):
        """
        Store metrics into numpy arrays with names like:
          train_total_loss_epoch, train_diffusion_loss_epoch, ...

        REBUTTAL FIX (row alignment): save_all_metrics pads short arrays at the
        END, so a key that first appears at epoch e (e.g. diagnostics that only
        exist once the S2/S3 gate opens, or *_active_p* percentiles) used to be
        written into rows 0.. instead of e... Now a new key is front-filled with
        NaN for the epochs already logged, and a key missing this epoch gets NaN,
        so row i is always epoch i. Only keys written by this function are
        padded (val_voxel_cfd_epoch etc. are untouched).
        """
        if not hasattr(self, "_epoch_metric_keys"):
            self._epoch_metric_keys  = {}
            self._epoch_metric_count = {}
        keys   = self._epoch_metric_keys.setdefault(prefix, set())
        n_prev = self._epoch_metric_count.get(prefix, 0)

        for k, v in epoch_stats.items():
            attr = f"{prefix}_{k}_epoch"
            if k not in keys:
                keys.add(k)
                prev = getattr(self, attr, None)
                if not isinstance(prev, np.ndarray) or prev.size != n_prev:
                    setattr(self, attr, np.full(n_prev, np.nan, dtype=np.float64))
            arr = getattr(self, attr)
            setattr(self, attr, np.append(arr, float(v)))

        for k in keys - set(epoch_stats.keys()):
            attr = f"{prefix}_{k}_epoch"
            setattr(self, attr, np.append(getattr(self, attr), np.nan))

        self._epoch_metric_count[prefix] = n_prev + 1

    @torch.inference_mode()
    def validate_one_epoch(self):
        self.net.eval()
        batch_metrics = {}
        n_batches = 0

        for batch_id, x in enumerate(self.val_loader):
            n_batches += 1
            loss_tensors, loss_scalars = self.batch_loss(x)

            loss_scalars = {k: float(v.item() if hasattr(v, "item") else v)
                           for k, v in loss_scalars.items()}

            mo_method = getattr(self, "mo_method", "weighted_sum")

            if mo_method == "none":
                total_loss = loss_tensors['diffusion_loss']
                loss_scalars["total_loss"] = float(total_loss.item())
            else:
                total_loss, mo_info = self.combine_losses(loss_tensors)
                mo_info = {k: float(v.item() if hasattr(v, "item") else v)
                          for k, v in mo_info.items()}
                loss_scalars["total_loss"] = float(total_loss.item())
                loss_scalars.update(mo_info)

            for k, v in loss_scalars.items():
                batch_metrics.setdefault(k, []).append(float(v))

        epoch_stats = {k: np.mean(v) for k, v in batch_metrics.items()}
        epoch_stats["num_batches"] = n_batches

        self._append_epoch_metrics("val", epoch_stats)

        if self.log:
            for k, v in epoch_stats.items():
                self.logger.add_scalar(f"val/{k}", v, self.epoch)

        return epoch_stats

    def save_all_metrics(self):
        """Save all training/validation metrics to CSV."""
        import pandas as pd

        metrics = {}
        for attr_name in self.__dict__:
            if attr_name.endswith('_epoch') and not attr_name.startswith('_'):
                try:
                    arr = getattr(self, attr_name)
                    if isinstance(arr, np.ndarray) and arr.size > 0:
                        metrics[attr_name] = arr.reshape(-1).astype(np.float64)
                except Exception:
                    pass

        if not metrics:
            return

        max_len = max(len(v) for v in metrics.values())
        padded = {
            k: np.concatenate([v, np.full(max_len - len(v), np.nan)])
            if len(v) < max_len else v
            for k, v in metrics.items()
        }

        padded['epoch'] = np.arange(max_len) + int(getattr(self, "_metrics_epoch_offset", 0))

        df = pd.DataFrame(padded)
        train_cols = sorted([c for c in df.columns if c.startswith('train_')])
        val_cols   = sorted([c for c in df.columns if c.startswith('val_')])
        other_cols = sorted([c for c in df.columns if c not in train_cols + val_cols + ['epoch']])
        df = df[['epoch'] + train_cols + val_cols + other_cols]

        csv_path = self.doc.get_file("train_val_metrics.csv")
        df.to_csv(csv_path, index=False)
        print(f"✓ Saved {len(df.columns)-1} metrics to CSV")

    def batch_loss(self, x):
        pass

    def generate_Einc_ds1(self, energy=None, sample_multiplier=1000):
        ret = np.logspace(8, 18, 11, base=2)
        ret = np.tile(ret, 10)
        ret = np.array(
            [*ret, *np.tile(2. ** 19, 5), *np.tile(2. ** 20, 3), *np.tile(2. ** 21, 2), *np.tile(2. ** 22, 1)])
        ret = np.tile(ret, sample_multiplier)
        if energy is not None:
            ret = ret[ret == energy]
        np.random.shuffle(ret)
        return ret

    @torch.inference_mode()
    def sample_trained_model_energy(self, size=10**5, sampling_type='ddim'):
        self.eval()
        energy_model = self.load_other(self.params['energy_model'])
        t_0 = time.time()

        Einc = torch.tensor(
            10**np.random.uniform(3, 6, size=get(self.params, "n_samples", 10**5))
            if self.params['eval_dataset'] in ['2', '3'] else
            self.generate_Einc_ds1(energy=self.single_energy),
            dtype=torch.get_default_dtype(),
            device=self.device
        ).unsqueeze(1)

        dummy, transformed_cond = None, Einc
        print("before starting the loop Einc min and max: ", Einc.min(), Einc.max())
        for fn in self.transforms:
            if hasattr(fn, 'cond_transform'):
                dummy, transformed_cond = fn(dummy, transformed_cond)
                print("Einc min and max: ", transformed_cond.min(), transformed_cond.max())

        batch_size_sample = get(self.params, "batch_size_sample", 10000)
        transformed_cond_loader = DataLoader(
            dataset=transformed_cond, batch_size=batch_size_sample, shuffle=False
        )
        sample = torch.vstack([energy_model.sample_batch(c, sampling_type=sampling_type).cpu()
                               for c in transformed_cond_loader])

        t_1 = time.time()
        sampling_time = t_1 - t_0
        self.params["sample_time"] = sampling_time
        print(f"generate_samples: Finished generating {len(sample)} samples after {sampling_time} s.", flush=True)

        return sample, transformed_cond.cpu()

    @torch.inference_mode()
    def sample_n(self, size=10**5):
        print("Inside sample_n")
        self.eval()

        t_0 = time.time()
        if self.params.get('dataset') == 'lemurs' and self.params.get('model_type') == 'shape':
            sample, transformed_cond = sample_n_lemurs_shape(self)
            sampling_time = time.time() - t_0
            self.params["sample_time"] = sampling_time
            print(f"generate_samples: Finished generating {len(sample)} samples after {sampling_time} s.", flush=True)
            return sample, transformed_cond
        if self.params.get('dataset') == 'lemurs':
            n_gen = get(self.params, "n_samples", 10**5)
            if self.params.get('lemurs_gen_conds', 'data') == 'data':
                # conditions of the reference file, so samples and reference match 1:1
                transformed_cond = LEMURSEnergyDataset(
                    self.params['lemurs_eval_files'], self.transforms, self.device
                ).energy[:n_gen]
            else:
                # vit4hep sample_initial_conds
                raw = sample_lemurs_conditions(
                    n_gen,
                    gen_Einc=self.params.get('gen_Einc', [1.0e3, 1.0e6]),
                    gen_theta=self.params.get('gen_theta', [0.87, 2.27]),
                ).to(self.device)
                dummy, transformed_cond = None, raw
                for fn in self.transforms:
                    if hasattr(fn, 'cond_transform'):
                        dummy, transformed_cond = fn(dummy, transformed_cond)
        else:
            Einc = torch.tensor(
                10**np.random.uniform(3, 6, size=get(self.params, "n_samples", 10**3))
                if self.params['eval_dataset'] in ['2', '3'] else
                self.generate_Einc_ds1(energy=self.single_energy),
                dtype=torch.get_default_dtype(),
                device=self.device
            ).unsqueeze(1)

            dummy, transformed_cond = None, Einc
            for fn in self.transforms:
                if hasattr(fn, 'cond_transform'):
                    dummy, transformed_cond = fn(dummy, transformed_cond)
        # Einc = torch.tensor(
        #     10**np.random.uniform(3, 6, size=get(self.params, "n_samples", 10**3))
        #     if self.params['eval_dataset'] in ['2', '3'] else
        #     self.generate_Einc_ds1(energy=self.single_energy),
        #     dtype=torch.get_default_dtype(),
        #     device=self.device
        # ).unsqueeze(1)

        # dummy, transformed_cond = None, Einc
        # print("creating dummy E_inc!!!!!!!!!")
        # for fn in self.transforms:
        #     if hasattr(fn, 'cond_transform'):
        #         print("fn: ",fn)
        #         dummy, transformed_cond = fn(dummy, transformed_cond)

        batch_size_sample = get(self.params, "batch_size_sample", 100)
        transformed_cond_loader = DataLoader(
            dataset=transformed_cond, batch_size=batch_size_sample, shuffle=False
        )

        if self.params['model_type'] == 'shape':
            energy_model = self.load_other(self.params['energy_model'])

            if self.params.get('sample_us', False):
                print("starting from energy model........")
                t_u0 = time.time()
                u_samples = torch.vstack([
                    energy_model.sample_batch(c) for c in transformed_cond_loader
                ])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_u1 = time.time()
                print(f"[timing] energy model: {len(u_samples)} u samples in "
                      f"{t_u1 - t_u0:.1f} s (load+setup before: {t_u0 - t_0:.1f} s)", flush=True)

                dummy = torch.empty(1, 1)
                for fn in energy_model.transforms[::-1]:
                    if fn.__class__.__name__ == 'StandardizeFromFile':
                        fn.n_features = u_samples.shape[1]
                        u_samples, dummy = fn(u_samples, dummy, rev=True)

                # if self.latent:
                #     dummy = torch.empty(1, 1)
                #     for fn in energy_model.transforms[:0:-1]:
                #         u_samples, dummy = fn(u_samples, dummy, rev=True)
                transformed_cond = torch.cat([transformed_cond, u_samples], dim=1)
                # print("starting from raw.........")
                # transformed_cond_real = CaloChallengeDataset(
                #     self.params.get('eval_hdf5_file'),
                #     self.params.get('particle_type'),
                #     self.params.get('xml_filename'),
                #     transform=self.transforms,
                #     device=self.device,
                #     single_energy=self.single_energy
                # ).energy

                
                # # ── debug: save both conditions and stop ──
                # torch.save(transformed_cond.detach().cpu(),
                #            self.doc.get_file("debug_transformed_cond_sampled.pt"))
                # torch.save(transformed_cond_real.detach().cpu(),
                #            self.doc.get_file("debug_transformed_cond_real.pt"))
                # print(f"[debug] sampled cond: shape={tuple(transformed_cond.shape)}, "
                #       f"min={transformed_cond.min().item():.4f}, max={transformed_cond.max().item():.4f}")
                # print(f"[debug] real cond:    shape={tuple(transformed_cond_real.shape)}, "
                #       f"min={transformed_cond_real.min().item():.4f}, max={transformed_cond_real.max().item():.4f}")
                # raise SystemExit("[debug] Stopped after saving condition tensors.")
                
            else:
                print("generating from real data")
                transformed_cond = CaloChallengeDataset(
                    self.params.get('eval_hdf5_file'),
                    self.params.get('particle_type'),
                    self.params.get('xml_filename'),
                    transform=self.transforms,
                    device=self.device,
                    single_energy=self.single_energy
                ).energy

            transformed_cond_loader = DataLoader(
                dataset=transformed_cond, batch_size=batch_size_sample, shuffle=False
            )

        t_s0 = time.time()
        sample = torch.vstack([self.sample_batch(c).cpu() for c in transformed_cond_loader])
        print(f"[timing] shape model: {len(sample)} showers in {time.time() - t_s0:.1f} s", flush=True)

        t_1 = time.time()
        sampling_time = t_1 - t_0
        self.params["sample_time"] = sampling_time
        print(f"generate_samples: Finished generating {len(sample)} samples after {sampling_time} s.", flush=True)

        return sample, transformed_cond.cpu()

    def reconstruct_n(self):
        print("inside reconstruct_n")
        if not hasattr(self, 'train_loader'):
            self.train_loader, self.val_loader, self.bounds = get_loaders(
                self.params.get('hdf5_file'),
                self.params.get('particle_type'),
                self.params.get('xml_filename'),
                self.params.get('val_frac'),
                self.params.get('batch_size_sample'),
                self.transforms,
                self.params.get('eps', 1.e-10),
                device=self.device,
                shuffle=False,
                width_noise=self.params.get('width_noise', 1.e-6),
                single_energy=self.params.get('single_energy', None)
            )

        recos = []
        energies = []

        self.eval()
        for n, x in enumerate(self.train_loader):
            reco, cond = self.sample_batch(x)
            recos.append(reco)
            energies.append(cond)
        for n, x in enumerate(self.val_loader):
            reco, cond = self.sample_batch(x)
            recos.append(reco)
            energies.append(cond)

        recos    = torch.vstack(recos)
        energies = torch.vstack(energies)
        return recos, energies

    def sample_batch(self, batch):
        pass

    def plot_samples_old(self, sample_path, reference_path, doc):
        samples   = torch.load(sample_path)
        reference = torch.load(reference_path)

        samples[:,1:]   = torch.clip(samples[:,1:],   min=0., max=1.)
        reference[:,1:] = torch.clip(reference[:,1:], min=0., max=1.)

        samples_np   = samples.detach().cpu().numpy()
        reference_np = reference.detach().cpu().numpy()

        print("LBL....", self.params['LBL'])

        plot_ui_dists(samples_np, reference_np, documenter=doc, LBL=self.params['LBL'])
        evaluate.eval_ui_dists(samples_np, reference_np, documenter=doc, params=self.params)

    def plot_samples(self, samples, conditions, name="", energy=None, doc=None):
        print(f"Samples requires_grad {samples.requires_grad}")
        transforms = self.transforms
        if doc is None: doc = self.doc

        if self.params['model_type'] == 'energy':
            if self.params.get('dataset') == 'lemurs':
                reference = LEMURSEnergyDataset(
                    self.params['lemurs_eval_files'], transforms, self.device
                ).layers[:len(samples)]
            else:
                reference = CaloChallengeDataset(
                    self.params.get('eval_hdf5_file'),
                    self.params.get('particle_type'),
                    self.params.get('xml_filename'),
                    transform=transforms,
                    device=self.device,
                    single_energy=self.single_energy
                ).layers
            # reference = CaloChallengeDataset(
            #     self.params.get('eval_hdf5_file'),
            #     self.params.get('particle_type'),
            #     self.params.get('xml_filename'),
            #     transform=transforms,
            #     device=self.device,
            #     single_energy=self.single_energy
            # ).layers

            print("*******  Starting Reverse Transformation *******")
            for fn in transforms[::-1]:
                if fn.__class__.__name__ == 'NormalizeByElayer':
                    break
                print("Sampling information")
                samples, _ = fn(samples, conditions, rev=True)
                print("Geant4 information")
                reference, _ = fn(reference, conditions, rev=True)
            torch.save(samples, doc.get_file("samples.pt"))
            torch.save(reference, doc.get_file("reference.pt"))

            samples[:,1:]   = torch.clip(samples[:,1:],   min=0., max=1.)
            reference[:,1:] = torch.clip(reference[:,1:], min=0., max=1.)

            print("LBL....", self.params['LBL'])
            plot_ui_dists(
                samples.detach().cpu().numpy(),
                reference.detach().cpu().numpy(),
                documenter=doc,
                LBL=self.params['LBL']
            )
            print("before passing to the evaluate: ", samples.requires_grad, reference.requires_grad)
            evaluate.eval_ui_dists(
                samples.detach().cpu().numpy(),
                reference.detach().cpu().numpy(),
                documenter=doc,
                params=self.params,
            )
        else:
            if self.latent:
                self.save_sample(samples, conditions, name=name+'_latent', doc=doc)

            print("\n" + "="*80)
            print("Transform Tracking")
            print("="*80)
            print(f"{'Step':<5} {'Transform':<30} {'Shape':<20} {'Min':<12} {'Max':<12}")
            print("-"*80)

            print(f"{'Init':<5} {'Model Output':<30} {str(samples.shape):<20} {samples.min().item():<12.6f} {samples.max().item():<12.6f}")
            torch.save(samples.cpu(), self.doc.get_file('debug_samples_0_initial.pt'))

            for i, fn in enumerate(transforms[::-1]):
                samples, conditions = fn(samples, conditions, rev=True)

            print("="*80 + "\n")

            samples    = samples.detach().cpu().numpy()
            conditions = conditions.detach().cpu().numpy()

            self.save_sample(samples, conditions, name=name, doc=doc)

            evaluate.run_from_py(samples, conditions, doc, self.params, name=name)

    def plot_saved_samples(self, name="", energy=None, doc=None):
        if doc is None: doc = self.doc
        mode = self.params.get('eval_mode', 'all')
        script_args = (
            f"-i {doc.basedir}/ "
            f"-r {self.params['eval_hdf5_file']} -m {mode} --cut {self.params['eval_cut']} "
            f"-d {self.params['eval_dataset']} --output_dir {doc.basedir}/final/ --save_mem"
        ) + (f" --energy {energy}" if energy is not None else '')
        evaluate.main(script_args.split())

    def save_sample(self, sample, energies, name="", doc=None):
        if doc is None: doc = self.doc
        save_file = h5py.File(doc.get_file(f'samples_{name}.hdf5'), 'w')
        save_file.create_dataset('incident_energies', data=energies)
        save_file.create_dataset('showers', data=sample)
        save_file.close()

    def save(self, epoch=""):
        save_dict = {
            "opt":       self.optimizer.state_dict(),
            "net":       self.net.state_dict(),
            "epoch":       self.epoch,
            "scheduler":   self.scheduler.state_dict(),
            "global_step": self.global_step,
        }
        if getattr(self, "_e2_m_d", None) is not None:
            save_dict["_e2_m_d"] = self._e2_m_d
            save_dict["_e2_m_a"] = self._e2_m_a
        if self.gradnorm_balancer is not None:
            save_dict["gradnorm_log_w"]   = self.gradnorm_balancer.log_w.data
            save_dict["gradnorm_L0"]      = self.gradnorm_balancer.L0
            save_dict["gradnorm_w_optim"] = self.gradnorm_balancer.w_optim.state_dict()

        if hasattr(self, 'ema_model') and self.ema_model is not None:
            save_dict["ema_net"] = self.ema_model.state_dict()

        torch.save(save_dict, self.doc.get_file(f"model{epoch}.pt"))

    def load(self, epoch=""):
        epoch=""
        name = self.doc.get_file(f"model{epoch}.pt")
        state_dicts = torch.load(name, map_location=self.device, weights_only=False)
        self.net.load_state_dict(state_dicts["net"])

        if "losses" in state_dicts:
            self.train_losses_epoch = state_dicts.get("losses", {})
        if "epoch" in state_dicts:
            self.epoch = state_dicts.get("epoch", 0)

        if "gradnorm_log_w" in state_dicts and self.gradnorm_balancer is not None:
            self.gradnorm_balancer.log_w.data = state_dicts["gradnorm_log_w"]
            self.gradnorm_balancer.L0         = state_dicts["gradnorm_L0"]
            self.gradnorm_balancer.w_optim.load_state_dict(state_dicts["gradnorm_w_optim"])

        self.net.to(self.device)

        if "ema_net" in state_dicts and hasattr(self, 'ema_model') and self.ema_model is not None:
            self.ema_model.load_state_dict(state_dicts["ema_net"])

    def resume(self, path):
        """Full training resume: net, AdamW state, scheduler, EMA, GradNorm, global_step.
        Returns the next epoch index to train. load() is left unchanged for sampling jobs."""
        sd = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(sd["net"])
        self.net.to(self.device)
        self.optimizer.load_state_dict(sd["opt"])
        self.scheduler.load_state_dict(sd["scheduler"])
        if "ema_net" in sd and getattr(self, "ema_model", None) is not None:
            self.ema_model.load_state_dict(sd["ema_net"])
        if "gradnorm_log_w" in sd and self.gradnorm_balancer is not None:
            self.gradnorm_balancer.log_w.data = sd["gradnorm_log_w"]
            self.gradnorm_balancer.L0         = sd["gradnorm_L0"]
            self.gradnorm_balancer.w_optim.load_state_dict(sd["gradnorm_w_optim"])
        next_epoch = int(sd["epoch"]) + 1
        self.global_step = int(sd.get("global_step", next_epoch * self.n_trainbatches))
        for k in ("_e2_m_d", "_e2_m_a"):          # present only in checkpoints saved after this fix
            if k in sd and sd[k] is not None:
                setattr(self, k, sd[k].to(self.device))
        print(f"[resume] {path}: next_epoch={next_epoch}, global_step={self.global_step}, "
              f"lr={self.optimizer.param_groups[0]['lr']:.6e}", flush=True)
        return next_epoch

    def load_other(self, model_dir):
        with open(os.path.join(model_dir, 'params.yaml')) as f:
            params_old = yaml.load(f, Loader=yaml.FullLoader)

        model_class = params_old['model']
        if model_class == 'TBD':
            Model = self.__class__
        elif model_class == 'TransfusionAR':
            from Models import TransfusionAR
            Model = TransfusionAR
        elif model_class == 'AE':
            from Models import AE
            Model = AE
        elif model_class == 'TransfusionDDPM':
            from Models import TransfusionDDPM
            Model = TransfusionDDPM
        elif model_class == 'TBD_DIFF':
            from Models import TBD_DIFF
            Model = TBD_DIFF
        else:
            raise ValueError(f"Unknown model_class: '{model_class}'")

        doc_trained = Documenter(None, existing_run=model_dir, read_only=True)
        other = Model(params_old, self.device, doc_trained)
        state_dicts = torch.load(
            os.path.join(model_dir, 'model.pt'), map_location=self.device, weights_only=False
        )
        other.net.load_state_dict(state_dicts["net"])

        other.eval()
        for p in other.parameters():
            p.requires_grad = False

        return other