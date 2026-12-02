"""
LEMURS shape-network data path for LANTERN.

Puts the vit4hep shape preprocessing (github.com/luigifvr/vit4hep @ e8b12ed,
configs/lemurs/lemurs.yaml) behind LANTERN's transform signature
fn(x, c, rev=False) -> (x, c), and adds the LEMURS loader, the sampling entry point
for ModelBase.sample_n, the energy-net bridge, and a converter that writes LEMURS
files in CaloChallenge dataset-2 format for LANTERN's evaluation code.

Put this file in LANTERN's src/ folder, next to transforms.py and lemurs_energy.py.

Chain (vit4hep order, same math):
    LEMURSNormalizeByElayer -> LEMURSCutValues(1e-7) -> LEMURSExclusiveLogitTransform(1e-6, rescale)
    -> LEMURSGlobalStandardizeFromFile (ONE scalar mean/std over voxels and u) -> LEMURSPreprocessConds

What the network sees:
    x (target)    : (B, 1, 45, 16, 9)  standardized logit of per-layer-normalized voxels
                                        axes (channel, layer, phi, radial), as LEMURSCFM._batch_loss
    c (condition) : (B, 53)            [E, u_0..u_44, theta, phi, label(5)]
                                        c[:, 0]     E      min-max over scale_E (linear)
                                        c[:, 1:46]  u      logit, then the SAME scalar as the voxels
                                        c[:, 46]    theta  min-max over scale_theta
                                        c[:, 47]    phi    min-max over scale_phi
                                        c[:, 48:53] one-hot detector label, DETECTOR_ORDER

Departures from vit4hep, all stated on purpose:
    1. Condition ORDER is LANTERN's ([E, u, ...]; tbd_Diff reads c[:,0] and c[:,1:46]).
       vit4hep uses [u, E, theta, phi, label]. The values are identical; only the order differs.
    2. The scalar mean/std are fitted, as in vit4hep, on the FIRST training file only, but in
       float64 chunks (vit4hep: one float32 pass over the whole file). Agreement ~1e-6 relative.
       Files are named lemurs_shape_means.npy / lemurs_shape_stds.npy (not means.npy / stds.npy)
       so a per-voxel means.npy from a ds2 run can never be loaded by mistake.
    3. Reverse: u_0 is clamped at 0 (vit4hep leaves it unclamped), and the reverse runs in float64
       by default (vit4hep: float32). Both only change numerics, not the model. Both switchable.
    4. A single-detector (specialist) run still carries the 5-dim one-hot, constant for its
       detector, so the condition stays 53-dim and the checkpoint stays compatible with a joint run.

Differences from LANTERN's ds2 shape chain (so ds2 and LEMURS numbers are not like-for-like):
    ds2: per-voxel mean/std on the voxels (StandardizeFromFile, 6480 values), u only logit-ed,
         E log-scaled, ScaleTotalEnergy(0.35), condition [E, u] = 46.
    here: one scalar for voxels and u, u standardized with it, E linear, no u_0 scaling, 53.
"""
import os
import argparse

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from lemurs_energy import logit, sample_lemurs_conditions

# Label order = insertion order of vit4hep's training_file_dict (lemurs.yaml). Never change it.
DETECTOR_ORDER = ["Par04SiW", "Par04SciPb", "ODD", "FCCeeCLD", "FCCeeALLEGRO"]
N_RAD, N_PHI, N_LAYERS = 9, 16, 45
N_VOX = N_RAD * N_PHI * N_LAYERS            # 6480
COND_DIM = 1 + N_LAYERS + 2 + len(DETECTOR_ORDER)   # 53
RAW_COND_KEYS = ["incident_energy", "incident_theta", "incident_phi"]


def detector_label(detector):
    if detector not in DETECTOR_ORDER:
        raise ValueError(f"detector '{detector}' not in {DETECTOR_ORDER}")
    lab = torch.zeros(len(DETECTOR_ORDER))
    lab[DETECTOR_ORDER.index(detector)] = 1.0
    return lab


# ---------------------------------------------------------------------------
# File reading
# ---------------------------------------------------------------------------
def count_showers(path):
    with h5py.File(path, "r") as f:
        return len(f["events"]) if "events" in f else len(f["incident_energy"])


def read_lemurs_raw(path, start, stop):
    """Showers (n, 9, 16, 45) float32 MeV and raw conditions (n, 3) [E MeV, theta, phi]."""
    with h5py.File(path, "r") as f:
        if "events" in f:
            ev = f["events"][start:stop]
            get = lambda k: ev[k]
        else:
            get = lambda k: f[k][start:stop]
        s = np.asarray(get("showers"), dtype=np.float32)
        c = np.concatenate(
            [np.asarray(get(k), dtype=np.float32).reshape(-1, 1) for k in RAW_COND_KEYS], axis=1)
    dims = list(s.shape[1:])
    if sorted(dims) != sorted([N_RAD, N_PHI, N_LAYERS]):
        raise ValueError(f"{path}: unexpected shower shape {tuple(s.shape)}")
    if dims != [N_RAD, N_PHI, N_LAYERS]:
        s = np.transpose(s, [0, dims.index(N_RAD) + 1, dims.index(N_PHI) + 1, dims.index(N_LAYERS) + 1])
    return torch.from_numpy(np.ascontiguousarray(s)), torch.from_numpy(c)


def _chunks(n, chunk):
    for i in range(0, n, chunk):
        yield i, min(i + chunk, n)


# ---------------------------------------------------------------------------
# vit4hep math, written as functions on tensors (experiments/lemurs/transforms.py)
# ---------------------------------------------------------------------------
def normalize_by_elayer(showers, e_inc, eps=1.0e-10):
    """LEMURSNormalizeByElayer forward. showers (B, 9, 16, 45) -> normalized showers, u (B, 45)."""
    B, H, W, L = showers.shape
    layer_Es = showers.sum(dim=(1, 2))
    showers = showers / (layer_Es.view(B, 1, 1, L) + eps)
    u_0 = layer_Es.sum(dim=1, keepdim=True) / (e_inc + eps)
    remaining_E = torch.cumsum(layer_Es.flip(dims=[1]), dim=1).flip(dims=[1])
    us_rest = layer_Es[:, :-1] / (remaining_E[:, :-1] + eps)
    return showers, torch.cat([u_0, us_rest], dim=1)


def u_to_layer_energies(u, e_inc, clamp_u0=True):
    """Closed-form inverse of the nested ratios (LEMURSNormalizeByElayer reverse)."""
    u = u.clone()
    u[:, 1:] = torch.clamp(u[:, 1:], min=0.0, max=1.0)
    if clamp_u0:
        u[:, 0] = torch.clamp(u[:, 0], min=0.0)
    remaining = e_inc.flatten() * u[:, 0]
    out = []
    for i in range(u.shape[1] - 1):
        layer_E = remaining * u[:, i + 1]
        out.append(layer_E)
        remaining = remaining - layer_E
    out.append(remaining)
    return torch.stack(out, dim=1)


def denormalize_by_elayer(showers, u, e_inc, eps=1.0e-10, clamp_u0=True):
    """LEMURSNormalizeByElayer reverse. showers (B, 9, 16, 45) normalized -> MeV."""
    B, H, W, L = showers.shape
    layer_Es = u_to_layer_energies(u, e_inc, clamp_u0=clamp_u0)
    showers = showers / (showers.sum(dim=(1, 2), keepdim=True) + eps)
    return showers * layer_Es.view(B, 1, 1, L)


# ---------------------------------------------------------------------------
# Scalar standardization (LEMURSGlobalStandardizeFromFile)
# ---------------------------------------------------------------------------
class ScalarStandardizer:
    """
    One mean and one std for voxels and u together, fitted on the logit values that are
    strictly inside (logit(1e-6), -logit(1e-6)), exactly vit4hep's mask:
        eps = torch.logit(torch.tensor(1e-6)); mask = (x > eps) & (x < -eps)
    Fitting accumulates float64 sums over chunks; std is the unbiased estimate (torch default).
    """
    MEAN_FILE = "lemurs_shape_means.npy"
    STD_FILE = "lemurs_shape_stds.npy"

    def __init__(self, model_dir, delta=1.0e-6):
        self.model_dir = model_dir
        self.mean_path = os.path.join(model_dir, self.MEAN_FILE)
        self.std_path = os.path.join(model_dir, self.STD_FILE)
        self.eps = torch.logit(torch.tensor(delta, dtype=torch.float32)).item()   # -13.8155
        self._reset_sums()
        try:
            m, s = np.load(self.mean_path), np.load(self.std_path)
            if m.size != 1 or s.size != 1:
                raise ValueError(f"{self.mean_path} holds {m.size} values; the shape chain needs one "
                                 f"scalar. Wrong run folder?")
            self.mean, self.std = float(m.reshape(())), float(s.reshape(()))
            self.written = True
            print(f"[LEMURSShapeChain] loaded existing scalar stats from {model_dir}: "
                  f"mean {self.mean:.6f}, std {self.std:.6f}  (delete the two files to refit)")
        except FileNotFoundError:
            self.mean, self.std = None, None
            self.written = False

    def _reset_sums(self):
        self._n, self._s1, self._s2 = 0, 0.0, 0.0

    def accumulate(self, *tensors):
        for t in tensors:
            x = t.detach().flatten()
            x = x[(x > self.eps) & (x < -self.eps)].double()
            self._n += int(x.numel())
            self._s1 += float(x.sum())
            self._s2 += float((x * x).sum())

    def finalize(self, write=True):
        if self._n < 2:
            raise RuntimeError("ScalarStandardizer: fewer than 2 entries inside the logit range")
        mean = self._s1 / self._n
        var = (self._s2 - self._n * mean * mean) / (self._n - 1)
        self.mean, self.std = float(np.float32(mean)), float(np.float32(np.sqrt(var)))
        self.written = True
        n = self._n
        self._reset_sums()
        if write:
            os.makedirs(self.model_dir, exist_ok=True)
            np.save(self.mean_path, np.array(self.mean, dtype=np.float32))
            np.save(self.std_path, np.array(self.std, dtype=np.float32))
        print(f"[LEMURSShapeChain] fitted scalar stats on {n:,} entries: "
              f"mean {self.mean:.6f}, std {self.std:.6f} -> {self.model_dir}")

    def _check(self):
        if not self.written:
            raise RuntimeError("LEMURSShapeChain: scalar stats not fitted. get_loaders_lemurs_shape fits "
                               "them on the first training file; call chain.fit_stats(path) otherwise.")

    def forward(self, x):
        self._check()
        return (x - self.mean) / self.std

    def reverse(self, x):
        self._check()
        return x * self.std + self.mean


# ---------------------------------------------------------------------------
# LANTERN transform
# ---------------------------------------------------------------------------
class LEMURSShapeChain:
    """
    Forward (rev=False)
        x: raw showers (N, 9, 16, 45) MeV
        c: raw conditions (N, 3) [E_inc MeV, theta rad, phi rad]
        returns x (N, 1, 45, 16, 9) float32, c (N, 53) float32
    Reverse (rev=True)
        x: network output (N, 1, 45, 16, 9)
        c: preprocessed conditions (N, 53)
        returns showers (N, 6480) MeV float32 in CaloChallenge dataset-2 order
                (layer, phi, radial) flattened, radial fastest, and E_inc (N, 1) MeV.
                theta and phi of the last reverse call are kept in self.last_angles.
    """

    def __init__(self, model_dir, detector="Par04SiW", delta=1.0e-6, cut=1.0e-7, eps=1.0e-10,
                 scale_E=(1.0e3, 1.0e6), scale_theta=(0.87, 2.27), scale_phi=(-3.1416, 3.1416),
                 clamp_u0=True, reverse_float64=True):
        self.model_dir = model_dir
        self.detector = detector
        self.label = detector_label(detector)
        self.delta = float(delta)
        self.cut = float(cut)
        self.eps = float(eps)
        self.scale_E = [float(v) for v in scale_E]
        self.scale_theta = [float(v) for v in scale_theta]
        self.scale_phi = [float(v) for v in scale_phi]
        self.clamp_u0 = bool(clamp_u0)
        self.reverse_float64 = bool(reverse_float64)
        self.standardizer = ScalarStandardizer(model_dir, delta=self.delta)
        self.last_angles = None

    @property
    def written(self):
        return self.standardizer.written

    # ---- pieces --------------------------------------------------------------
    @staticmethod
    def _minmax(v, lo_hi, rev=False):
        lo, hi = lo_hi
        return v * (hi - lo) + lo if rev else (v - lo) / (hi - lo)

    def _logit_space(self, x, c):
        """Steps 1-3: normalize by layer, (cut: no-op forward), logit. Returns logit voxels, logit u."""
        x = x.to(torch.float32)
        c = c.to(device=x.device, dtype=torch.float32)
        showers, u = normalize_by_elayer(x, c[:, 0:1], eps=self.eps)
        return logit(showers, alpha=self.delta), logit(u, alpha=self.delta)

    def u_forward(self, u_ratio):
        """u in ratio space (N, 45) -> the shape condition's u block: logit, then the scalar."""
        return self.standardizer.forward(logit(u_ratio.to(torch.float32), alpha=self.delta))

    def assemble_condition(self, raw_conds, u_std):
        """raw_conds (N, 3) physical, u_std (N, 45) already scalar-standardized -> (N, 53)."""
        raw_conds = raw_conds.to(device=u_std.device, dtype=torch.float32)
        e = self._minmax(raw_conds[:, 0:1], self.scale_E)
        th = self._minmax(raw_conds[:, 1:2], self.scale_theta)
        ph = self._minmax(raw_conds[:, 2:3], self.scale_phi)
        lab = self.label.to(u_std.device).expand(len(u_std), -1)
        return torch.cat([e, u_std.to(torch.float32), th, ph, lab], dim=1)

    # ---- stats ---------------------------------------------------------------
    def fit_stats(self, path, max_showers=None, chunk=10_000, device="cpu"):
        """Fit the scalar on one file, the way vit4hep fits on the first training file."""
        n = count_showers(path)
        if max_showers is not None:
            n = min(n, int(max_showers))
        self.standardizer._reset_sums()
        for i, j in _chunks(n, chunk):
            x, c = read_lemurs_raw(path, i, j)
            xl, ul = self._logit_space(x.to(device), c.to(device))
            self.standardizer.accumulate(xl, ul)
        self.standardizer.finalize(write=True)

    # ---- forward / reverse ---------------------------------------------------
    def forward(self, x, c):
        if x.ndim != 4 or tuple(x.shape[1:]) != (N_RAD, N_PHI, N_LAYERS):
            raise ValueError(f"LEMURSShapeChain forward expects showers (N, 9, 16, 45), got {tuple(x.shape)}")
        if c.ndim != 2 or c.shape[1] != 3:
            raise ValueError(f"LEMURSShapeChain forward expects raw conditions (N, 3), got {tuple(c.shape)}")
        xl, ul = self._logit_space(x, c)
        xs = self.standardizer.forward(xl)
        us = self.standardizer.forward(ul)
        x_out = xs.permute(0, 3, 2, 1).unsqueeze(1).contiguous()          # (N, 1, 45, 16, 9)
        return x_out, self.assemble_condition(c, us)

    def reverse(self, x, c):
        if x.ndim == 5:
            x = x.squeeze(1)
        if x.ndim != 4 or tuple(x.shape[1:]) != (N_LAYERS, N_PHI, N_RAD):
            raise ValueError(f"LEMURSShapeChain reverse expects (N, 1, 45, 16, 9), got {tuple(x.shape)}")
        if c.ndim != 2 or c.shape[1] != COND_DIM:
            raise ValueError(f"LEMURSShapeChain reverse expects conditions (N, {COND_DIM}), got {tuple(c.shape)}")
        dt = torch.float64 if self.reverse_float64 else torch.float32
        x = x.to(dt)
        c = c.to(device=x.device, dtype=dt)
        showers = x.permute(0, 3, 2, 1)                                    # (N, 9, 16, 45)
        e_inc = self._minmax(c[:, 0:1], self.scale_E, rev=True)
        theta = self._minmax(c[:, 46:47], self.scale_theta, rev=True)
        phi = self._minmax(c[:, 47:48], self.scale_phi, rev=True)
        u = self.standardizer.reverse(c[:, 1:46])
        showers = self.standardizer.reverse(showers)
        showers = logit(showers, alpha=self.delta, inv=True)
        u = logit(u, alpha=self.delta, inv=True)
        if self.cut:
            showers = torch.where(showers <= self.cut, torch.zeros_like(showers), showers)
        showers = denormalize_by_elayer(showers, u, e_inc, eps=self.eps, clamp_u0=self.clamp_u0)
        flat = showers.permute(0, 3, 2, 1).reshape(len(showers), N_VOX)    # ds2 order
        self.last_angles = torch.cat([theta, phi], dim=1).to(torch.float32)
        return flat.to(torch.float32), e_inc.to(torch.float32)

    def __call__(self, x, c, rev=False):
        return self.reverse(x, c) if rev else self.forward(x, c)


def find_transform(transforms, cls_name):
    found = [fn for fn in (transforms or []) if fn.__class__.__name__ == cls_name]
    if len(found) != 1:
        raise ValueError(f"expected exactly one {cls_name} in the transforms, found {len(found)}")
    return found[0]


# ---------------------------------------------------------------------------
# Dataset and loaders
# ---------------------------------------------------------------------------
class LEMURSShapeDataset(Dataset):
    """
    Whole files preprocessed once and held in memory, as CaloChallengeDataset does for ds2.
    Chunked, so peak host memory is one chunk of raw showers plus the output tensors.
        .x         (N, 1, 45, 16, 9)  target
        .cond      (N, 53)            condition
        .raw_conds (N, 3)             [E MeV, theta, phi], always on CPU
    """

    def __init__(self, files, chain, device="cpu", max_showers_per_file=None,
                 max_total_showers=None, chunk=10_000):
        sizes = []
        for p in files:
            n = count_showers(p)
            if max_showers_per_file is not None:
                n = min(n, int(max_showers_per_file))
            sizes.append(n)
        if max_total_showers is not None:
            left, capped = int(max_total_showers), []
            for n in sizes:
                capped.append(min(n, left))
                left -= capped[-1]
            sizes = capped
        N = sum(sizes)
        if N == 0:
            raise ValueError(f"LEMURSShapeDataset: no showers selected from {files}")
        self.x = torch.empty((N, 1, N_LAYERS, N_PHI, N_RAD), dtype=torch.float32, device=device)
        self.cond = torch.empty((N, COND_DIM), dtype=torch.float32, device=device)
        self.raw_conds = torch.empty((N, 3), dtype=torch.float32)
        k = 0
        for p, n in zip(files, sizes):
            for i, j in _chunks(n, chunk):
                xs, cs = read_lemurs_raw(p, i, j)
                xo, co = chain(xs.to(device), cs.to(device))
                self.x[k:k + len(xo)] = xo
                self.cond[k:k + len(co)] = co
                self.raw_conds[k:k + len(cs)] = cs
                k += len(xo)
        if not (torch.isfinite(self.x).all() and torch.isfinite(self.cond).all()):
            raise RuntimeError("LEMURSShapeDataset: non-finite values after preprocessing")
        print(f"LEMURS shape dataset: {len(files)} file(s), {N:,} showers, target {tuple(self.x.shape)}, "
              f"cond {tuple(self.cond.shape)}, device {device}, "
              f"{(self.x.numel() + self.cond.numel()) * 4 / 1e9:.2f} GB")

    def __len__(self):
        return len(self.cond)

    def __getitem__(self, idx):
        return self.x[idx], self.cond[idx]


def _to_device_collate(device):
    from torch.utils.data import default_collate

    def collate(batch):
        x, c = default_collate(batch)
        return [x.to(device, non_blocking=True), c.to(device, non_blocking=True)]
    return collate


def get_loaders_lemurs_shape(train_files, val_files, batch_size, transforms, device="cpu",
                             shuffle=True, max_showers_per_file=None, data_device=None,
                             max_inmemory_gb=16.0):
    """
    Same return contract as get_loaders / get_loaders_lemurs: (train_loader, val_loader, bounds=None).
    Batches are [x (B, 1, 45, 16, 9), c (B, 53)] on `device`.
    data_device: where the preprocessed tensors live. None -> same as `device` (what the ds2 path does).
                 'cpu' -> kept on the host and moved per batch.
    """
    chain = find_transform(transforms, "LEMURSShapeChain")
    data_device = device if data_device is None else data_device

    n_total = 0
    for p in list(train_files) + list(val_files):
        n = count_showers(p)
        n_total += n if max_showers_per_file is None else min(n, int(max_showers_per_file))
    need_gb = n_total * (N_VOX + COND_DIM) * 4 / 1e9
    print(f"[LEMURS shape] {n_total:,} showers in train+val -> {need_gb:.1f} GB preprocessed")
    if need_gb > max_inmemory_gb:
        raise MemoryError(
            f"LEMURS shape data needs {need_gb:.1f} GB in memory, above lemurs_max_inmemory_gb="
            f"{max_inmemory_gb}. Use fewer files or lemurs_max_showers_per_file. A streaming loader for "
            f"parts 1-9 is not written yet.")

    if not chain.written:
        # vit4hep: fitted on the first file of training_file_dict, before any batch is drawn
        chain.fit_stats(train_files[0], max_showers=max_showers_per_file, device=data_device)

    train = LEMURSShapeDataset(train_files, chain, data_device, max_showers_per_file)
    val = LEMURSShapeDataset(val_files, chain, data_device, max_showers_per_file)
    collate = None if str(data_device) == str(device) else _to_device_collate(device)
    return (DataLoader(train, batch_size=batch_size, shuffle=shuffle, collate_fn=collate),
            DataLoader(val, batch_size=batch_size, shuffle=False, collate_fn=collate),
            None)


# ---------------------------------------------------------------------------
# Sampling (called from ModelBase.sample_n)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def conditions_from_energy_model(chain, energy_model, raw_conds, device, batch_size):
    """
    The bridge. Energy net samples u in its own per-dim standardized space; this returns the shape
    condition (N, 53) built from those u.
      1. raw (E, theta, phi) -> the ENERGY chain's own scaling (so its scale_E is always respected)
      2. energy_model.sample_batch -> standardized logit u
      3. energy chain reverse -> u in ratio space
      4. shape chain: logit, scalar standardize, assemble with (E, theta, phi, label)
    """
    e_chain = find_transform(energy_model.transforms, "LEMURSEnergyChain")
    raw_conds = raw_conds.to(device=device, dtype=torch.float32)
    _, c_energy = e_chain(None, raw_conds.clone())
    u_std = torch.cat([energy_model.sample_batch(cb).reshape(len(cb), -1)
                       for cb in DataLoader(c_energy, batch_size=batch_size, shuffle=False)])
    if u_std.shape[1] != N_LAYERS:
        raise ValueError(f"energy model returned {u_std.shape[1]} values per shower, expected {N_LAYERS}")
    u_ratio, _ = e_chain(u_std, None, rev=True)
    if torch.isnan(u_ratio).any():
        raise RuntimeError("energy-model u contain NaN after its reverse chain; check its stds_u.npy")
    # u is a ratio in [0, 1]. An energy-net overshoot saturates the sigmoid and comes back as
    # (1 - a)/(1 - 2a) = 1 + 1e-6; the shape chain's logit of that is +inf. Clamp first.
    # (NormalizeByElayer reverse clips u_1..u_44 to [0, 1] anyway, so no information is lost.)
    u_ratio = u_ratio.clamp(0.0, 1.0)
    cond = chain.assemble_condition(raw_conds, chain.u_forward(u_ratio))
    if not torch.isfinite(cond).all():
        raise RuntimeError("shape condition built from the energy model is not finite")
    return cond


@torch.inference_mode()
def sample_n_lemurs_shape(model):
    """
    Returns (samples (N, 1, 45, 16, 9) on CPU, conditions (N, 53) on CPU), like ModelBase.sample_n.
    Config keys:
      n_samples            number of showers
      lemurs_gen_conds     'data'    (E, theta, phi) from lemurs_eval_files, first n_samples showers
                           'uniform' vit4hep sample_initial_conds; needs sample_us: True
      sample_us            False: truth u from lemurs_eval_files (what vit4hep's published numbers use)
                           True : u from the energy model in `energy_model` (the bridge)
      batch_size_sample
    """
    params = model.params
    chain = find_transform(model.transforms, "LEMURSShapeChain")
    n_gen = int(params.get("n_samples", 10_000))
    mode = params.get("lemurs_gen_conds", "data")
    sample_us = bool(params.get("sample_us", False))
    bs = int(params.get("batch_size_sample", 1000))

    if mode == "data":
        ds = LEMURSShapeDataset(params["lemurs_eval_files"], chain, device="cpu", max_total_showers=n_gen)
        cond, raw = ds.cond, ds.raw_conds
        del ds
    elif mode == "uniform":
        if not sample_us:
            raise ValueError("lemurs_gen_conds: uniform has no truth u; set sample_us: True")
        raw = sample_lemurs_conditions(n_gen, gen_Einc=params.get("gen_Einc", [1.0e3, 1.0e6]),
                                       gen_theta=params.get("gen_theta", [0.87, 2.27]))
        cond = None
    else:
        raise ValueError(f"lemurs_gen_conds must be 'data' or 'uniform', got '{mode}'")

    if sample_us:
        print(f"[LEMURS shape] sampling u from the energy model in {params['energy_model']}")
        energy_model = model.load_other(params["energy_model"])
        cond = conditions_from_energy_model(chain, energy_model, raw, model.device, bs).cpu()
        del energy_model
    else:
        print(f"[LEMURS shape] truth u from {params['lemurs_eval_files']}")

    print(f"[LEMURS shape] generating {len(cond):,} showers, batch {bs}")
    samples = torch.vstack([model.sample_batch(cb.to(model.device)).cpu()
                            for cb in DataLoader(cond, batch_size=bs, shuffle=False)])
    return samples, cond.cpu()


# ---------------------------------------------------------------------------
# CaloChallenge-format reference file for LANTERN's evaluation (eval_hdf5_file)
# ---------------------------------------------------------------------------
def convert_lemurs_to_calochallenge(src, dst, max_showers=None, chunk=10_000):
    """
    Writes incident_energies (N, 1) and showers (N, 6480) in dataset-2 order
    (layer, phi, radial; radial fastest) - the same order LEMURSShapeChain.reverse returns -
    plus incident_theta / incident_phi (N, 1) as extra datasets.
    """
    n = count_showers(src)
    if max_showers is not None:
        n = min(n, int(max_showers))
    with h5py.File(dst, "w") as f:
        d_s = f.create_dataset("showers", (n, N_VOX), dtype="f4", compression="gzip",
                               chunks=(min(1000, n), N_VOX))
        d_e = f.create_dataset("incident_energies", (n, 1), dtype="f4")
        d_t = f.create_dataset("incident_theta", (n, 1), dtype="f4")
        d_p = f.create_dataset("incident_phi", (n, 1), dtype="f4")
        for i, j in _chunks(n, chunk):
            s, c = read_lemurs_raw(src, i, j)
            d_s[i:j] = s.permute(0, 3, 2, 1).reshape(j - i, N_VOX).numpy()
            d_e[i:j] = c[:, 0:1].numpy()
            d_t[i:j] = c[:, 1:2].numpy()
            d_p[i:j] = c[:, 2:3].numpy()
    print(f"wrote {n:,} showers to {dst} (CaloChallenge ds2 layout)")


# ---------------------------------------------------------------------------
# Command line: pre-flight check and conversion
# ---------------------------------------------------------------------------
def selfcheck(path, n=10_000, detector="Par04SiW"):
    """Fit the scalar on n showers of `path`, run forward and reverse, print the numbers that matter."""
    import tempfile
    tmp = tempfile.mkdtemp(prefix="lemurs_shape_check_")
    chain = LEMURSShapeChain(tmp, detector=detector)
    chain.fit_stats(path, max_showers=n)
    raw_x, raw_c = read_lemurs_raw(path, 0, min(n, count_showers(path)))
    x, c = chain(raw_x, raw_c)
    rec, e = chain(x, c, rev=True)
    orig = raw_x.permute(0, 3, 2, 1).reshape(len(raw_x), N_VOX)
    big = orig > 0.015
    rel = ((rec - orig).abs()[big] / orig[big]).max().item()
    tot = ((rec.sum(1) - orig.sum(1)).abs() / orig.sum(1).clamp(min=1e-9)).max().item()
    print(f"target {tuple(x.shape)}  cond {tuple(c.shape)}  finite {bool(torch.isfinite(x).all() and torch.isfinite(c).all())}")
    print(f"target mean {x.mean():.4f}, std {x.std():.4f};  cond E range [{c[:,0].min():.3f}, {c[:,0].max():.3f}]")
    print(f"label {c[0, 48:].tolist()}  ({detector})")
    print(f"round trip: voxels above 15 keV max rel err {rel:.2e}; total energy max rel err {tot:.2e}")
    print(f"E_inc recovered max rel err {((e - raw_c[:, 0:1]).abs() / raw_c[:, 0:1]).max():.2e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LEMURS shape preprocessing tools")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("check", help="fit stats on N showers and round-trip them")
    p1.add_argument("path"); p1.add_argument("--n", type=int, default=10_000)
    p1.add_argument("--detector", default="Par04SiW", choices=DETECTOR_ORDER)
    p2 = sub.add_parser("convert", help="write a CaloChallenge-format reference file")
    p2.add_argument("src"); p2.add_argument("dst"); p2.add_argument("--max", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "check":
        selfcheck(a.path, a.n, a.detector)
    else:
        convert_lemurs_to_calochallenge(a.src, a.dst, a.max)
