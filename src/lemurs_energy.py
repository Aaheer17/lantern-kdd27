"""
LEMURS energy-network data path for LANTERN.

Puts the vit4hep energy preprocessing (github.com/luigifvr/vit4hep @ e8b12ed,
configs/lemurs/lemurs_energy_<DET>.yaml) behind LANTERN's transform signature
fn(x, c, rev=False) -> (x, c), and adds a LEMURS loader that returns
(u, cond) batches the way get_loaders does for CaloChallenge.

Put this file in LANTERN's src/ folder, next to transforms.py.

Chain (identical to vit4hep, applied in this order):
    LEMURSNormalizeByElayer -> LEMURSExclusiveLogitTransform(1e-6, rescale)
    -> LEMURSStandardizeUsFromFile(n_us=45) -> LEMURSPreprocessConds

Shapes seen by the network:
    x (target)    : (B, 45, 1)   standardized logit(u)
    c (condition) : (B, 3)       [E, theta, phi], each min-max scaled to [0, 1]
"""
import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# vit4hep code (github.com/luigifvr/vit4hep @ e8b12ed)
#   logit                          : experiments/calo_utils/transform_utils.py, unchanged
#   LEMURSStandardizeUsFromFile    : experiments/lemurs/transforms.py, unchanged
#   LEMURSExclusiveLogitTransform  : experiments/lemurs/transforms.py, unchanged
#   LEMURSPreprocessConds          : same math; the two loops are merged into one,
#                                    min/max renamed lo/hi
#   LEMURSNormalizeByElayer        : forward pass unchanged; reverse branch removed
#                                    (see u_to_layer_energies)
# Docstrings shortened or removed.
# ---------------------------------------------------------------------------
def logit(array, alpha=1.0e-6, inv=False):
    if inv:
        z = torch.sigmoid(array)
        z = (z - alpha) / (1 - 2 * alpha)
    else:
        z = array * (1 - 2 * alpha) + alpha
        z = torch.logit(z)
    return z


class LEMURSStandardizeUsFromFile:
    def __init__(self, n_us, model_dir):
        self.model_dir = model_dir
        self.mean_us_path = os.path.join(model_dir, "means_u.npy")
        self.std_us_path = os.path.join(model_dir, "stds_u.npy")
        self.dtype = torch.get_default_dtype()
        self.n_us = n_us
        self.u_transform = True
        try:
            self.mean_u = torch.from_numpy(np.load(self.mean_us_path)).to(self.dtype)
            self.std_u = torch.from_numpy(np.load(self.std_us_path)).to(self.dtype)
            self.written = True
        except FileNotFoundError:
            self.written = False

    def write(self):
        np.save(self.mean_us_path, self.mean_u.detach().cpu().numpy())
        np.save(self.std_us_path, self.std_u.detach().cpu().numpy())

    def __call__(self, data_dict, rev=False, rank=0):
        us = data_dict["extra_dims"]
        if rev:
            trafo_us = us * self.std_u.to(us.device) + self.mean_u.to(us.device)
        else:
            if not self.written:
                self.mean_u = us.mean(0)
                self.std_u = us.std(0)
                if rank == 0:
                    self.write()
                self.written = True
            trafo_us = (us - self.mean_u.to(us.device)) / self.std_u.to(us.device)
        data_dict["extra_dims"] = trafo_us
        return data_dict


class LEMURSPreprocessConds:
    def __init__(self, scale_E=[1e3, 1e6], scale_theta=[0.87, 2.27], scale_phi=[-3.1416, 3.1416]):
        self.cond_transform = True
        self.keys = ["incident_energy", "incident_theta", "incident_phi"]
        self.rescaling = [scale_E, scale_theta, scale_phi]

    def __call__(self, data_dict, rev=False, rank=0):
        for n, key in enumerate(self.keys):
            lo, hi = self.rescaling[n]
            if rev:
                data_dict[key] = data_dict[key] * (hi - lo) + lo
            else:
                data_dict[key] = (data_dict[key] - lo) / (hi - lo)
        return data_dict


class LEMURSExclusiveLogitTransform:
    def __init__(self, delta, rescale=False):
        self.delta = delta
        self.rescale = rescale
        self.u_transform = True
        self.keys = ["showers", "extra_dims"]

    def __call__(self, data_dict, rev=False, rank=0):
        for key in self.keys:
            if rev:
                if self.rescale:
                    data_dict[key] = logit(data_dict[key], alpha=self.delta, inv=True)
                else:
                    data_dict[key] = torch.special.expit(data_dict[key])
            else:
                if self.rescale:
                    data_dict[key] = logit(data_dict[key], alpha=self.delta)
                else:
                    data_dict[key] = torch.logit(data_dict[key], eps=self.delta)
        return data_dict


class LEMURSNormalizeByElayer:
    """Forward pass only (the energy net never needs the voxel-level reverse)."""

    def __init__(self, cut=0.0, eps=1.0e-10):
        self.eps = eps
        self.cut = cut

    def __call__(self, data_dict, rev=False, rank=0):
        if rev:
            raise NotImplementedError("use u_to_layer_energies() for the energy net")
        shower = data_dict["showers"]
        B, H, W, L = shower.shape
        layer_Es = shower.sum(dim=(1, 2))
        shower /= layer_Es.view(B, 1, 1, L) + self.eps
        u_0 = layer_Es.sum(dim=1, keepdim=True) / (data_dict["incident_energy"] + self.eps)
        remaining_E = torch.cumsum(layer_Es.flip(dims=[1]), dim=1).flip(dims=[1])
        us_rest = layer_Es[:, :-1] / (remaining_E[:, :-1] + self.eps)
        data_dict["extra_dims"] = torch.cat([u_0, us_rest], dim=1)
        data_dict["showers"] = shower
        return data_dict


def u_to_layer_energies(u, e_inc):
    """Closed-form inverse of LEMURSNormalizeByElayer (vit4hep lines 216-244)."""
    u = u.clone()
    u[:, 1:] = u[:, 1:].clamp(0.0, 1.0)
    remaining = e_inc.flatten() * u[:, 0]
    out = []
    for k in range(u.shape[1] - 1):
        e = remaining * u[:, k + 1]
        out.append(e)
        remaining = remaining - e
    out.append(remaining)
    return torch.stack(out, dim=1)


# ---------------------------------------------------------------------------
# LANTERN adapter: one transform with signature fn(x, c, rev) -> (x, c)
# ---------------------------------------------------------------------------
COND_KEYS = ["incident_energy", "incident_theta", "incident_phi"]


class LEMURSEnergyChain:
    """
    Forward
        x: layer energies (N, 45) or showers (N, 9, 16, 45), MeV. None = conditions only.
        c: (N, 3) raw [E_inc MeV, theta, phi]
        returns (N, 45, 1) standardized logit(u), (N, 3) scaled conditions
    Reverse (rev=True)
        x: (N, 45) or (N, 45, 1) network output. None = conditions only.
        c: (N, 3) scaled conditions, or None
        returns u (N, 45) in ratio space (u_0 unclipped, as vit4hep), physical conditions
    """

    def __init__(self, model_dir, n_us=45, delta=1.0e-6,
                 scale_E=(1.0e3, 1.0e6), scale_theta=(0.87, 2.27), scale_phi=(-3.1416, 3.1416)):
        self.n_us = n_us
        self.cond_transform = True  # ModelBase.sample_n uses this flag for generated conditions
        self.normalize = LEMURSNormalizeByElayer()
        self.logit = LEMURSExclusiveLogitTransform(delta=delta, rescale=True)
        self.logit.keys = ["extra_dims"]  # voxels are not a target of the energy net
        self.standardize = LEMURSStandardizeUsFromFile(n_us=n_us, model_dir=model_dir)
        self.conds = LEMURSPreprocessConds(list(scale_E), list(scale_theta), list(scale_phi))

    @staticmethod
    def _split(c):
        return {k: c[:, i:i + 1].clone() for i, k in enumerate(COND_KEYS)}

    @staticmethod
    def _join(d):
        return torch.cat([d[k] for k in COND_KEYS], dim=1)

    def __call__(self, x, c, rev=False):
        d = self._split(c) if c is not None else {}
        if rev:
            if c is not None:
                d = self.conds(d, rev=True)
            if x is None:
                return None, self._join(d)
            d["extra_dims"] = x.reshape(len(x), self.n_us).clone()
            d = self.standardize(d, rev=True)
            d = self.logit(d, rev=True)
            return d["extra_dims"], (self._join(d) if c is not None else None)

        if x is None:
            return None, self._join(self.conds(d))
        showers = x if x.ndim == 4 else x.reshape(len(x), 1, 1, self.n_us)
        d["showers"] = showers.clone()
        d = self.normalize(d)
        d.pop("showers")
        d = self.logit(d)
        d = self.standardize(d)
        d = self.conds(d)
        return d["extra_dims"].unsqueeze(-1), self._join(d)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------
def read_lemurs_layers(path, max_showers=None, chunk=10_000):
    """Return layer energies (N, 45) and raw conditions (N, 3) as float32 tensors.
    Sums voxels chunk by chunk, so a 100k file never sits in memory at 6480 floats per shower."""
    with h5py.File(path, "r") as f:
        compound = "events" in f
        n = len(f["events"]) if compound else len(f["incident_energy"])
        if max_showers is not None:
            n = min(n, max_showers)
        layers, conds = [], []
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            if compound:
                ev = f["events"][i:j]
                get = lambda k: ev[k]
            else:
                get = lambda k: f[k][i:j]
            s = np.asarray(get("showers"))
            dims = list(s.shape[1:])
            layer_axis = dims.index(45) + 1
            other = tuple(a for a in (1, 2, 3) if a != layer_axis)
            layers.append(s.astype(np.float64).sum(axis=other).astype(np.float32))
            conds.append(np.concatenate(
                [np.asarray(get(k), dtype=np.float32).reshape(-1, 1) for k in COND_KEYS], axis=1))
    return torch.from_numpy(np.concatenate(layers)), torch.from_numpy(np.concatenate(conds))


def fit_lemurs_stats(transforms, path):
    """vit4hep fits means_u/stds_u on the FIRST training file only. Do the same."""
    x, c = read_lemurs_layers(path)
    for fn in transforms:
        x, c = fn(x, c)


class LEMURSEnergyDataset(Dataset):
    """Same attributes as CaloChallengeDataset: .layers is the target, .energy the condition."""

    def __init__(self, files, transform=None, device="cpu", max_showers_per_file=None):
        xs, cs = zip(*[read_lemurs_layers(p, max_showers_per_file) for p in files])
        self.raw_conds = torch.cat(cs)
        x, c = torch.cat(xs), self.raw_conds.clone()
        if transform:
            for fn in transform:
                x, c = fn(x, c)
        self.layers = x.to(device)
        self.energy = c.to(device)
        print(f"LEMURS dataset: {len(files)} file(s), target {tuple(self.layers.shape)}, "
              f"cond {tuple(self.energy.shape)}")

    def __len__(self):
        return len(self.energy)

    def __getitem__(self, idx):
        return self.layers[idx], self.energy[idx]


def get_loaders_lemurs(train_files, val_files, batch_size, transforms,
                       device="cpu", shuffle=True, max_showers_per_file=None):
    fit_lemurs_stats(transforms, train_files[0])
    train = LEMURSEnergyDataset(train_files, transforms, device, max_showers_per_file)
    val = LEMURSEnergyDataset(val_files, transforms, device, max_showers_per_file)
    return (DataLoader(train, batch_size=batch_size, shuffle=shuffle),
            DataLoader(val, batch_size=batch_size, shuffle=False),
            None)


def sample_lemurs_conditions(n, gen_Einc=(1.0e3, 1.0e6), gen_theta=(0.87, 2.27), gen_phi=None):
    """vit4hep sample_initial_conds: E uniform (linear), cos(theta) uniform, phi uniform. Order [E, theta, phi]."""
    E = np.random.uniform(gen_Einc[0], gen_Einc[1], size=n)
    phi = np.random.uniform(-np.pi, np.pi, size=n) if gen_phi is None else np.full(n, gen_phi)
    cos_t = np.random.uniform(np.cos(gen_theta[0]), np.cos(gen_theta[1]), size=n)
    c = np.stack([E, np.arccos(cos_t), phi], axis=1)
    return torch.tensor(c, dtype=torch.get_default_dtype())
