"""Tempered DESI DR1 ShapeFit posterior, sampled as a realistic num_tracers prior.

The target is the box prior times the tempered DR1 ShapeFit likelihood::

    p(theta) ∝ pi_box(theta) * L_SF(theta) ** (1 / T)

over a ``models.yaml["shapefit"]`` cosmo_model (the omega basis: omega_cdm, omega_b, h,
ln10A_s, n_s, and w0, wa in the extended models). ``pi_box`` is the prior_args YAML's
uniform and Gaussian priors and its ``omega_m_domain`` cut. ``L_SF`` is the Gaussian
likelihood of DESI 2024 V's ShapeFit-alone compressed fits (Appendix A): per tracer
(D_V/r_d, D_H/D_M, f sigma_s8, m) at DESI's z_eff, the six tracers independent.

The theory is tracer_forecast_emulator's ``shapefit.dr1_likelihood.theory``: the
ShapeFit mean labels' own extractor (CLASS linear P(k), peakaverage de-wiggling), read at
DESI's z_eff. It costs one CLASS run per cosmology, seconds rather than the microseconds
the ensemble sampler needs, so the chain runs on a surrogate of it: an MLP fit here
(``fit``) to exact evaluations that tracer_forecast_emulator computes on design points
drawn here (``design``). The surrogate is checked twice: on held-out exact evaluations,
in units of the data's sigma, and by importance-reweighting the finished chain with exact
evaluations (``reweight``), whose effective sample size says whether the surrogate moved
the tempered posterior.

Workflow, per cosmo_model and T (``$P = $SCRATCH/bedcosmo/num_tracers/priors/dr1_tempered_shapefit``;
``tfe evaluate`` is ``python -m tracer_forecast_emulator.shapefit.dr1_likelihood evaluate``
in tracer_forecast_emulator's environment)::

    python -m bedcosmo.num_tracers.shapefit_prior design --cosmo-model base \\
        --prior-args prior_args_shapefit.yaml --n 600 --out $P/base_design0.npz
    tfe evaluate --in $P/base_design0.npz --out $P/base_theory0.npz --workers 12
    python -m bedcosmo.num_tracers.shapefit_prior fit $P/base_theory0.npz \\
        --out $P/base_surrogate.pt
    python -m bedcosmo.num_tracers.prior --analysis shapefit --cosmo-model base \\
        --temperature 16 --prior-args prior_args_shapefit.yaml \\
        --surrogate $P/base_surrogate.pt --out $P/base_T16.npz
    # refine: design points from the chain, evaluate, refit on every theory file, rerun
    python -m bedcosmo.num_tracers.shapefit_prior design --from-samples $P/base_T16.npz \\
        --n 1500 --out $P/base_design1.npz
    ...
    python -m bedcosmo.num_tracers.shapefit_prior design --from-samples $P/base_T16.npz \\
        --n 1000 --inflate 1 --out $P/base_check.npz
    tfe evaluate --in $P/base_check.npz --out $P/base_check_theory.npz --workers 12
    python -m bedcosmo.num_tracers.shapefit_prior reweight $P/base_T16.npz \\
        $P/base_check_theory.npz
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from bedcosmo.cosmology import matter_outweighs_de_above
from bedcosmo.util import get_experiment_config_path

# Fixed neutrino density of the DESI fiducial (one massive 0.06 eV neutrino), as in
# tracer_forecast_emulator bao/core.py _OMEGA_NU_FID and NumTracers._OMEGA_NU_FID.
OMEGA_NU_FID = 0.06 / 93.14

# DESI's DR1 ShapeFit-alone MAP (tracer_forecast_emulator shapefit/desi_reference.py
# DR1_BESTFIT), where walkers start, and the start's spread.
REFERENCE = {
    "omega_cdm": 0.12215781,
    "omega_b": 0.021975539,
    "h": 0.69875343,
    "ln10A_s": 3.0282331,
    "n_s": 0.97266507,
    "w0": -1.0,
    "wa": 0.0,
}
REFERENCE_SCALE = {
    "omega_cdm": 0.003,
    "omega_b": 0.0003,
    "h": 0.01,
    "ln10A_s": 0.05,
    "n_s": 0.02,
    "w0": 0.05,
    "wa": 0.1,
}


def omega_m(omega_cdm, omega_b, h):
    return (omega_cdm + omega_b + OMEGA_NU_FID) / h**2


class ShapeFitBox:
    """pi_box of a prior_args YAML over one shapefit cosmo_model: uniform bounds, Gaussian
    log-densities, the omega_m_domain and matter_de_equality cuts and any linear sum constraint."""

    def __init__(self, cosmo_model, prior_args_path="prior_args_shapefit.yaml", device="cpu"):
        self.cosmo_model = cosmo_model
        self.device = device
        self.prior_args_path = Path(get_experiment_config_path("num_tracers", prior_args_path))
        with open(get_experiment_config_path("num_tracers", "models.yaml")) as f:
            model = yaml.safe_load(f)["shapefit"][cosmo_model]
        with open(self.prior_args_path) as f:
            prior_args = yaml.safe_load(f)
        self.param_names = list(model["parameters"])
        low, high, loc, scale = [], [], [], []
        for name in self.param_names:
            d = prior_args["parameters"][name]["distribution"]
            if d["type"] == "uniform":
                low.append(float(d["lower"]))
                high.append(float(d["upper"]))
                loc.append(math.nan)
                scale.append(math.nan)
            elif d["type"] == "gaussian":
                low.append(-math.inf)
                high.append(math.inf)
                loc.append(float(d["loc"]))
                scale.append(float(d["scale"]))
            else:
                raise ValueError(f"{name}: unsupported prior type {d['type']!r}")
        kw = dict(dtype=torch.float64, device=device)
        self.low, self.high = torch.tensor(low, **kw), torch.tensor(high, **kw)
        self.loc, self.scale = torch.tensor(loc, **kw), torch.tensor(scale, **kw)
        self.gaussian = ~torch.isnan(self.loc)
        constraints = prior_args.get("constraints", {})
        self.constraints = {c: constraints[c] for c in model.get("constraints", [])}
        self.constraints.update(
            {c: constraints[c] for c in model.get("optional_constraints", []) if c in constraints})

    def in_support(self, theta):
        inside = ((theta > self.low) & (theta < self.high)).all(-1)
        for name, c in self.constraints.items():
            if name == "omega_m_domain":
                total = omega_m(*(theta[:, self.param_names.index(p)] for p in ("omega_cdm", "omega_b", "h")))
                lower_ok = total >= c["bounds"]["lower"]
                upper_ok = total <= c["bounds"]["upper"]
                inside &= lower_ok & upper_ok
                continue
            if name == "matter_de_equality":
                wc, wb, h, w0, wa = (theta[:, self.param_names.index(p)] for p in c["affected_parameters"])
                inside &= matter_outweighs_de_above(c["bounds"]["upper"], omega_m(wc, wb, h), w0, wa)
                continue
            total = sum(theta[:, self.param_names.index(p)] for p in c["affected_parameters"])
            if "lower" in c["bounds"]:
                inside &= total > c["bounds"]["lower"]
            if "upper" in c["bounds"]:
                inside &= total < c["bounds"]["upper"]
        return inside

    def log_density(self, theta):
        """Unnormalized log pi_box: the Gaussian terms; -inf outside the support."""
        z = (theta[:, self.gaussian] - self.loc[self.gaussian]) / self.scale[self.gaussian]
        out = -0.5 * (z**2).sum(-1)
        return torch.where(self.in_support(theta), out, torch.full_like(out, -math.inf))


class Surrogate(nn.Module):
    """MLP from a cosmology (D,) to the 24 DR1 ShapeFit observables, in the data's sigma
    units about the data mean. Inputs are standardized by the design's mean and spread."""

    def __init__(self, dim_in, dim_out, width=256, depth=4):
        super().__init__()
        layers, d = [], dim_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, dim_out))
        self.net = nn.Sequential(*layers)
        for name in ("x_mean", "x_std", "data_mean", "data_sigma"):
            self.register_buffer(name, torch.zeros(dim_out if name.startswith("data") else dim_in, dtype=torch.float64))

    def forward(self, theta):
        """theory (N, 24) at theta (N, D), float64 in, float64 out."""
        x = ((theta - self.x_mean) / self.x_std).to(self.net[0].weight.dtype)
        return self.data_mean + self.data_sigma * self.net(x).to(torch.float64)


def load_surrogate(path, device="cpu"):
    blob = torch.load(path, map_location=device, weights_only=False)
    meta = blob["meta"]
    model = Surrogate(len(meta["param_names"]), len(meta["data_mean"]), **meta["arch"])
    model.load_state_dict(blob["state_dict"])
    return model.to(device).eval(), meta


class TemperedDR1ShapeFitPosterior:
    """Log-density of pi_box * L_SF^(1/T) over one shapefit cosmo_model's parameters,
    with the theory from a ``fit`` surrogate."""

    def __init__(self, cosmo_model, temperature, prior_args_path, surrogate_path, device="cpu"):
        if temperature < 1:
            raise ValueError(f"temperature must be >= 1, got {temperature}")
        self.cosmo_model = cosmo_model
        self.temperature = float(temperature)
        self.device = device
        self.box = ShapeFitBox(cosmo_model, prior_args_path, device)
        self.prior_args_path = self.box.prior_args_path
        self.param_names = self.box.param_names
        self.surrogate_path = Path(surrogate_path).expanduser()
        self.surrogate, self.surrogate_meta = load_surrogate(self.surrogate_path, device)
        if self.surrogate_meta["param_names"] != self.param_names:
            raise ValueError(
                f"surrogate takes {self.surrogate_meta['param_names']}; "
                f"cosmo_model {cosmo_model} varies {self.param_names}"
            )
        kw = dict(dtype=torch.float64, device=device)
        self.data = torch.tensor(self.surrogate_meta["data_mean"], **kw)
        self.precision = torch.linalg.inv(torch.tensor(self.surrogate_meta["data_cov"], **kw))

    def in_support(self, theta):
        return self.box.in_support(theta)

    def log_likelihood(self, theta):
        with torch.no_grad():
            r = self.data - self.surrogate(theta)
        return -0.5 * torch.einsum("ni,ij,nj->n", r, self.precision, r)

    def log_prob(self, theta):
        out = self.box.log_density(theta)
        inside = torch.isfinite(out)
        out[inside] = out[inside] + self.log_likelihood(theta[inside]) / self.temperature
        return out


def exact_log_likelihood(theory, data_mean, data_cov):
    r = np.asarray(theory) - np.asarray(data_mean)
    return -0.5 * np.einsum("ni,ij,nj->n", r, np.linalg.inv(data_cov), r)


# ---------------------------------------------------------------------------
# design: cosmologies for tracer_forecast_emulator to evaluate
# ---------------------------------------------------------------------------
def design(box, n, seed=0, from_samples=None, inflate=1.5, uniform_fraction=0.0):
    """(n, D) cosmologies inside ``box``'s support.

    Without ``from_samples``: a uniform draw over the uniform parameters' box and
    the Gaussian ones' prior, inside the support -- the first, crude round. With it:
    chain rows widened about the chain mean by ``inflate`` (a random chain row plus
    (inflate - 1) times the offset of another), so the surrogate is trained a little past
    where the chain goes, plus a ``uniform_fraction`` of first-round draws.
    """
    rng = np.random.default_rng(seed)
    low, high = box.low.cpu().numpy(), box.high.cpu().numpy()
    loc, scale = box.loc.cpu().numpy(), box.scale.cpu().numpy()
    gauss = box.gaussian.cpu().numpy()

    def broad(m):
        x = rng.uniform(np.where(gauss, 0, low), np.where(gauss, 1, high), size=(m, len(low)))
        x[:, gauss] = loc[gauss] + scale[gauss] * rng.uniform(-4, 4, size=(m, gauss.sum()))
        return x

    def narrow(m):
        a = from_samples[rng.integers(len(from_samples), size=m)]
        b = from_samples[rng.integers(len(from_samples), size=m)]
        mu = from_samples.mean(0)
        u = rng.uniform(0.0, inflate - 1.0, size=(m, 1))
        return a + u * (b - mu) * np.sign(rng.uniform(-1, 1, size=(m, 1)))

    out, have = [], 0
    while have < n:
        m = 4 * (n - have)
        if from_samples is None:
            x = broad(m)
        else:
            n_broad = rng.binomial(m, uniform_fraction)
            x = np.concatenate([narrow(m - n_broad), broad(n_broad)])
        x = x[box.in_support(torch.as_tensor(x, dtype=torch.float64)).numpy()]
        out.append(x)
        have += len(x)
    return np.concatenate(out)[:n]


# ---------------------------------------------------------------------------
# fit: the surrogate
# ---------------------------------------------------------------------------
def _load_theory(paths):
    thetas, theory, names, data_mean, data_cov = [], [], None, None, None
    for p in paths:
        with np.load(p, allow_pickle=False) as f:
            pn = [str(s) for s in f["param_names"]]
            if names is not None and pn != names:
                raise ValueError(f"{p}: columns {pn}, expected {names}")
            names = pn
            if data_mean is not None and not np.array_equal(f["data_mean"], data_mean):
                raise ValueError(f"{p}: a different data vector")
            data_mean, data_cov = np.asarray(f["data_mean"]), np.asarray(f["data_cov"])
            ok = np.isfinite(f["theory"]).all(1)
            thetas.append(f["thetas"][ok])
            theory.append(f["theory"][ok])
    return names, np.concatenate(thetas), np.concatenate(theory), data_mean, data_cov


def fit_surrogate(theory_paths, out, held_out=0.1, width=256, depth=4, epochs=4000, lr=2e-3, seed=0, threads=8):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    names, x, y, data_mean, data_cov = _load_theory(theory_paths)
    sigma = np.sqrt(np.diag(data_cov))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    n_val = max(1, int(held_out * len(x)))
    val, tr = perm[:n_val], perm[n_val:]

    model = Surrogate(len(names), len(data_mean), width=width, depth=depth)
    model.x_mean.copy_(torch.as_tensor(x[tr].mean(0)))
    model.x_std.copy_(torch.as_tensor(x[tr].std(0)))
    model.data_mean.copy_(torch.as_tensor(data_mean))
    model.data_sigma.copy_(torch.as_tensor(sigma))
    model.net.double()

    xt = torch.as_tensor(x, dtype=torch.float64)
    yt = torch.as_tensor((y - data_mean) / sigma, dtype=torch.float64)
    xs = (xt - model.x_mean) / model.x_std
    opt = torch.optim.Adam(model.net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tr_t, val_t = torch.as_tensor(tr), torch.as_tensor(val)
    for epoch in range(epochs):
        opt.zero_grad()
        loss = ((model.net(xs[tr_t]) - yt[tr_t]) ** 2).mean()
        loss.backward()
        opt.step()
        sched.step()
        if epoch % 500 == 0 or epoch == epochs - 1:
            with torch.no_grad():
                v = ((model.net(xs[val_t]) - yt[val_t]) ** 2).mean().sqrt()
            print(f"  epoch {epoch:5d}  train rms {loss.sqrt():.4f}  held-out rms {v:.4f} sigma", flush=True)

    with torch.no_grad():
        resid = (model(xt[val_t]) - torch.as_tensor(y[val])) / torch.as_tensor(sigma)
        r = resid.numpy()
        exact = exact_log_likelihood(y[val], data_mean, data_cov)
        approx = exact_log_likelihood(model(xt[val_t]).numpy(), data_mean, data_cov)
    validation = {
        "n_train": int(len(tr)),
        "n_held_out": int(len(val)),
        "held_out_rms_sigma": float(np.sqrt((r**2).mean())),
        "held_out_max_abs_sigma": float(np.abs(r).max()),
        "held_out_q99_abs_sigma": float(np.quantile(np.abs(r), 0.99)),
        "held_out_log_like_abs_err_median": float(np.median(np.abs(approx - exact))),
        "held_out_log_like_abs_err_q90": float(np.quantile(np.abs(approx - exact), 0.9)),
    }
    meta = {
        "param_names": names,
        "arch": {"width": width, "depth": depth},
        "data_mean": data_mean.tolist(),
        "data_cov": data_cov.tolist(),
        "design_low": x.min(0).tolist(),
        "design_high": x.max(0).tolist(),
        "theory_files": [str(Path(p).resolve()) for p in theory_paths],
        "theory_sha256": [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in theory_paths],
        "validation": validation,
        "epochs": epochs,
        "seed": seed,
    }
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, out)
    print(f"surrogate -> {out}")
    print(json.dumps(validation, indent=1))
    return model, meta


# ---------------------------------------------------------------------------
# reweight: the exact likelihood on chain rows
# ---------------------------------------------------------------------------
def reweight(samples_path, theory_path, device="cpu"):
    """Importance weights exact / surrogate on chain rows evaluated exactly.

    The rows must be chain draws (``design --from-samples --inflate 1``). With
    w = exp((log L_exact - log L_surrogate) / T), the effective sample size fraction is 1
    when the surrogate reproduces the tempered posterior on the chain's support.
    """
    with np.load(samples_path, allow_pickle=False) as f:
        meta = json.loads(str(f["metadata"]))
    with np.load(theory_path, allow_pickle=False) as f:
        thetas, theory = np.asarray(f["thetas"]), np.asarray(f["theory"])
        data_mean, data_cov = np.asarray(f["data_mean"]), np.asarray(f["data_cov"])
    ok = np.isfinite(theory).all(1)
    target = TemperedDR1ShapeFitPosterior(
        meta["cosmo_model"], meta["temperature"], Path(meta["prior_args_path"]).name,
        meta["surrogate"], device,
    )
    exact = exact_log_likelihood(theory[ok], data_mean, data_cov)
    approx = target.log_likelihood(torch.as_tensor(thetas[ok], dtype=torch.float64, device=device)).cpu().numpy()
    log_w = (exact - approx) / meta["temperature"]
    w = np.exp(log_w - log_w.max())
    out = {
        "n": int(ok.sum()),
        "n_failed": int((~ok).sum()),
        "ess_fraction": float(w.sum() ** 2 / (w**2).sum() / len(w)),
        "log_weight_std": float(log_w.std()),
        "log_weight_max_abs_dev": float(np.abs(log_w - np.median(log_w)).max()),
        "chi2_abs_err_median": float(np.median(np.abs(2 * (exact - approx)))),
        "chi2_abs_err_q99": float(np.quantile(np.abs(2 * (exact - approx)), 0.99)),
    }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("design", help="cosmologies for tracer_forecast_emulator to evaluate")
    d.add_argument("--cosmo-model", default=None, help="required without --from-samples")
    d.add_argument("--prior-args", default="prior_args_shapefit.yaml")
    d.add_argument("--from-samples", default=None, help="a prior.py chain .npz to design around")
    d.add_argument("--inflate", type=float, default=1.5)
    d.add_argument("--uniform-fraction", type=float, default=0.1)
    d.add_argument("--n", type=int, required=True)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", required=True)

    f = sub.add_parser("fit", help="fit the surrogate to tracer_forecast_emulator theory files")
    f.add_argument("theory", nargs="+")
    f.add_argument("--out", required=True)
    f.add_argument("--width", type=int, default=256)
    f.add_argument("--depth", type=int, default=4)
    f.add_argument("--epochs", type=int, default=4000)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--threads", type=int, default=8)

    r = sub.add_parser("reweight", help="importance weights of a chain under the exact likelihood")
    r.add_argument("samples")
    r.add_argument("theory")
    args = ap.parse_args(argv)

    if args.cmd == "design":
        samples, meta = None, None
        if args.from_samples:
            with np.load(args.from_samples, allow_pickle=False) as fz:
                samples, meta = np.asarray(fz["samples"]), json.loads(str(fz["metadata"]))
            cosmo_model, prior_args = meta["cosmo_model"], Path(meta["prior_args_path"]).name
        else:
            if args.cosmo_model is None:
                raise SystemExit("--cosmo-model is required without --from-samples")
            cosmo_model, prior_args = args.cosmo_model, args.prior_args
        box = ShapeFitBox(cosmo_model, prior_args)
        x = design(box, args.n, args.seed, samples, args.inflate,
                   args.uniform_fraction if samples is not None else 0.0)
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, thetas=x, param_names=np.array(box.param_names),
                 metadata=json.dumps({"cosmo_model": cosmo_model, "prior_args": prior_args,
                                      "from_samples": args.from_samples, "inflate": args.inflate,
                                      "seed": args.seed}))
        print(f"{len(x)} design points -> {out}")
    elif args.cmd == "fit":
        fit_surrogate(args.theory, args.out, width=args.width, depth=args.depth,
                      epochs=args.epochs, seed=args.seed, threads=args.threads)
    else:
        print(json.dumps(reweight(args.samples, args.theory), indent=1))


if __name__ == "__main__":
    main()
