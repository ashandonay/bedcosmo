#!/usr/bin/env python
"""Fit the size prior behind ``galaxy_sigma: desi``: DESI galaxy sizes against r magnitude.

Prints ``DESI_SIZE_R_MAGS`` and ``DESI_SIZES`` for ``bedcosmo.num_visits.experiment``. The galaxies
are those behind the empirical prior. Each one's size is the Gaussian width with the half-light
radius of its Legacy Surveys fit (``SHAPE_R``, 0 for a point source). Its r magnitude is that of its
DESI spectrum, which the prior's brightness is fitted to; the Legacy Surveys magnitude is brighter,
because the fiber misses light of an extended galaxy.

In each 1 mag bin of r, the galaxies are ranked by size and split into groups holding
``DESI_SIZE_FRACTIONS`` of them, and each group gets its mean size.

    python experiments/num_visits/scripts/fit_desi_galaxy_sizes.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from astropy.io import fits
from speclite import filters

from bedcosmo.num_visits.empirical.desi_data import get_local_desi_paths
from bedcosmo.num_visits.empirical.paths import (
    DEFAULT_PROGRAM,
    DEFAULT_SPECPROD,
    DEFAULT_SURVEY,
    get_desi_data_dir,
    get_desi_training_data_dir,
)
from bedcosmo.num_visits.experiment import DESI_SIZE_FRACTIONS

R_EDGES = np.arange(19.0, 26.0)
HALF_LIGHT_RADIUS = np.sqrt(2 * np.log(2))  # of a Gaussian, in units of its width


def read_sizes_and_spectrum_r(manifest: pd.DataFrame) -> pd.DataFrame:
    """Size (arcsec) and r magnitude of the DESI spectrum for every galaxy with both."""
    r_filter = filters.load_filter("lsst2023-r")
    patches = []
    for healpix, patch in manifest.groupby("healpix"):
        coadd_path, redrock_path = get_local_desi_paths(
            get_desi_data_dir(), DEFAULT_SPECPROD, DEFAULT_SURVEY, DEFAULT_PROGRAM, int(healpix)
        )
        fibermap = fits.getdata(redrock_path, "FIBERMAP")
        row = pd.Series(np.arange(len(fibermap)), index=fibermap["TARGETID"].astype(np.int64))
        photometry = fibermap[row[patch.targetid].to_numpy()]
        with fits.open(coadd_path) as hdul:
            row = pd.Series(
                np.arange(len(fibermap)), index=hdul["FIBERMAP"].data["TARGETID"].astype(np.int64)
            )[patch.targetid].to_numpy()
            # The r band spans the B and R arms, which overlap at 5760 to 5800 A.
            wave, flux, good = [], [], []
            for arm, use in (("B", lambda w: w < 5790), ("R", lambda w: w >= 5790)):
                arm_wave = hdul[f"{arm}_WAVELENGTH"].data
                keep = use(arm_wave)
                wave.append(arm_wave[keep])
                flux.append(hdul[f"{arm}_FLUX"].data[row][:, keep])
                good.append(hdul[f"{arm}_IVAR"].data[row][:, keep] > 0)
        wave = np.concatenate(wave).astype(float)
        flux, good = np.concatenate(flux, axis=1), np.concatenate(good, axis=1)
        weight = r_filter(wave) * wave * np.gradient(wave)  # photon-counting filter integral
        covered = (good * weight).sum(1) / weight.sum()
        mean_flux = np.where(good, flux, 0) @ weight * 1e-17
        ab_flux = (3631e-23 * 2.99792458e18 / wave**2 * weight).sum()
        usable = (photometry["RELEASE"] > 0) & (covered > 0.95) & (mean_flux > 0)
        patches.append(
            pd.DataFrame(
                {
                    "r": -2.5 * np.log10(mean_flux[usable] / covered[usable] / ab_flux),
                    "size": photometry["SHAPE_R"][usable].astype(float) / HALF_LIGHT_RADIUS,
                }
            )
        )
    return pd.concat(patches)


def main() -> None:
    manifest = pd.read_csv(get_desi_training_data_dir() / "desi_sample_manifest.csv")
    galaxies = read_sizes_and_spectrum_r(manifest)
    print(f"{len(galaxies)} of {len(manifest)} galaxies have a size and a spectrum r")
    ranks = (np.arange(10_000) + 0.5) / 10_000
    group = np.searchsorted(np.cumsum(DESI_SIZE_FRACTIONS)[:-1], ranks, side="right")
    for low, high in zip(R_EDGES[:-1], R_EDGES[1:]):
        inside = galaxies[(galaxies.r >= low) & (galaxies.r < high)]
        sizes = np.quantile(inside["size"], ranks)
        means = [sizes[group == k].mean() for k in range(len(DESI_SIZE_FRACTIONS))]
        print(
            f"r {low:.0f}-{high:.0f}: n = {len(inside)}, median r {inside.r.median():.2f}, "
            f"point sources {(inside['size'] == 0).mean():.0%}, sizes",
            ", ".join(f"{s:.2f}" for s in means),
        )


if __name__ == "__main__":
    main()
