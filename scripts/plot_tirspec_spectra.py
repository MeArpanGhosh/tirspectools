#!/usr/bin/env python3
"""Standalone CLI viewer for wavelength-calibrated TIRSPEC spectra (*_wc.ms.fits, *_avg_*.fits)."""

import argparse
import os
import sys
import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt

# Allow direct execution from repo checkout even without editable install
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tirspectools.spectroscopy import _read_spec_wcs


def _resolve_input_files(raw_inputs):
    """Expand positional FITS paths and optional @filelist.txt references."""
    paths = []
    for item in raw_inputs:
        if item.startswith("@"):
            list_path = item[1:]
            base_dir = os.path.dirname(os.path.abspath(list_path))
            with open(list_path, "r") as f:
                for ln in f:
                    entry = ln.strip()
                    if not entry or entry.startswith("#"):
                        continue
                    cand = entry if os.path.isabs(entry) or os.path.isfile(entry) else os.path.join(base_dir, entry)
                    paths.append(cand)
        else:
            paths.append(item)
    return paths


def _find_sigma_band(hdr, nbands):
    """Locate 0-based uncertainty band index from BANDID* keywords when available."""
    for idx in range(1, nbands + 1):
        val = str(hdr.get(f"BANDID{idx}", "")).lower()
        if "sigma" in val:
            return idx - 1
    if nbands >= 3:
        return 2
    return None


def load_tirspec_spectrum(fits_path):
    """
    Load 1D, 2D (multi-order or banded), or 3D multispec TIRSPEC FITS spectrum.
    Returns list of dicts: [{'aperture': int, 'wave': ndarray, 'flux': ndarray, 'sigma': ndarray|None, 'meta': str}].
    """
    with fits.open(fits_path) as hdul:
        arr = np.asarray(hdul[0].data, dtype=np.float64)
        hdr = hdul[0].header.copy()

    if arr.ndim == 1:
        npts = arr.shape[0]
        cube = arr[None, None, :]
        sigma_band = None
    elif arr.ndim == 2:
        npts = arr.shape[1]
        is_single_ap_banded = (
            "BANDID1" in hdr and "APNUM2" not in hdr and arr.shape[0] in (3, 4)
        )
        if is_single_ap_banded:
            cube = arr[:, None, :]
            sigma_band = _find_sigma_band(hdr, arr.shape[0])
        else:
            cube = arr[None, :, :]
            sigma_band = None
    elif arr.ndim == 3:
        npts = arr.shape[2]
        cube = arr
        sigma_band = _find_sigma_band(hdr, arr.shape[0])
    else:
        raise ValueError(f"Unsupported spectrum dimensionality {arr.shape} in {fits_path}")

    napert = cube.shape[1]
    specs_meta = _read_spec_wcs(hdr, napert, npts)
    obj = str(hdr.get("TARGET", hdr.get("OBJECT", ""))).strip()
    filt = str(hdr.get("UPPER", "")).strip()
    tag = " | ".join(p for p in (obj, filt) if p)

    apertures = []
    for ap_i in range(napert):
        ap_num, w1, dw, _, _ = specs_meta[ap_i]
        wave = w1 + np.arange(npts, dtype=np.float64) * dw
        flux = cube[0, ap_i, :]
        sigma = cube[sigma_band, ap_i, :] if sigma_band is not None else None
        order = np.argsort(wave)
        wave = wave[order]
        flux = flux[order]
        if sigma is not None:
            sigma = np.abs(sigma[order])
        apertures.append(
            {
                "aperture": ap_num,
                "wave": wave,
                "flux": flux,
                "sigma": sigma,
                "meta": tag,
            }
        )
    return apertures


def _clipped_ylim(arrays, clip_sigma):
    """Compute robust (ymin, ymax) using MAD sigma-clipping to suppress narrow spikes."""
    vals = np.concatenate([a[np.isfinite(a)] for a in arrays if np.any(np.isfinite(a))])
    if vals.size == 0:
        return None
    med = float(np.median(vals))
    mad = float(1.4826 * np.median(np.abs(vals - med)))
    if mad > 0:
        inliers = vals[np.abs(vals - med) <= clip_sigma * mad]
        if inliers.size >= 5:
            vals = inliers
    lo = float(np.min(vals))
    hi = float(np.max(vals))
    pad = 0.08 * max(hi - lo, 1e-6)
    return lo - pad, hi + pad


def plot_spectra(
    paths,
    overlay=False,
    clip_sigma=None,
    show_err=True,
    save_path=None,
    no_show=False,
):
    """Plot one or more TIRSPEC FITS spectra with optional overlay, clipping, and PNG export."""
    loaded = [(p, load_tirspec_spectrum(p)) for p in paths]
    if not loaded:
        raise ValueError("No spectra provided to plot.")

    max_ap = max(len(aps) for _, aps in loaded)

    if overlay:
        fig, axes = plt.subplots(max_ap, 1, figsize=(11, 4.2 * max_ap), squeeze=False)
        ap_fluxes = {ap_i: [] for ap_i in range(max_ap)}
        for path, aps in loaded:
            label_base = os.path.basename(path)
            for ap_i, ap in enumerate(aps):
                ax = axes[ap_i, 0]
                lbl = f"{label_base}" + (f" [Ap {ap['aperture']}]" if max_ap > 1 else "")
                line, = ax.plot(ap["wave"], ap["flux"], lw=1.0, label=lbl)
                if show_err and ap["sigma"] is not None:
                    ax.fill_between(
                        ap["wave"],
                        ap["flux"] - ap["sigma"],
                        ap["flux"] + ap["sigma"],
                        color=line.get_color(),
                        alpha=0.2,
                    )
                ap_fluxes[ap_i].append(ap["flux"])

        for ap_i in range(max_ap):
            ax = axes[ap_i, 0]
            ax.set_title(f"Aperture {ap_i + 1}" if max_ap > 1 else "TIRSPEC Spectrum Overlay")
            ax.set_xlabel("Wavelength (Angstroms)")
            ax.set_ylabel("Flux")
            ax.grid(alpha=0.25)
            ax.legend(loc="best", fontsize=8)
            if clip_sigma is not None:
                ylim = _clipped_ylim(ap_fluxes[ap_i], clip_sigma)
                if ylim is not None:
                    ax.set_ylim(*ylim)
    else:
        n_rows = sum(len(aps) for _, aps in loaded)
        fig, axes = plt.subplots(n_rows, 1, figsize=(11, 3.6 * n_rows), squeeze=False)
        row_i = 0
        for path, aps in loaded:
            base = os.path.basename(path)
            for ap in aps:
                ax = axes[row_i, 0]
                row_i += 1
                ax.plot(ap["wave"], ap["flux"], color="navy", lw=1.0, label="Flux")
                if show_err and ap["sigma"] is not None:
                    ax.fill_between(
                        ap["wave"],
                        ap["flux"] - ap["sigma"],
                        ap["flux"] + ap["sigma"],
                        color="steelblue",
                        alpha=0.28,
                        label="1-sigma uncertainty",
                    )
                title_suffix = f" ({ap['meta']})" if ap["meta"] else ""
                ap_tag = f" | Ap {ap['aperture']}" if len(aps) > 1 else ""
                ax.set_title(f"{base}{ap_tag}{title_suffix}")
                ax.set_xlabel("Wavelength (Angstroms)")
                ax.set_ylabel("Flux")
                ax.grid(alpha=0.25)
                ax.legend(loc="best", fontsize=8)
                if clip_sigma is not None:
                    ylim = _clipped_ylim([ap["flux"]], clip_sigma)
                    if ylim is not None:
                        ax.set_ylim(*ylim)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
        print(f"Saved spectrum plot to {save_path}")
    backend = plt.get_backend().lower()
    if not no_show and "agg" not in backend and backend not in ("pdf", "svg", "ps", "cairo"):
        plt.show()
    else:
        plt.close(fig)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Plot wavelength-calibrated TIRSPEC spectra (*_wc.ms.fits, *_avg_*.fits)."
    )
    parser.add_argument("files", nargs="+", help="Spectrum FITS file(s) or @listfile.txt")
    parser.add_argument("--overlay", action="store_true", help="Overlay all spectra on shared axes per aperture")
    parser.add_argument(
        "--clip",
        nargs="?",
        const=5.0,
        default=None,
        type=float,
        metavar="SIGMA",
        help="MAD-sigma clip y-axis limits (default threshold: 5.0)",
    )
    parser.add_argument("--no-err", action="store_true", help="Hide 1-sigma uncertainty shading")
    parser.add_argument("--save", metavar="PATH", help="Save plot image to PATH")
    parser.add_argument("--no-show", action="store_true", help="Do not display interactive GUI window")
    args = parser.parse_args(argv)

    paths = _resolve_input_files(args.files)
    plot_spectra(
        paths,
        overlay=args.overlay,
        clip_sigma=args.clip,
        show_err=not args.no_err,
        save_path=args.save,
        no_show=args.no_show,
    )


if __name__ == "__main__":
    main()
