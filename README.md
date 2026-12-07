# tirspectools

> [!WARNING]
> **WORK IN PROGRESS:** Development and validation of `tirspectools` are still actively ongoing. End-to-end verification on real observational TIRSPEC photometry and spectroscopy datasets is still in progress. Users should carefully inspect all intermediate products (`.List`, `.coo`, combined frames, wavelength solutions, and photometry logs) before using outputs for scientific analysis or publication.

## Overview & Attribution

`tirspectools` is a **pure-Python port** of the legacy [TIRSPEC](https://github.com/indiajoe/TIRSPEC) data reduction pipeline (`TIRSPECdataReduction.py` and `TIRSPECscript.conf` by Joe Ninan, [`indiajoe/TIRSPEC`](https://github.com/indiajoe/TIRSPEC)), built for **100% independence from IRAF, PyRAF, and SExtractor**.

It preserves structural and workflow parity with the original pipeline:
- Exact `TIRSPECscript.conf` (`VARIABLE=<space>Value`) configuration syntax
- Identical interactive task workflow (**Tasks `0–9`** for Photometry, **Tasks `0–6`** for Spectroscopy)
- Identical intermediate file contracts (`directories`, `StepsFinished`, `AllObjects*.List`, `FirstoneAND*.List`, `Images4Photo.in`, `*.coo`, `qphotinput.txt`, `Spectrastoextract_Argon_BandFilter.txt`, `TIRSPECPhotometry_Output.txt`, and `*_FullOutput.txt`)

## Key Capabilities

- **Native Binary IRAF `.pl` Mask Decoding:** Pure-Python PLIO1 binary decoder (`read_iraf_pl`) for `SlopeTIRSPECphoto-BP.pl` and `SlopeTIRSPECspec-BP.pl` (`SVDES`/`PLEXTERN` headers, compressed line-pointer index, and `I_ZN`/`I_HN`/`I_PN`/`I_SH` opcodes), paired with good-neighbor bad-pixel interpolation (`FixBadPixels`).
- **Dither Combining & Calibration:** Zero-floating and median-scaled image combining (`ImgCombineWithZeroFloating`) with robust small-`N` MAD/percentile clipping (`sigclip`/`pclip`), `NCOMBINE` summation across stages, flat normalization (mode or continuum-gradient division), optional separate sky subtraction (`SEPARATE_SKY= Y`), and optional smooth gradient subtraction (`GRADIENT_REMOVE= Y`).
- **Photometry Pipeline (Tasks 7P–9P):** Interactive Matplotlib `imexam` replacements (`a`/`j`/`x`/`q`), `photutils.detection.DAOStarFinder` bright-star catalog generation (`FirstImageTop30.coo`), `astroalign` coordinate registration (with interactive 3-star fallback), `DATAMAX` saturation rejection, multi-aperture DAOPHOT-parity photometry (`ap1:apN:apstep`), `qphotinput.txt` execution, `CONVOLVEIMG` Gaussian convolution, and optional `photutils.psf` ePSF fitting (`DOPSF= YES`).
- **Spectroscopy Pipeline (Tasks 5S–6S):** Mutual `A–B` pair subtraction (`ABCDtoImageTable_<filt>.txt`), `DISPAXIS=2` single- and dual-aperture (`GHKX`/`GYJX`) adaptive tracing (`SPECAPERTURE` clamped to `[SPECAPERTURE_LLIMIT, SPECAPERTURE_ULIMIT]`), `EffectiveGain = EPADU * NCOMBINE * (NDRS - 1)`, background fitting (`BACKGROUND`), Argon arc extraction along the science trace, `LampRepo/database/idRepoArgon_<filt>` parsing, cross-correlation `reidentify`, `dispcor` wavelength linearization (`equispec`/`multispec` FITS headers), and median-scaled `scombine`.

## Installation & Quickstart

### Requirements
- Python `>= 3.9`
- Core scientific stack: `numpy`, `scipy`, `astropy`, `photutils`, `matplotlib`, `astroalign` (zero IRAF, PyRAF, or SExtractor dependencies)

### Install

```bash
git clone https://github.com/MeArpanGhosh/tirspectools.git
cd tirspectools
pip install -e .
```

### Quickstart

1. Prepare a working directory (`MOTHERDIR`) containing night subdirectories (each with `SlopeimagesLog.txt`, raw `Slope-*.fits`, and `.pl` bad-pixel masks) and copy/configure [`TIRSPECscript.conf`](TIRSPECscript.conf).
2. For spectroscopy (`TODO= S`), extract `LampRepo/` from `CodesForUser/data.tar.gz` (`indiajoe/TIRSPEC`) and set `ARGONDIRECTORY=` in `TIRSPECscript.conf`.
3. Run the interactive pipeline from `MOTHERDIR`:

```bash
tirspec-reduce TIRSPECscript.conf
```

4. Enter space-separated task numbers at the prompt:
   - **Shared (Tasks 0–4):** `0` Backup, `1` Select frames & calibration lists, `2` Inspect object frames & dither groups, `3` Inspect Flats/Sky/Argons, `4` Combine dithers, flat/sky correct, and interpolate bad pixels.
   - **Photometry (`TODO= P`, Tasks 5–9):** `5` Align & combine dither sets, `6` Create `Images4Photo.in`, `7` Pick `Source.coo` / `GoodStars.coo` / `BlankSky.coo` / `qphotinput.txt`, `8` Detect top 30 stars (`DAOStarFinder`), `9` Run aperture (+ optional ePSF) photometry.
   - **Spectroscopy (`TODO= S`, Tasks 5–6):** `5` `A–B` pair subtraction & `LampRepo` setup, `6` Extract 1D spectra, reidentify Argon lines, apply dispersion calibration, and `scombine`.

## Package Layout

```text
tirspectools/
├── pyproject.toml           # PEP 621 packaging & tirspec-reduce console script
├── TIRSPECscript.conf       # Reference TIRSPEC configuration template
└── tirspectools/
    ├── __init__.py          # Package exports and version metadata
    ├── cli.py               # Interactive Task 0–9 / 0–6 runner and StepsFinished tracker
    ├── config.py            # TIRSPECscript.conf parser, InitialTest, LoadDirectories, Backup
    ├── io_utils.py          # FITS arithmetic, ImgCombineWithZeroFloating, PLIO1 .pl reader, FixBadPixels, imexam
    ├── selection.py         # Tasks 1–3: frame regex/range selection & visual frame inspection
    ├── reduction.py         # Tasks 4, 5P, 6P: flat/sky reduction, dither alignment, Images4Photo.in
    ├── spectroscopy.py      # Tasks 5S–6S: A-B subtraction, 1D/2D extraction, reidentify, dispcor, scombine
    └── photometry.py        # Tasks 7P–9P: Star/sky selection, DAOStarFinder, astroalign, aperture & ePSF photometry
```
