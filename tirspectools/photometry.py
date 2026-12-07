import glob
import os
import shlex
import shutil
import numpy as np
from astropy.io import ascii, fits
from astropy.nddata import NDData
from astropy.stats import sigma_clipped_stats
from astropy.table import Table, vstack
from astropy.time import Time
from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry
from photutils.detection import DAOStarFinder
from photutils.psf import EPSFBuilder, extract_stars
from scipy.ndimage import gaussian_filter
import astroalign as aa

from .config import is_number
from .io_utils import interactive_imexam, measure_star_2d


def _eval_fwhm_expr(expr, fwhm):
    """Evaluate TIRSPECscript.conf numeric/fwhm expressions safely."""
    return float(eval(str(expr), {"__builtins__": {}}, {"fwhm": float(fwhm)}))


def parse_daophot_apertures(ap_expr, fwhm):
    """Evaluate TIRSPECscript.conf APERTURE expression (supports comma & start:stop:step)."""
    radii = []
    for part in str(ap_expr).split(","):
        part = part.strip()
        if ":" in part:
            a1, a2, step = (_eval_fwhm_expr(x, fwhm) for x in part.split(":"))
            n_ap = int((a2 - a1) / step) + 1
            radii.extend(a1 + i * step for i in range(max(1, n_ap)))
        else:
            radii.append(_eval_fwhm_expr(part, fwhm))
    return radii


def Star_sky_subrout(PC, img=None):
    """Task 7P: Interactively pick Source.coo, GoodStars.coo, BlankSky.coo, qphotinput.txt."""
    out_dir = os.path.join(PC.MOTHERDIR, PC.OUTDIR)
    if img is None:
        in_path = os.path.join(out_dir, "Images4Photo.in")
        if not os.path.isfile(in_path):
            raise FileNotFoundError(f"Cannot open {in_path}. Run Task 6 first.")
        with open(in_path) as f:
            first_line = next((ln.strip() for ln in f if ln.strip()), "")
        if not first_line:
            raise ValueError(f"{in_path} is empty.")
        img = shlex.split(first_line)[0]

    src_p = os.path.join(out_dir, "Source.coo")
    gs_p = os.path.join(out_dir, "GoodStars.coo")
    sky_p = os.path.join(out_dir, "BlankSky.coo")
    if all(os.path.isfile(p) for p in (src_p, gs_p, sky_p)):
        print(f"Coordinate files already exist in {out_dir}. Remove them to recreate.")
        return

    src = interactive_imexam(img, mode="a", title="Press 'a' on Primary Sources, then 'q'")
    if not src:
        raise RuntimeError("No primary sources selected; Source.coo cannot be empty.")
    with open(src_p, "w") as f:
        for s in src:
            f.write(f"{s['x']:.3f}  {s['y']:.3f}\n")

    gs = interactive_imexam(img, mode="a", title="Press 'a' on Good Stars (in order), then 'q'")
    if not gs:
        raise RuntimeError("No good reference stars selected; GoodStars.coo cannot be empty.")
    with open(gs_p, "w") as f:
        for s in gs:
            f.write(f"{s['x']:.3f}  {s['y']:.3f}\n")

    shutil.copy2(gs_p, gs_p + "ORIGINAL")
    shutil.copy2(src_p, src_p + "ORIGINAL")

    sky = interactive_imexam(img, mode="x", title="Press 'x' on Blank Sky regions, then 'q'")
    if not sky:
        raise RuntimeError("No blank sky positions selected; BlankSky.coo cannot be empty.")
    with open(sky_p, "w") as f:
        for s in sky:
            f.write(f"{s['x']:.3f}  {s['y']:.3f}\n")

    print("Enter qphot entries 'X Y Aperture Annulus Dannulus' or 'q' to finish:")
    with open(os.path.join(out_dir, "qphotinput.txt"), "w") as f:
        while True:
            val = input("|> ").strip()
            if val == "q":
                break
            toks = val.split()
            if len(toks) == 5 and all(is_number(t) for t in toks[:2]) and all(is_number(t) for t in toks[3:]):
                f.write(val + " \n")
            else:
                print("Wrong Entry. Please enter properly the 5 values (X Y Aperture Annulus Dannulus). 'q' is to stop.")


def Sextractor_subrout(PC, img=None, N=30, OutFilePrefix="FirstImageTop", OutDir=None):
    """Task 8P: Pure-Python replacement for SExtractor using Photutils DAOStarFinder."""
    out_dir = OutDir or os.path.join(PC.MOTHERDIR, PC.OUTDIR)
    if img is None:
        in_path = os.path.join(PC.MOTHERDIR, PC.OUTDIR, "Images4Photo.in")
        if not os.path.isfile(in_path):
            raise FileNotFoundError(f"Cannot open {in_path}. Run Task 6 first.")
        with open(in_path) as f:
            first_line = next((ln.strip() for ln in f if ln.strip()), "")
        if not first_line:
            raise ValueError(f"{in_path} is empty.")
        img = shlex.split(first_line)[0]

    data = np.asarray(fits.getdata(img), dtype=np.float64)
    mask = ~np.isfinite(data)
    _, med, std = sigma_clipped_stats(data, mask=mask, sigma=3.0)
    noise = max(float(std), 1e-6)
    thresh_sigma = max(1.0, float(getattr(PC, "THRESHOLD", 5.0)))

    finder = DAOStarFinder(fwhm=4.0, threshold=thresh_sigma * noise, exclude_border=True)
    clean_sub = np.nan_to_num(data - med, nan=0.0)
    sources = finder(clean_sub)
    if sources is None or len(sources) < 3:
        finder_fb = DAOStarFinder(fwhm=4.0, threshold=3.0 * noise, exclude_border=True)
        sources = finder_fb(clean_sub)
    if sources is None or len(sources) == 0:
        raise RuntimeError(f"No bright stars detected in {img}")

    sources.sort("flux")
    sources.reverse()
    top = sources[:N]
    out_coo = os.path.join(out_dir, f"{OutFilePrefix}{N}.coo")
    with open(out_coo, "w") as f:
        for row in top:
            f.write(f"{row['xcentroid']:.3f} {row['ycentroid']:.3f}\n")
    print(f"Brightest {len(top)} star(s) written to {out_coo}")


def _do_aperture_phot(
    data,
    coords,
    radii,
    r_in,
    r_out,
    gain,
    intime,
    default_sky=0.0,
    default_sky_std=0.01,
    zmag=25.0,
):
    """Compute DAOPHOT-style magnitudes and errors for multiple apertures."""
    positions = np.atleast_2d(coords)
    annulus = CircularAnnulus(positions, r_in=r_in, r_out=r_out)
    ann_masks = annulus.to_mask(method="center")
    sky_vals, sky_stds, n_sky = [], [], []
    for m in ann_masks:
        vals = m.get_values(data)
        vals = vals[np.isfinite(vals)]
        if len(vals) > 5:
            _, med, std = sigma_clipped_stats(vals, sigma=3.0)
            sky_vals.append(float(med))
            sky_stds.append(float(std))
            n_sky.append(len(vals))
        else:
            sky_vals.append(float(np.median(vals)) if len(vals) else float(default_sky))
            sky_stds.append(float(np.std(vals)) if len(vals) > 1 else float(default_sky_std))
            n_sky.append(max(1, len(vals)))

    sky_vals = np.asarray(sky_vals, dtype=np.float64)
    sky_stds = np.asarray(sky_stds, dtype=np.float64)
    n_sky = np.asarray(n_sky, dtype=np.float64)

    mags, merrs = [], []
    for r in radii:
        ap = CircularAperture(positions, r=float(r))
        phot = aperture_photometry(data, ap)
        area = float(ap.area)
        flux = phot["aperture_sum"].data - sky_vals * area
        # DAOPHOT variance: sky_stds already incorporates sky Poisson + readnoise
        var = np.maximum(flux, 0.0) / gain + area * (sky_stds ** 2) * (1.0 + area / n_sky)
        with np.errstate(divide="ignore", invalid="ignore"):
            mag = np.where(flux > 0, zmag - 2.5 * np.log10(flux / intime), np.nan)
            merr = np.where(flux > 0, 1.0857362047581294 * np.sqrt(var) / flux, np.nan)
        mags.append(mag)
        merrs.append(merr)
    return np.asarray(mags, dtype=np.float64), np.asarray(merrs, dtype=np.float64)


def _fit_similarity_2d(src_pts, dst_pts):
    """Fit 2D similarity (shift + rotation + uniform scale) mapping src_pts -> dst_pts."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    s_c = src - src_mean
    d_c = dst - dst_mean
    # Solve d_c = s_c @ R^T using Procrustes / SVD
    h = s_c.T @ d_c
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    denom = float(np.sum(s_c ** 2))
    scale = float(np.trace(d_c.T @ (s_c @ r.T)) / denom) if denom > 0 else 1.0

    def _transform(pts):
        arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        return (arr - src_mean) @ (scale * r.T) + dst_mean

    return _transform


def _align_coordinates(ref_data, cur_data, ref_img_path, cur_img_path, xymatch_min):
    """Compute coordinate transform from ref_data -> cur_data with interactive fallback."""
    ref_clean = np.nan_to_num(ref_data, nan=float(np.nanmedian(ref_data)))
    cur_clean = np.nan_to_num(cur_data, nan=float(np.nanmedian(cur_data)))

    try:
        tform, (src_pts, _) = aa.find_transform(ref_clean, cur_clean)
        n_match = len(src_pts)
        print(f"Number of stars Matched = {n_match}")
        if n_match >= xymatch_min:
            return tform
        print(f"Matched {n_match} < XYMATCHMIN ({xymatch_min}); switching to interactive alignment.")
    except Exception as exc:
        print(f"Automatic astroalign failed on {os.path.basename(cur_img_path)} ({exc}).")

    while True:
        print("Interactive alignment: select at least 3 matching stars (press 'a', then 'q') in Reference then Target image.")
        ref_picks = interactive_imexam(ref_img_path, mode="a", title=f"REF: Pick >=3 stars in {os.path.basename(ref_img_path)}")
        cur_picks = interactive_imexam(cur_img_path, mode="a", title=f"TARGET: Pick same {len(ref_picks)} stars in order in {os.path.basename(cur_img_path)}")
        if len(ref_picks) >= 3 and len(ref_picks) == len(cur_picks):
            src_pts = [(p["x"], p["y"]) for p in ref_picks]
            dst_pts = [(p["x"], p["y"]) for p in cur_picks]
            return _fit_similarity_2d(src_pts, dst_pts)
        print(f"Need >=3 matching star pairs in the same order (got {len(ref_picks)} vs {len(cur_picks)}). Retrying...")


def _filter_in_bounds(coords, nx, ny, label=""):
    """Keep coordinates strictly within image bounds [0.5, nx-1.5] x [0.5, ny-1.5]."""
    kept = []
    for pt in np.atleast_2d(coords):
        x, y = float(pt[0]), float(pt[1])
        if 0.5 < x < (nx - 1.5) and 0.5 < y < (ny - 1.5):
            kept.append((x, y))
        else:
            print(f"{label} ({x:.2f}, {y:.2f}): Outside the image field")
    return np.asarray(kept, dtype=np.float64).reshape(-1, 2)


def _parse_obs_datetime(hdr, wdir, ut_hdr, date_hdr):
    """Extract Date, UT, JD, and StartUT seconds from FITS headers with wdir fallback."""
    try:
        date_str = str(hdr[date_hdr]).strip()
        sep = "." if "." in date_str else "-"
        year, month, day = date_str.split(sep)[:3]
    except Exception:
        year, month, day = wdir[:4], wdir[4:6], wdir[6:8]

    ut_str = str(hdr.get(ut_hdr, "00:00:00")).strip()
    h, m, s = ut_str.split(":")
    start_ut = int(h) * 3600 + int(m) * 60 + int(float(s))
    obstime = Time(f"{int(year):04d}-{int(month):02d}-{int(day):02d} {ut_str}", format="iso", scale="utc")
    return obstime, start_ut


def _run_epsf_photometry(data, mean_sky, sigma_sky, eff_gain, fwhm, valid_gs, src_xy, intime):
    """Build ePSF from valid_gs and run PSF photometry on both sources and good stars."""
    from photutils.background import LocalBackground
    from photutils.psf import PSFPhotometry

    ny, nx = data.shape
    size = max(7, int(4.0 * fwhm) | 1)
    half = size // 2
    in_cut = [
        (x, y) for x, y in valid_gs
        if half + 1 <= x < nx - half - 1 and half + 1 <= y < ny - half - 1
    ]
    if len(in_cut) < 2:
        raise RuntimeError("Too few non-saturated GoodStars inside frame margins to build ePSF.")

    sub_data = data - mean_sky
    star_tbl = Table({"x": [p[0] for p in in_cut], "y": [p[1] for p in in_cut]})
    stars = extract_stars(NDData(sub_data), star_tbl, size=size)
    if len(stars) < 2:
        raise RuntimeError("extract_stars returned fewer than 2 stars.")

    epsf, _ = EPSFBuilder(oversampling=2, maxiters=5, norm_radius=max(3.5, 1.5 * fwhm))(stars)
    fit_shape = max(5, int(2.0 * fwhm) | 1)
    psfrad = 4.0 * fwhm + 1.0
    fitrad = fwhm

    err_map = np.sqrt(np.maximum(sub_data, 0.0) / eff_gain + max(sigma_sky, 1e-6) ** 2)
    localbkg = LocalBackground(inner_radius=max(fitrad, 2.0 * fwhm), outer_radius=max(fitrad + 3.0, 3.5 * fwhm))
    psf_phot = PSFPhotometry(
        psf_model=epsf,
        fit_shape=fit_shape,
        finder=None,
        aperture_radius=max(2.0, fwhm),
        localbkg_estimator=localbkg,
    )

    def _fit_positions(coords):
        if len(coords) == 0:
            return []
        init_tbl = Table({"x": coords[:, 0], "y": coords[:, 1]})
        res = psf_phot(sub_data, error=err_map, init_params=init_tbl)
        res.sort("id")
        rows = []
        for r in res:
            flux = float(r["flux_fit"])
            ferr = float(r["flux_err"]) if "flux_err" in res.colnames and np.isfinite(r["flux_err"]) else np.nan
            chi = float(r["qfit"]) if "qfit" in res.colnames and np.isfinite(r["qfit"]) else (
                float(r["reduced_chi2"]) if "reduced_chi2" in res.colnames and np.isfinite(r["reduced_chi2"]) else np.nan
            )
            mag = float(25.0 - 2.5 * np.log10(flux / intime)) if flux > 0 else np.nan
            merr = float(1.0857362047581294 * ferr / flux) if (flux > 0 and np.isfinite(ferr)) else np.nan
            rows.append((float(r["x_fit"]), float(r["y_fit"]), mag, merr, chi))
        return rows

    return psfrad, fitrad, _fit_positions(src_xy), _fit_positions(valid_gs)


def Photometry(PC):
    """Task 9P: Pure-Python replacement for IRAF DAOPHOT/APPHOT/PSF/ALLSTAR photometry."""
    out_dir = os.path.join(PC.MOTHERDIR, PC.OUTDIR)
    in_path = os.path.join(out_dir, "Images4Photo.in")
    if not os.path.isfile(in_path):
        raise FileNotFoundError(f"Cannot open {in_path}. Run Task 6 first.")

    with open(in_path) as f:
        img_lines = [shlex.split(ln.strip()) for ln in f if ln.strip()]
    if not img_lines:
        raise ValueError(f"{in_path} contains no images.")

    ref_src = np.atleast_2d(np.loadtxt(os.path.join(out_dir, "Source.coo"))).reshape(-1, 2)
    ref_gs = np.atleast_2d(np.loadtxt(os.path.join(out_dir, "GoodStars.coo"))).reshape(-1, 2)
    ref_sky = np.atleast_2d(np.loadtxt(os.path.join(out_dir, "BlankSky.coo"))).reshape(-1, 2)

    qphot_path = os.path.join(out_dir, "qphotinput.txt")
    qphot_entries = []
    if os.path.isfile(qphot_path) and os.path.getsize(qphot_path) > 0:
        with open(qphot_path, "r") as qf:
            for ln in qf:
                toks = ln.strip().split()
                if len(toks) == 5:
                    qphot_entries.append((float(toks[0]), float(toks[1]), toks[2], toks[3], toks[4]))

    ref_img_path = os.path.abspath(img_lines[0][0])
    ref_data = np.asarray(fits.getdata(ref_img_path), dtype=np.float64)

    full_out_path = os.path.join(out_dir, PC.OUTPUTFILE + "_FullOutput.txt")
    log_path = os.path.join(out_dir, PC.OUTPUTFILE)

    prev_wdir = None
    img_no = 0

    for img_path, filterr, intime_s, thresh_s in img_lines:
        intime, threshold = float(intime_s), float(thresh_s)
        img_dir = os.path.dirname(os.path.abspath(img_path))
        wdir = os.path.basename(img_dir)
        img_base = os.path.basename(img_path)

        if wdir != prev_wdir:
            with open(log_path, "a") as lf:
                lf.write(f"{wdir} {'-' * 40} \n")
            prev_wdir = wdir

        hdr = fits.getheader(img_path)
        data_orig = np.asarray(fits.getdata(img_path), dtype=np.float64)
        ny, nx = data_orig.shape

        obstime, start_ut = _parse_obs_datetime(hdr, wdir, PC.UTHDR, PC.DATEHDR)
        date_iso, ut_iso = obstime.iso.split()

        ncomb = int(hdr.get("NCOMBINE", 1))
        ndrs = int(hdr.get("NDRS", 2))
        eff_gain = PC.EPADU * ncomb * max(1, ndrs - 1)
        print(f"{wdir} {img_base} | EffectiveGain={eff_gain:.2f} (NCOMBINE={ncomb}, NDRS={ndrs})")

        leftover = [
            p for p in glob.glob(img_path + "?*")
            if not p.endswith(".fits") or "_" in os.path.basename(p)[len(img_base):]
        ]
        if leftover:
            left_dir = os.path.join(img_dir, "Leftover")
            os.makedirs(left_dir, exist_ok=True)
            for lft in leftover:
                shutil.move(lft, os.path.join(left_dir, os.path.basename(lft)))

        tform = _align_coordinates(ref_data, data_orig, ref_img_path, img_path, PC.XYMATCHMIN)
        src_xy = _filter_in_bounds(tform(ref_src), nx, ny, label="Source")
        gs_xy_all = _filter_in_bounds(tform(ref_gs), nx, ny, label="GoodStar")
        sky_xy = _filter_in_bounds(tform(ref_sky), nx, ny, label="BlankSky")

        qphot_transformed = []
        for qx, qy, qap, qann, qdann in qphot_entries:
            tx, ty = tform(np.array([[qx, qy]]))[0]
            if 0.5 < tx < (nx - 1.5) and 0.5 < ty < (ny - 1.5):
                qphot_transformed.append((float(tx), float(ty), qap, qann, qdann))
            else:
                print(f"Qphot ({tx:.2f}, {ty:.2f}): Outside the image field")

        # Recenter GoodStars & reject saturated (>= DATAMAX) or invalid profiles
        valid_gs, star_ids = [], []
        datamax = float(PC.DATAMAX)
        for idx, (x, y) in enumerate(gs_xy_all, start=1):
            xc, yc, fwhm_i, _, _, peak_i, sky_i = measure_star_2d(data_orig, x, y)
            if np.isfinite(peak_i) and np.isfinite(sky_i) and peak_i > 0 and (peak_i + sky_i) < datamax:
                valid_gs.append((xc, yc))
                star_ids.append(str(idx))
            else:
                print(f"Discarded GoodStar #{idx} in {wdir}/{img_base} (saturated or poor profile)")

        valid_gs = np.asarray(valid_gs, dtype=np.float64).reshape(-1, 2)
        if len(valid_gs) == 0:
            raise RuntimeError(f"All GoodStars were discarded/saturated in {img_path}; cannot measure FWHM.")

        src_xy = np.asarray(
            [measure_star_2d(data_orig, x, y)[:2] for x, y in src_xy],
            dtype=np.float64,
        ).reshape(-1, 2)

        sigmas = [None] + (eval(PC.CONVOLVEIMG, {"__builtins__": {}}, {}) if str(PC.CONVOLVEIMG).upper() != "NO" else [])
        true_sigma = 0.01

        for si in sigmas:
            data = data_orig if si is None else gaussian_filter(data_orig, sigma=float(si))
            img_label = img_base if si is None else f"{img_base}_{si}.fits"

            stats = [measure_star_2d(data, x, y) for x, y in valid_gs]
            fwhm = float(np.median([s[2] for s in stats]))
            ellip = float(np.median([s[3] for s in stats]))
            pa = float(np.median([s[4] for s in stats])) % 180.0

            sky_patches = [
                data[max(0, int(y) - 5):min(ny, int(y) + 6), max(0, int(x) - 5):min(nx, int(x) + 6)]
                for x, y in sky_xy
            ]
            sky_patches = [p for p in sky_patches if p.size > 0 and np.any(np.isfinite(p))]
            if sky_patches:
                mean_sky = float(np.median([np.nanmedian(p) for p in sky_patches]))
                sigma_sky = float(np.median([np.nanstd(p) for p in sky_patches]))
            else:
                _, mean_sky, sigma_sky = sigma_clipped_stats(data[np.isfinite(data)], sigma=3.0)
                mean_sky, sigma_sky = float(mean_sky), float(sigma_sky)

            if si is None:
                true_sigma = sigma_sky
            datamin = mean_sky - 10.0 * max(sigma_sky, true_sigma)

            print(
                f"  [{img_label}] FWHM={fwhm:.2f}, ellip={ellip:.3f}, PA={pa:.1f}, "
                f"sky={mean_sky:.3f}, sigma={sigma_sky:.3f}, datamin={datamin:.3f}"
            )

            radii = parse_daophot_apertures(PC.APERTURE, fwhm)
            n_aper = len(radii)
            r_in = _eval_fwhm_expr(PC.ANNULUS, fwhm)
            dann = _eval_fwhm_expr(PC.DANNULUS, fwhm)
            r_out = r_in + dann

            src_mags, src_merrs = _do_aperture_phot(
                data, src_xy, radii, r_in, r_out, eff_gain, intime, mean_sky, sigma_sky
            )
            gs_mags, gs_merrs = _do_aperture_phot(
                data, valid_gs, radii, r_in, r_out, eff_gain, intime, mean_sky, sigma_sky
            )

            # QPHOT targets
            qphot_results = []
            for qx, qy, qap, qann, qdann in qphot_transformed:
                qxc, qyc, *_ = measure_star_2d(data, qx, qy, box=7)
                q_radii = parse_daophot_apertures(qap, fwhm)
                qr_in = _eval_fwhm_expr(qann, fwhm)
                qdann_val = _eval_fwhm_expr(qdann, fwhm)
                qm, qme = _do_aperture_phot(
                    data, np.array([[qxc, qyc]]), q_radii, qr_in, qr_in + qdann_val, eff_gain, intime, mean_sky, sigma_sky
                )
                qphot_results.append((qr_in, qdann_val, qxc, qyc, q_radii, qm[:, 0], qme[:, 0]))

            # Optional ePSF photometry
            psf_src_rows, psf_gs_rows, psfrad, psffitrad = None, None, None, None
            if str(PC.DOPSF).strip().upper() == "YES" and len(valid_gs) >= 2:
                try:
                    psfrad, psffitrad, psf_src_rows, psf_gs_rows = _run_epsf_photometry(
                        data, mean_sky, max(sigma_sky, true_sigma), eff_gain, fwhm, valid_gs, src_xy, intime
                    )
                except Exception as exc:
                    print(f"WARNING: ePSF photometry failed on {img_label}: {exc}")

            # Write summary log line matching TIRSPECPhotometry_Output.txt contract (6 pipes)
            q_str = " ".join(f"{res[5][-1]:.4f}" for res in qphot_results)
            if psf_src_rows is not None and psf_gs_rows is not None:
                psf_src_str = " ".join(f"{r[0]:.6f} {r[1]:.6f} {r[2]:.6f}" for r in psf_src_rows)
                psf_gs_str = " ".join(f"{r[0]:.6f} {r[1]:.6f} {r[2]:.6f}" for r in psf_gs_rows)
            else:
                psf_src_str, psf_gs_str = "", ""
            ap_src_str = " ".join(f"{src_xy[i, 0]:.6f} {src_xy[i, 1]:.6f} {src_mags[0, i]:.6f}" for i in range(len(src_xy)))
            ap_gs_str = " ".join(f"{valid_gs[i, 0]:.6f} {valid_gs[i, 1]:.6f} {gs_mags[0, i]:.6f}" for i in range(len(valid_gs)))
            starlist_str = " " + "_".join(star_ids) + "_"

            with open(log_path, "a") as lf:
                lf.write(
                    f'{img_label}  {round(fwhm, 2)}  "{filterr}"  {intime}  {start_ut}  '
                    f'{round(mean_sky, 3)}  {round(sigma_sky, 3)}  {round(datamin, 3)} | '
                    f'{q_str} | {psf_src_str} | {psf_gs_str} | {ap_src_str} | {ap_gs_str} | {starlist_str} \n'
                )

            # Build FullOutput row matching TIRSPECdataReduction.py schema
            row = Table(
                {
                    "Image": [img_label],
                    "Date": [date_iso],
                    "UT": [ut_iso],
                    "JD": [float(obstime.jd)],
                    "Filter": [filterr],
                    "ExpTime": [intime],
                    "FWHM": [round(fwhm, 2)],
                    "Ellipticity": [round(ellip, 3)],
                    "PositionAngle": [round(pa, 1)],
                    "SkyMean": [round(mean_sky, 3)],
                    "SkySigma": [round(sigma_sky, 3)],
                    "Datamin": [round(datamin, 3)],
                    "ReadNoise": [PC.READNOISE],
                    "GainEffective": [eff_gain],
                    "SkyAnnulus": [r_in],
                    "SkyDannulus": [dann],
                    "Threshold": [threshold],
                    "NoOfAper": [n_aper],
                },
                masked=True,
            )

            for idx, sid in enumerate(star_ids):
                row[f"GoodStarS{sid}_XCENTER"] = [valid_gs[idx, 0]]
                row[f"GoodStarS{sid}_YCENTER"] = [valid_gs[idx, 1]]
                for k in range(n_aper):
                    row[f"GoodStarS{sid}_RAPERT{k + 1}"] = [radii[k]]
                    row[f"GoodStarS{sid}_MAG{k + 1}"] = [gs_mags[k, idx]]
                    row[f"GoodStarS{sid}_MERR{k + 1}"] = [gs_merrs[k, idx]]

            for i in range(len(src_xy)):
                sid = str(i + 1)
                row[f"SourceS{sid}_XCENTER"] = [src_xy[i, 0]]
                row[f"SourceS{sid}_YCENTER"] = [src_xy[i, 1]]
                for k in range(n_aper):
                    row[f"SourceS{sid}_RAPERT{k + 1}"] = [radii[k]]
                    row[f"SourceS{sid}_MAG{k + 1}"] = [src_mags[k, i]]
                    row[f"SourceS{sid}_MERR{k + 1}"] = [src_merrs[k, i]]

            for qi, (qr_in, qdann_val, qxc, qyc, q_radii, qm, qme) in enumerate(qphot_results, start=1):
                row[f"QphotS{qi}_SKYANNUL"] = [qr_in]
                row[f"QphotS{qi}_SKYDANNUL"] = [qdann_val]
                row[f"QphotS{qi}_XCENTER"] = [qxc]
                row[f"QphotS{qi}_YCENTER"] = [qyc]
                for k in range(len(q_radii)):
                    row[f"QphotS{qi}_RAPERT{k + 1}"] = [q_radii[k]]
                    row[f"QphotS{qi}_MAG{k + 1}"] = [qm[k]]
                    row[f"QphotS{qi}_MERR{k + 1}"] = [qme[k]]

            if psf_src_rows is not None and psf_gs_rows is not None:
                row["PSFRAD"] = [psfrad]
                row["PSFFITRAD"] = [psffitrad]
                for i, (px, py, pmag, pmerr, pchi) in enumerate(psf_src_rows, start=1):
                    row[f"SourceS{i}_PSFXCENTER"] = [px]
                    row[f"SourceS{i}_PSFYCENTER"] = [py]
                    row[f"SourceS{i}_PSFMAG"] = [pmag]
                    row[f"SourceS{i}_PSFMERR"] = [pmerr]
                    row[f"SourceS{i}_PSFCHI"] = [pchi]
                for idx, (px, py, pmag, pmerr, pchi) in enumerate(psf_gs_rows):
                    sid = star_ids[idx]
                    row[f"GoodStarS{sid}_PSFXCENTER"] = [px]
                    row[f"GoodStarS{sid}_PSFYCENTER"] = [py]
                    row[f"GoodStarS{sid}_PSFMAG"] = [pmag]
                    row[f"GoodStarS{sid}_PSFMERR"] = [pmerr]
                    row[f"GoodStarS{sid}_PSFCHI"] = [pchi]

            if os.path.isfile(full_out_path):
                prev = ascii.read(full_out_path, delimiter="|", format="commented_header", fill_values=[("--", "0")])
                row = vstack([prev, row], join_type="outer")
            ascii.write(row, full_out_path, delimiter="|", format="commented_header", overwrite=True)

        img_no += 1
        with open(log_path, "a") as lf:
            lf.write("-" * 44 + " \n")

    print(f"Photometry of all {img_no} image(s) complete.")
