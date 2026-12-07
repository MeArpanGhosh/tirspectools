import ast
import glob
import os
import shlex
import shutil
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip
from astropy.visualization import ZScaleInterval
from numpy.polynomial.chebyshev import Chebyshev
from numpy.polynomial.legendre import Legendre
from scipy.interpolate import CubicSpline, LSQUnivariateSpline
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

from .config import LoadDirectories, is_interactive
from .io_utils import fits_arith


def _display_pair_grid(night_out, imglist, alpha_labels):
    """Display reduced 2D spectra in a Matplotlib grid to help choose A-B pairs."""
    n = len(imglist)
    ncols = min(5, max(1, int(np.ceil(np.sqrt(n)))))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.6 * nrows), squeeze=False)
    zscale = ZScaleInterval()

    for idx in range(nrows * ncols):
        ax = axes[idx // ncols][idx % ncols]
        if idx < n:
            img = imglist[idx]
            data = np.asarray(fits.getdata(os.path.join(night_out, img)), dtype=np.float64)
            finite = data[np.isfinite(data)]
            vmin, vmax = zscale.get_limits(finite) if finite.size else (0.0, 1.0)
            ax.imshow(data, origin="lower", cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
            ax.set_title(f"{alpha_labels[idx]}: {img}", fontsize=8)
        else:
            ax.axis("off")

    fig.suptitle("Close window after inspecting frames to enter subtraction pairs")
    plt.tight_layout()
    plt.show()


def SpectralPairSubtraction_subrout(PC):
    """Task 5S: Display 2D spectra, perform A-B pair subtractions, and prepare LampRepo files."""
    directories = LoadDirectories(PC, CONF=False)
    for night in directories:
        print(f"Working on night: {night}")
        night_out = os.path.join(PC.MOTHERDIR, PC.OUTDIR, night)
        try:
            with open(os.path.join(night_out, "AllObjects.List"), "r") as f:
                filtr_dic = {ln.split()[0]: shlex.split(ln.rstrip())[1] for ln in f if ln.strip()}
            with open(os.path.join(night_out, "AllObjects-FinalArgon.List"), "r") as f:
                argon_dic = {}
                for ln in f:
                    toks = shlex.split(ln.rstrip())
                    if len(toks) >= 2:
                        argon_dic[toks[0]] = toks[1]
                    elif len(toks) == 1:
                        print(f"WARNING: No Argon frame listed for {toks[0]} in {night}.")
            with open(os.path.join(night_out, "FirstoneANDcombinedImages.List"), "r") as f:
                dither_lines = [ln for ln in f if len(ln.split()) == 2]
        except OSError as exc:
            print(f"Cannot open required list file in {night_out}: {exc}\nSkipping {night}.")
            continue

        dither_dic = {ln.split()[1]: ln.split()[0] for ln in dither_lines}
        all_imgs = [ln.split()[1] for ln in dither_lines]
        filter_list = sorted({ast.literal_eval(v)[0] for v in filtr_dic.values()})
        print(f"You have {len(filter_list)} order/filter setup(s) of spectra for {night}.")
        out_prefix = input("Enter the prefix you want for reduced 1d spectra: ").strip()

        outlog_path = os.path.join(night_out, "Spectrastoextract_Argon_BandFilter.txt")
        with open(outlog_path, "w") as outlog:
            for filt in filter_list:
                print(f"Working on filter : {filt}")
                imglist = [
                    im for im in all_imgs
                    if im in dither_dic and ast.literal_eval(filtr_dic[dither_dic[im]])[0] == filt
                ]
                if not imglist or len(imglist) > 26:
                    print(
                        "More than 26 images (or 0 images) in a single filter. "
                        "Combine them or split into separate night directories."
                    )
                    continue

                alphas = [chr(ord("A") + i) for i in range(len(imglist))]
                abcd_to_img = dict(zip(alphas, imglist))
                if len(imglist) < 16:
                    _display_pair_grid(night_out, imglist, alphas)
                else:
                    print("More than 15 images; skipping multi-panel display.")

                table_path = os.path.join(night_out, f"ABCDtoImageTable_{filt}.txt")
                with open(table_path, "w") as tf:
                    for alpha, img in abcd_to_img.items():
                        print(f"  {alpha} : {img}")
                        tf.write(f"{alpha}  {img} \n")

                print("Enter the pairs to subtract in space-separated form (e.g. 'AB BC CB D'):")
                subpairs = input("Pairs to process: ").strip().split()
                for instr in subpairs:
                    instr = instr.upper()
                    if len(instr) == 2 and instr[0] in abcd_to_img and instr[1] in abcd_to_img:
                        out_img = f"{out_prefix}_{filt}_{instr[0]}-{instr[1]}.fits"
                        fits_arith(
                            os.path.join(night_out, abcd_to_img[instr[0]]),
                            "-",
                            os.path.join(night_out, abcd_to_img[instr[1]]),
                            os.path.join(night_out, out_img),
                        )
                    elif len(instr) == 1 and instr[0] in abcd_to_img:
                        out_img = f"{out_prefix}_{filt}_{instr[0]}.fits"
                        shutil.copy2(
                            os.path.join(night_out, abcd_to_img[instr[0]]),
                            os.path.join(night_out, out_img),
                        )
                    else:
                        print(f"Could not understand pair instruction '{instr}'; skipping.")
                        continue

                    raw_first = dither_dic[abcd_to_img[instr[0]]]
                    argon_img = argon_dic.get(raw_first)
                    if argon_img is None:
                        print(f"ERROR: No Argon lamp mapped for {raw_first}; skipping {out_img} entry.")
                        continue
                    outlog.write(f"{out_img} {argon_img} {filt} \n")

                print(f"Copying already identified lines of filter {filt} from {PC.LAMPREPODIR}...")
                db_dir = os.path.join(night_out, "database")
                os.makedirs(db_dir, exist_ok=True)
                try:
                    shutil.copy2(
                        os.path.join(PC.LAMPREPODIR, f"RepoArgon_{filt}.fits"),
                        os.path.join(night_out, f"RepoArgon_{filt}.fits"),
                    )
                    shutil.copy2(
                        os.path.join(PC.LAMPREPODIR, "database", f"idRepoArgon_{filt}"),
                        os.path.join(db_dir, f"idRepoArgon_{filt}"),
                    )
                except OSError as exc:
                    print(f"ERROR: Cannot copy LampRepo files for {filt}: {exc}")
                    print(f"Copy RepoArgon_{filt}.fits and database/idRepoArgon_{filt} manually before Task 6.")
    print("All nights over...")


def _parse_background_ranges(bg_str):
    """Parse BACKGROUND string like '-25:-15,15:25' into list of (start, end) floats."""
    ranges = []
    for part in str(bg_str).split(","):
        part = part.strip()
        if ":" not in part:
            continue
        a, b = part.split(":", 1)
        lo, hi = float(a), float(b)
        ranges.append((min(lo, hi), max(lo, hi)))
    return ranges


def _fit_1d_curve(xs, ys, func="spline3", order=1, xmin=None, xmax=None):
    """Fit a smooth 1D curve matching IRAF curfit functions (spline3, legendre, chebyshev)."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    order_idx = np.argsort(xs)
    xs, ys = xs[order_idx], ys[order_idx]

    if xmin is None:
        xmin = float(xs[0])
    if xmax is None:
        xmax = float(xs[-1])

    fn = str(func).strip().lower()
    ord_i = max(1, int(order))
    n = len(xs)

    if n <= 1:
        const = float(ys[0]) if n == 1 else 0.0
        return lambda x: np.full_like(np.asarray(x, dtype=np.float64), const, dtype=np.float64)

    if fn == "chebyshev":
        deg = min(max(0, ord_i - 1), n - 1)
        poly = Chebyshev.fit(xs, ys, deg=deg, domain=[xmin, xmax])
        return lambda x: poly(np.asarray(x, dtype=np.float64))

    if fn == "legendre":
        deg = min(max(0, ord_i - 1), n - 1)
        poly = Legendre.fit(xs, ys, deg=deg, domain=[xmin, xmax])
        return lambda x: poly(np.asarray(x, dtype=np.float64))

    # spline3: order=1 in IRAF is 1 cubic segment (cubic polynomial); order=k is k segments
    if ord_i >= 2 and n >= ord_i + 4:
        knots = np.linspace(xs[0], xs[-1], ord_i + 1)[1:-1]
        try:
            spl = LSQUnivariateSpline(xs, ys, knots, k=3)
            return lambda x: spl(np.asarray(x, dtype=np.float64))
        except Exception:
            pass

    deg = min(3, n - 1)
    coeffs = np.polyfit(xs, ys, deg=deg)
    return lambda x: np.polyval(coeffs, np.asarray(x, dtype=np.float64))


def _find_spatial_apertures(prof, napert):
    """Locate 1 or 2 positive spectral peaks along spatial axis (left-to-right)."""
    nx = len(prof)
    bkg = float(np.nanmedian(prof))
    clean = np.where(np.isfinite(prof), prof - bkg, -np.inf)

    if napert == 2:
        mid = nx // 2
        left_slice = clean[8:max(9, mid - 4)]
        right_slice = clean[min(nx - 9, mid + 4):nx - 8]
        x1 = 8 + int(np.argmax(left_slice))
        x2 = min(nx - 9, mid + 4) + int(np.argmax(right_slice))
        return sorted([float(x1), float(x2)])

    x1 = 8 + int(np.argmax(clean[8:max(9, nx - 8)]))
    return [float(x1)]


def _compute_aperture_limits(prof, x_center, spec_aperture, llimit, ulimit):
    """Compute adaptive aperture bounds (ap_low, ap_high) relative to x_center."""
    llim = float(llimit)
    ulim = float(ulimit)
    if str(spec_aperture).strip().upper() == "INDEF":
        return llim, ulim

    ylevel = float(spec_aperture)
    nx = len(prof)
    xc_i = int(np.clip(round(x_center), 0, nx - 1))

    # Local continuum outside expected trace
    w1 = max(0, int(round(x_center + llim)) - 12)
    w2 = min(nx, int(round(x_center + ulim)) + 13)
    local_vals = prof[w1:w2]
    local_bkg = float(np.nanpercentile(local_vals[np.isfinite(local_vals)], 20)) if np.any(np.isfinite(local_vals)) else 0.0
    peak_val = float(prof[xc_i] - local_bkg)
    if not np.isfinite(peak_val) or peak_val <= 0:
        return max(-5.0, llim), min(5.0, ulim)

    thresh = local_bkg + ylevel * peak_val

    ap_low = llim
    max_left = int(abs(min(0.0, llim)))
    for d in range(1, max_left + 1):
        ix = xc_i - d
        if ix < 0 or not np.isfinite(prof[ix]):
            ap_low = -float(d - 1)
            break
        if prof[ix] <= thresh:
            prev = prof[ix + 1] if ix + 1 < nx else thresh
            denom = prev - prof[ix]
            frac = (prev - thresh) / denom if denom > 0 else 0.5
            ap_low = -(float(d - 1) + np.clip(frac, 0.0, 1.0))
            break

    ap_high = ulim
    max_right = int(max(0.0, ulim))
    for d in range(1, max_right + 1):
        ix = xc_i + d
        if ix >= nx or not np.isfinite(prof[ix]):
            ap_high = float(d - 1)
            break
        if prof[ix] <= thresh:
            prev = prof[ix - 1] if ix - 1 >= 0 else thresh
            denom = prev - prof[ix]
            frac = (prev - thresh) / denom if denom > 0 else 0.5
            ap_high = float(d - 1) + np.clip(frac, 0.0, 1.0)
            break

    return max(llim, min(-1.0, ap_low)), min(ulim, max(1.0, ap_high))


def _confirm_apertures_interactively(data, prof, centers, ap_limits, bg_ranges, title):
    """Allow interactive review/override of aperture centers via Matplotlib ('j' or 'q')."""
    fig, (ax_img, ax_prof) = plt.subplots(1, 2, figsize=(11, 5))
    zscale = ZScaleInterval()
    finite = data[np.isfinite(data)]
    vmin, vmax = zscale.get_limits(finite) if finite.size else (0.0, 1.0)
    ax_img.imshow(data, origin="lower", cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
    ax_img.set_title("2D Spectrum (Dispersion=Y)")

    xs = np.arange(len(prof))
    ax_prof.plot(xs, prof, color="black", lw=1)
    ax_prof.set_title(f"{title} | Press 'j' on trace to move nearest aperture, 'q' to accept")
    ax_prof.set_xlabel("Spatial Pixel (X)")

    artists = []

    def _redraw():
        for art in artists:
            art.remove()
        artists.clear()
        for idx, (xc, (lo, hi)) in enumerate(zip(centers, ap_limits), start=1):
            artists.append(ax_img.axvline(xc, color="lime", lw=1.2, ls="--"))
            artists.append(ax_prof.axvline(xc, color="lime", lw=1.2, label=f"Ap{idx}={xc:.1f}"))
            artists.append(ax_prof.axvspan(xc + lo, xc + hi, color="lime", alpha=0.18))
            for r1, r2 in bg_ranges:
                artists.append(ax_prof.axvspan(xc + r1, xc + r2, color="orange", alpha=0.15))
        ax_prof.set_xlim(max(0, min(centers) - 60), min(len(prof) - 1, max(centers) + 60))
        fig.canvas.draw_idle()

    _redraw()

    def on_key(event):
        if event.key == "q":
            plt.close(fig)
            return
        if event.key == "j" and event.inaxes in (ax_img, ax_prof) and event.xdata is not None:
            new_x = float(event.xdata)
            nearest = int(np.argmin([abs(c - new_x) for c in centers]))
            centers[nearest] = new_x
            print(f"  Updated Ap {nearest + 1} center -> x={new_x:.2f}")
            _redraw()

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
    return sorted(centers)


def _trace_aperture(data, x_init, func="spline3", order=1):
    """Trace spatial center x(y) along dispersion axis y in 32-row chunks."""
    ny, nx = data.shape
    step = max(16, ny // 32)
    ys_mid, xs_fit = [], []
    x_cur = float(x_init)

    # Trace outward from middle upward and middle downward so faint ends lock smoothly
    mid_bin = (ny // 2) // step
    bins = list(range(0, ny, step))
    for direction in (1, -1):
        x_cur = float(x_init)
        indices = range(mid_bin, len(bins)) if direction == 1 else range(mid_bin - 1, -1, -1)
        for bi in indices:
            y0 = bins[bi]
            y1 = min(ny, y0 + step)
            chunk = np.nanmedian(data[y0:y1, :], axis=0)
            c1 = max(0, int(round(x_cur)) - 8)
            c2 = min(nx, int(round(x_cur)) + 9)
            if c2 - c1 < 3:
                continue
            sub = chunk[c1:c2]
            if not np.any(np.isfinite(sub)):
                continue
            bkg = float(np.nanpercentile(sub[np.isfinite(sub)], 20))
            wt = np.maximum(np.nan_to_num(sub - bkg, nan=0.0), 0.0)
            tot = float(np.sum(wt))
            if tot > 0:
                cols = np.arange(c1, c2, dtype=np.float64)
                xc = float(np.sum(cols * wt) / tot)
                if abs(xc - x_cur) <= 5.0:
                    x_cur = xc
                    ys_mid.append(0.5 * (y0 + y1 - 1))
                    xs_fit.append(xc)

    if len(ys_mid) < 3:
        return np.full(ny, float(x_init), dtype=np.float64)

    ys_arr = np.asarray(ys_mid, dtype=np.float64)
    xs_arr = np.asarray(xs_fit, dtype=np.float64)
    # Clip trace outliers around initial polynomial
    keep = ~sigma_clip(xs_arr - np.median(xs_arr), sigma=3.0).mask
    if np.count_nonzero(keep) >= 3:
        ys_arr, xs_arr = ys_arr[keep], xs_arr[keep]

    fit_fn = _fit_1d_curve(ys_arr, xs_arr, func=func, order=order, xmin=0.0, xmax=float(ny - 1))
    trace = np.clip(fit_fn(np.arange(ny, dtype=np.float64)), 1.0, float(nx - 2))
    return trace


def _extract_along_trace(data, traces, ap_limits, bg_ranges, eff_gain, readnoise, do_bg=True):
    """Extract 1D spectra, background, and sigma arrays along traced apertures."""
    ny, nx = data.shape
    napert = len(traces)
    spec = np.zeros((napert, ny), dtype=np.float64)
    bkg_arr = np.zeros((napert, ny), dtype=np.float64)
    sig_arr = np.zeros((napert, ny), dtype=np.float64)

    for ap_i, (trace, (ap_low, ap_high)) in enumerate(zip(traces, ap_limits)):
        for y in range(ny):
            xc = trace[y]
            a_left = max(-0.5, xc + ap_low)
            a_right = min(nx - 0.5, xc + ap_high)
            if a_right <= a_left:
                continue

            c_start = max(0, int(np.floor(a_left + 0.5)))
            c_end = min(nx - 1, int(np.floor(a_right + 0.5)))
            cols = np.arange(c_start, c_end + 1, dtype=np.float64)
            # Fractional pixel coverage for pixel j spanning [j - 0.5, j + 0.5]
            left_edge = np.maximum(cols - 0.5, a_left)
            right_edge = np.minimum(cols + 0.5, a_right)
            weights = np.clip(right_edge - left_edge, 0.0, 1.0)

            pix_vals = data[y, c_start:c_end + 1]
            valid_pix = np.isfinite(pix_vals)
            weights = np.where(valid_pix, weights, 0.0)
            pix_vals = np.where(valid_pix, pix_vals, 0.0)

            bkg_at_cols = np.zeros_like(cols)
            bkg_var = 0.0
            if do_bg and bg_ranges:
                bg_cols_list, bg_vals_list = [], []
                for r1, r2 in bg_ranges:
                    b1 = max(0, int(np.ceil(xc + r1)))
                    b2 = min(nx - 1, int(np.floor(xc + r2)))
                    if b2 >= b1:
                        bc = np.arange(b1, b2 + 1, dtype=np.float64)
                        bv = data[y, b1:b2 + 1]
                        ok = np.isfinite(bv)
                        if np.any(ok):
                            bg_cols_list.append(bc[ok])
                            bg_vals_list.append(bv[ok])
                if bg_cols_list:
                    bg_x = np.concatenate(bg_cols_list)
                    bg_v = np.concatenate(bg_vals_list)
                    if len(bg_v) >= 4:
                        clipped = sigma_clip(bg_v, sigma=3.0)
                        ok_c = ~clipped.mask
                        if np.count_nonzero(ok_c) >= 3:
                            bg_x, bg_v = bg_x[ok_c], bg_v[ok_c]
                    if len(bg_v) >= 3 and len(np.unique(bg_x)) >= 2:
                        slope, intercept = np.polyfit(bg_x - xc, bg_v, deg=1)
                        bkg_at_cols = intercept + slope * (cols - xc)
                        resid = bg_v - (intercept + slope * (bg_x - xc))
                        bkg_var = float(np.var(resid))
                    else:
                        med_b = float(np.median(bg_v))
                        bkg_at_cols = np.full_like(cols, med_b)
                        bkg_var = float(np.var(bg_v))

            flux = float(np.sum(weights * (pix_vals - bkg_at_cols)))
            bkg_sum = float(np.sum(weights * bkg_at_cols))
            n_eff = float(np.sum(weights ** 2))
            var = max(flux, 0.0) / eff_gain + n_eff * (bkg_var + (readnoise / eff_gain) ** 2)

            spec[ap_i, y] = flux
            bkg_arr[ap_i, y] = bkg_sum
            sig_arr[ap_i, y] = np.sqrt(max(0.0, var))

    return spec, bkg_arr, sig_arr


def _parse_id_file(id_path):
    """Parse IRAF identify database file into {aperture_num: dict}."""
    blocks = {}
    cur = None
    reading_features = False
    reading_coeffs = False
    n_feat_rem = 0
    n_coeff_rem = 0

    with open(id_path, "r") as f:
        for raw_ln in f:
            ln = raw_ln.strip()
            if not ln or ln.startswith("#"):
                continue
            toks = ln.split()
            if toks[0] == "begin":
                cur = {
                    "aperture": 1,
                    "aplow": 0.0,
                    "aphigh": 0.0,
                    "features": [],
                    "function": "spline3",
                    "order": 1,
                    "coefficients": [],
                }
                reading_features = False
                reading_coeffs = False
                continue
            if cur is None:
                continue

            if reading_features:
                if len(toks) >= 4:
                    cur["features"].append((float(toks[0]), float(toks[1]), float(toks[2]), float(toks[3])))
                n_feat_rem -= 1
                if n_feat_rem <= 0:
                    reading_features = False
                continue

            if reading_coeffs:
                cur["coefficients"].append(float(toks[0]))
                n_coeff_rem -= 1
                if n_coeff_rem <= 0:
                    reading_coeffs = False
                continue

            key = toks[0]
            if key == "aperture":
                cur["aperture"] = int(toks[1])
                blocks[cur["aperture"]] = cur
            elif key == "aplow":
                cur["aplow"] = float(toks[1])
            elif key == "aphigh":
                cur["aphigh"] = float(toks[1])
            elif key == "function":
                cur["function"] = toks[1]
            elif key == "order":
                cur["order"] = int(float(toks[1]))
            elif key == "features":
                n_feat_rem = int(toks[1])
                reading_features = n_feat_rem > 0
            elif key == "coefficients":
                n_coeff_rem = int(toks[1])
                reading_coeffs = n_coeff_rem > 0

    return blocks


def _get_aperture_1d(arr, ap_idx):
    """Extract 1D spectrum for 0-based aperture ap_idx from 1D, 2D, or 3D IRAF multispec array."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return arr[min(ap_idx, arr.shape[0] - 1)]
    if arr.ndim == 3:
        return arr[0, min(ap_idx, arr.shape[1] - 1)]
    raise ValueError(f"Unexpected spectrum array dimensionality: {arr.shape}")


def _estimate_shift_xcorr(ref_spec, sci_spec, max_shift=60):
    """Estimate pixel shift (sci_x = ref_x + delta) via normalized cross-correlation."""
    r = np.nan_to_num(ref_spec, nan=0.0) - np.nanmedian(ref_spec)
    s = np.nan_to_num(sci_spec, nan=0.0) - np.nanmedian(sci_spec)
    rn = np.linalg.norm(r)
    sn = np.linalg.norm(s)
    if rn == 0 or sn == 0:
        return 0.0

    n = len(r)
    best_lag = 0
    best_cc = -np.inf
    lags = range(-max_shift, max_shift + 1)
    scores = {}
    for lag in lags:
        if lag >= 0:
            a, b = r[:n - lag], s[lag:]
        else:
            a, b = r[-lag:], s[:n + lag]
        cc = float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
        scores[lag] = cc
        if cc > best_cc:
            best_cc = cc
            best_lag = lag

    if -max_shift < best_lag < max_shift:
        y_m, y_0, y_p = scores[best_lag - 1], scores[best_lag], scores[best_lag + 1]
        denom = y_m - 2.0 * y_0 + y_p
        if denom < 0:
            return float(best_lag) + 0.5 * (y_m - y_p) / denom
    return float(best_lag)


def _recenter_arc_line(arc_1d, x_guess, fwidth):
    """Fit 1D Gaussian peak around 0-indexed x_guess; return refined 0-indexed center or None."""
    nx = len(arc_1d)
    hw = max(4, int(round(1.5 * fwidth)))
    x1 = max(0, int(round(x_guess)) - hw)
    x2 = min(nx, int(round(x_guess)) + hw + 1)
    if x2 - x1 < 5:
        return None
    xs = np.arange(x1, x2, dtype=np.float64)
    ys = arc_1d[x1:x2]
    if not np.all(np.isfinite(ys)):
        return None
    bkg = float(np.percentile(ys, 20))
    amp = float(np.max(ys) - bkg)
    noise = float(np.std(ys[ys <= np.median(ys)])) + 1e-6
    if amp <= 3.0 * noise:
        return None

    c0 = float(xs[np.argmax(ys)])
    if abs(c0 - x_guess) > hw * 0.8:
        return None

    def gauss(x, a, c, s, b):
        return a * np.exp(-0.5 * ((x - c) / s) ** 2) + b

    try:
        popt, _ = curve_fit(
            gauss,
            xs,
            ys,
            p0=[amp, c0, max(1.0, fwidth / 2.3548), bkg],
            bounds=([0.0, float(x1), 0.4, -np.inf], [np.inf, float(x2 - 1), float(hw), np.inf]),
            maxfev=1000,
        )
        return float(popt[1])
    except Exception:
        return c0


def _reidentify_and_fit(repo_arc_1d, sci_arc_1d, id_block, ap_num):
    """Reidentify LampRepo arc lines in sci_arc_1d and fit wavelength(pixel_1based)."""
    nx = len(sci_arc_1d)
    features = id_block["features"]
    func = id_block.get("function", "spline3")
    order = id_block.get("order", 1)

    delta_pix = _estimate_shift_xcorr(repo_arc_1d, sci_arc_1d)
    matched_pix = []
    matched_wave = []

    for ref_pix_1b, _fit_w, true_w, fw in features:
        guess_0b = (ref_pix_1b - 1.0) + delta_pix
        refined_0b = _recenter_arc_line(sci_arc_1d, guess_0b, fw)
        if refined_0b is not None:
            matched_pix.append(refined_0b + 1.0)  # IRAF 1-based pixel convention
            matched_wave.append(true_w)

    n_tot = len(features)
    n_ok = len(matched_pix)

    if n_ok >= 4:
        px = np.asarray(matched_pix, dtype=np.float64)
        wv = np.asarray(matched_wave, dtype=np.float64)
        for _ in range(2):
            fn = _fit_1d_curve(px, wv, func=func, order=order, xmin=1.0, xmax=float(nx))
            resid = wv - fn(px)
            if len(resid) > 4:
                mad = 1.4826 * np.median(np.abs(resid - np.median(resid)))
                keep = np.abs(resid) <= max(3.0 * mad, 1.0)
                if np.count_nonzero(keep) >= 4 and np.count_nonzero(keep) < len(px):
                    px, wv = px[keep], wv[keep]
                else:
                    break
        fn = _fit_1d_curve(px, wv, func=func, order=order, xmin=1.0, xmax=float(nx))
        rms = float(np.sqrt(np.mean((wv - fn(px)) ** 2)))
        print(f"  Ap {ap_num} reidentify: matched {len(px)}/{n_tot} lines, shift={delta_pix:+.2f} px, RMS={rms:.3f} A")
        fitted_features = [(float(p), float(fn(p)), float(w), 4.0) for p, w in zip(px, wv)]
        return fn, fitted_features, rms

    # Fallback: refit LampRepo (pix + delta_pix, true_wave) directly
    print(f"WARNING: Ap {ap_num} matched only {n_ok}/{n_tot} arc lines; falling back to shifted LampRepo solution (shift={delta_pix:+.2f} px).")
    px_fb = np.asarray([f[0] + delta_pix for f in features], dtype=np.float64)
    wv_fb = np.asarray([f[2] for f in features], dtype=np.float64)
    fn = _fit_1d_curve(px_fb, wv_fb, func=func, order=order, xmin=1.0, xmax=float(nx))
    rms = float(np.sqrt(np.mean((wv_fb - fn(px_fb)) ** 2))) if len(px_fb) else 0.0
    fitted_features = [(float(p), float(fn(p)), float(w), 4.0) for p, w in zip(px_fb, wv_fb)]
    return fn, fitted_features, rms


def _write_id_file(id_path, arc_name, ap_entries):
    """Write IRAF identify database file for reidentified arc apertures."""
    with open(id_path, "w") as f:
        for ap_num, aplow, aphigh, func, order, feats, nx in ap_entries:
            f.write(f"begin\tidentify {arc_name} - Ap {ap_num}\n")
            f.write(f"\tid\t{arc_name}\n")
            f.write("\ttask\treidentify\n")
            f.write(f"\timage\t{arc_name} - Ap {ap_num}\n")
            f.write(f"\taperture\t{ap_num}\n")
            f.write(f"\taplow\t{aplow:.2f}\n")
            f.write(f"\taphigh\t{aphigh:.2f}\n")
            f.write("\tunits\tAngstroms\n")
            f.write(f"\tfeatures\t{len(feats)}\n")
            for p, fw_fit, tw, fwid in feats:
                f.write(f"\t        {p:8.2f} {fw_fit:11.4f} {tw:11.4f}   {fwid:.1f} 1 1 \n")
            f.write(f"\tfunction {func}\n")
            f.write(f"\torder {order}\n")
            f.write("\tsample *\n")
            f.write("\tnaverage 1\n")
            f.write("\tniterate 0\n")
            f.write("\tlow_reject 3.\n")
            f.write("\thigh_reject 3.\n")
            f.write("\tgrow 0.\n\n")


def _resample_to_linear(wave_raw, bands_2d, w_lin):
    """Resample (nbands, npix) spectrum from monotonic (increasing or decreasing) wave_raw onto w_lin."""
    order = np.argsort(wave_raw)
    w_sorted = wave_raw[order]
    out = np.zeros((bands_2d.shape[0], len(w_lin)), dtype=np.float64)
    for bi in range(bands_2d.shape[0]):
        y_sorted = bands_2d[bi, order]
        try:
            cs = CubicSpline(w_sorted, y_sorted, extrapolate=True)
            out[bi] = cs(w_lin)
        except Exception:
            out[bi] = np.interp(w_lin, w_sorted, y_sorted)
    return out


def _apply_multispec_wcs(hdr, specs_meta, npts):
    """Attach standard IRAF equispec (1 aperture) or multispec (N apertures) WCS headers."""
    hdr = hdr.copy()
    hdr.pop("BSCALE", None)
    hdr.pop("BZERO", None)
    hdr["WCSDIM"] = 3
    hdr["BANDID1"] = "spectrum - background fit, weights none, clean no"
    hdr["BANDID2"] = "background - background fit"
    hdr["BANDID3"] = "sigma - background fit, weights none, clean no"

    for ap_num, w1, dw, aplow, aphigh in specs_meta:
        hdr[f"APNUM{ap_num}"] = f"{ap_num} {ap_num} {aplow:.2f} {aphigh:.2f}"

    if len(specs_meta) == 1:
        _, w1, dw, _, _ = specs_meta[0]
        hdr["CTYPE1"] = "LINEAR"
        hdr["CTYPE2"] = "LINEAR"
        hdr["CTYPE3"] = "LINEAR"
        hdr["CRVAL1"] = float(w1)
        hdr["CRPIX1"] = 1.0
        hdr["CDELT1"] = float(dw)
        hdr["CD1_1"] = float(dw)
        hdr["CD2_2"] = 1.0
        hdr["CD3_3"] = 1.0
        hdr["LTM1_1"] = 1.0
        hdr["LTM2_2"] = 1.0
        hdr["LTM3_3"] = 1.0
        hdr["WAT0_001"] = "system=equispec"
        hdr["WAT1_001"] = "wtype=linear label=Wavelength units=Angstroms"
        hdr["WAT2_001"] = "wtype=linear"
        hdr["WAT3_001"] = "wtype=linear"
        return hdr

    hdr["CTYPE1"] = "MULTISPE"
    hdr["CTYPE2"] = "MULTISPE"
    hdr["CTYPE3"] = "LINEAR"
    hdr["CD1_1"] = 1.0
    hdr["CD2_2"] = 1.0
    hdr["CD3_3"] = 1.0
    hdr["LTM1_1"] = 1.0
    hdr["LTM2_2"] = 1.0
    hdr["LTM3_3"] = 1.0
    hdr["WAT0_001"] = "system=multispec"
    hdr["WAT1_001"] = "wtype=multispec label=Wavelength units=Angstroms"
    hdr["WAT3_001"] = "wtype=linear"

    spec_chunks = [
        f'spec{ap_num} = "{ap_num} {ap_num} 0 {w1:.6f} {dw:.6f} {npts} 0. {aplow:.2f} {aphigh:.2f}"'
        for ap_num, w1, dw, aplow, aphigh in specs_meta
    ]
    wat2_full = "wtype=multispec " + " ".join(spec_chunks)
    # Split into <=68-char cards without trailing spaces (FITS strips trailing spaces on read)
    cards = []
    pos = 0
    while pos < len(wat2_full):
        end = min(len(wat2_full), pos + 68)
        if end < len(wat2_full):
            while end > pos and wat2_full[end - 1] == " ":
                end -= 1
            if end == pos:
                end = min(len(wat2_full), pos + 68)
        cards.append(wat2_full[pos:end])
        pos = end
    for card_idx, chunk in enumerate(cards, start=1):
        hdr[f"WAT2_{card_idx:03d}"] = chunk
    return hdr


def _read_spec_wcs(hdr, napert, npts):
    """Recover per-aperture (w1, dw, aplow, aphigh) linear wavelength grids from equispec/multispec header."""
    wat0 = str(hdr.get("WAT0_001", "")).lower()
    if "multispec" in wat0:
        wat2 = "".join(
            str(hdr[k]) for k in sorted(k for k in hdr.keys() if k.startswith("WAT2_"))
        )
        specs = []
        import re
        for m in re.finditer(r'spec(\d+)\s*=\s*"([^"]+)"', wat2):
            toks = m.group(2).split()
            ap_num = int(toks[0])
            w1 = float(toks[3])
            dw = float(toks[4])
            aplow = float(toks[7]) if len(toks) > 7 else 0.0
            aphigh = float(toks[8]) if len(toks) > 8 else 0.0
            specs.append((ap_num, w1, dw, aplow, aphigh))
        if specs:
            return sorted(specs, key=lambda item: item[0])

    w1 = float(hdr.get("CRVAL1", 1.0))
    dw = float(hdr.get("CDELT1", hdr.get("CD1_1", 1.0)))
    crpix = float(hdr.get("CRPIX1", 1.0))
    w1 = w1 + (1.0 - crpix) * dw
    specs = []
    for ap_num in range(1, napert + 1):
        ap_vals = str(hdr.get(f"APNUM{ap_num}", f"{ap_num} {ap_num} 0 0")).split()
        aplow = float(ap_vals[2]) if len(ap_vals) >= 3 else 0.0
        aphigh = float(ap_vals[3]) if len(ap_vals) >= 4 else 0.0
        specs.append((ap_num, w1, dw, aplow, aphigh))
    return specs


def _scombine_median_scaled(spec_paths, out_path):
    """Pure-Python equivalent of iraf.scombine(combine='average', scale='median')."""
    if not spec_paths:
        raise ValueError("No spectra provided to scombine.")

    loaded = []
    ref_hdr = None
    total_ncombine = 0
    for path in spec_paths:
        with fits.open(path) as hdul:
            arr = np.asarray(hdul[0].data, dtype=np.float64)
            hdr = hdul[0].header.copy()
        if arr.ndim == 2:
            arr = arr[None, :, :]
        elif arr.ndim == 1:
            arr = arr[None, None, :]
        if ref_hdr is None:
            ref_hdr = hdr
        total_ncombine += int(hdr.get("NCOMBINE", 1))
        specs_meta = _read_spec_wcs(hdr, arr.shape[1], arr.shape[2])
        loaded.append((arr, specs_meta))

    napert = loaded[0][0].shape[1]
    n_bands = loaded[0][0].shape[0]
    npts = loaded[0][0].shape[2]

    out_arr = np.zeros((n_bands, napert, npts), dtype=np.float64)
    out_meta = []

    for ap_i in range(napert):
        w_starts, w_ends, dws = [], [], []
        for arr, metas in loaded:
            _, w1, dw, _, _ = metas[ap_i]
            w_starts.append(w1)
            w_ends.append(w1 + (arr.shape[2] - 1) * dw)
            dws.append(dw)

        w_min = max(w_starts)
        w_max = min(w_ends)
        if w_max <= w_min:
            w_min = min(w_starts)
            w_max = max(w_ends)
        w_grid = np.linspace(w_min, w_max, npts)
        dw_out = (w_max - w_min) / max(1, npts - 1)

        interp_specs = []
        medians = []
        for arr, metas in loaded:
            _, w1, dw, _, _ = metas[ap_i]
            w_in = w1 + np.arange(arr.shape[2], dtype=np.float64) * dw
            resamp = _resample_to_linear(w_in, arr[:, ap_i, :], w_grid)
            interp_specs.append(resamp)
            med = float(np.nanmedian(resamp[0]))
            medians.append(med)

        medians = np.asarray(medians, dtype=np.float64)
        mean_med = float(np.nanmean(medians))
        scales = np.where(np.isfinite(medians) & (medians != 0), mean_med / medians, 1.0)
        scaled = np.asarray([sp * sc for sp, sc in zip(interp_specs, scales)], dtype=np.float64)
        out_arr[0, ap_i] = np.nanmean(scaled[:, 0, :], axis=0)
        if n_bands > 1:
            out_arr[1, ap_i] = np.nanmean(scaled[:, 1, :], axis=0)
        if n_bands > 2:
            # Propagate error of the mean across scaled frames
            out_arr[2, ap_i] = np.sqrt(np.nansum(scaled[:, 2, :] ** 2, axis=0)) / len(spec_paths)

        _, _, _, aplow, aphigh = loaded[0][1][ap_i]
        out_meta.append((ap_i + 1, w_min, dw_out, aplow, aphigh))

    out_hdr = _apply_multispec_wcs(ref_hdr, out_meta, npts)
    out_hdr["NCOMBINE"] = total_ncombine
    out_hdr.add_history(f"scombine (Python): average, scale=median, n={len(spec_paths)}")
    fits.writeto(out_path, out_arr.astype(np.float32), out_hdr, overwrite=True)


def SpectralExtraction_subrout(PC):
    """Task 6S: Extract 1D spectra, extract Argon arcs, reidentify, dispcor, and scombine."""
    directories = LoadDirectories(PC, CONF=False)
    bg_ranges = _parse_background_ranges(PC.BACKGROUND)
    dispaxis = int(PC.DISPAXIS)

    for night in directories:
        print(f"Working on night: {night}")
        night_out = os.path.join(PC.MOTHERDIR, PC.OUTDIR, night)
        spec_list_path = os.path.join(night_out, "Spectrastoextract_Argon_BandFilter.txt")
        if not os.path.isfile(spec_list_path):
            print(f"Could not find {spec_list_path}. Skipping {night}.")
            continue

        img2argon, img2filt, all_imgs = {}, {}, []
        with open(spec_list_path, "r") as f:
            for ln in f:
                toks = ln.rstrip().split()
                if len(toks) < 3:
                    continue
                img2argon[toks[0]] = toks[1]
                img2filt[toks[0]] = toks[2]
                all_imgs.append(toks[0])

        filt2finalspecs = {filt: [] for filt in set(img2filt.values())}
        db_dir = os.path.join(night_out, "database")
        os.makedirs(db_dir, exist_ok=True)

        for img in all_imgs:
            print(f"Working on image {night}/{img}")
            stem = os.path.splitext(img)[0]
            leftover = glob.glob(os.path.join(night_out, stem + "_*.fits")) + glob.glob(
                os.path.join(night_out, stem + ".ms.fits")
            )
            if leftover:
                left_dir = os.path.join(night_out, "Leftover")
                os.makedirs(left_dir, exist_ok=True)
                for lft in leftover:
                    shutil.move(lft, os.path.join(left_dir, os.path.basename(lft)))

            img_path = os.path.join(night_out, img)
            with fits.open(img_path) as hdul:
                raw_data = np.asarray(hdul[0].data, dtype=np.float64)
                hdr = hdul[0].header.copy()

            data = raw_data if dispaxis == 2 else raw_data.T
            ncomb = int(hdr.get("NCOMBINE", 1))
            if "NDRS" not in hdr:
                print(f"WARNING: NDRS header missing in {img}; assuming NDRS=2.")
            ndrs = int(hdr.get("NDRS", 2))
            eff_gain = PC.EPADU * ncomb * max(1, ndrs - 1)
            print(f"  EffectiveGain = {eff_gain:.2f} (EPADU={PC.EPADU}, NCOMBINE={ncomb}, NDRS={ndrs})")

            filt = img2filt[img]
            napert = 2 if filt in ("GHKX", "GYJX") else 1
            if napert == 2:
                print("Tracing 2 apertures. Left aperture should be 1 and right aperture should be 2.")

            ny, nx = data.shape
            prof = np.nanmedian(data[ny // 4:(3 * ny) // 4, :], axis=0)
            centers = _find_spatial_apertures(prof, napert)
            ap_limits = [
                _compute_aperture_limits(prof, xc, PC.SPECAPERTURE, PC.SPECAPERTURE_LLIMIT, PC.SPECAPERTURE_ULIMIT)
                for xc in centers
            ]

            if is_interactive(PC):
                centers = _confirm_apertures_interactively(data, prof, centers, ap_limits, bg_ranges, f"{night}/{img}")
                ap_limits = [
                    _compute_aperture_limits(prof, xc, PC.SPECAPERTURE, PC.SPECAPERTURE_LLIMIT, PC.SPECAPERTURE_ULIMIT)
                    for xc in centers
                ]

            traces = [
                _trace_aperture(data, xc, func=PC.TRACEFUNC, order=PC.TRACEORDER)
                for xc in centers
            ]
            for ap_i, (xc, (lo, hi)) in enumerate(zip(centers, ap_limits), start=1):
                print(f"  Ap {ap_i}: center_x={xc:.2f}, limits=[{lo:.2f}, {hi:.2f}]")

            sci_spec, sci_bkg, sci_sig = _extract_along_trace(
                data, traces, ap_limits, bg_ranges, eff_gain, PC.READNOISE, do_bg=True
            )

            # Extract Argon arc along exact science traces without recentering, retracing, or background subtraction
            argon_path = os.path.join(PC.MOTHERDIR, night, img2argon[img])
            with fits.open(argon_path) as ah:
                arc_2d = np.asarray(ah[0].data, dtype=np.float64)
                arc_hdr = ah[0].header.copy()
            arc_2d = arc_2d if dispaxis == 2 else arc_2d.T
            arc_spec, _, _ = _extract_along_trace(
                arc_2d, traces, ap_limits, [], eff_gain, PC.READNOISE, do_bg=False
            )

            arc_out_name = f"{stem}_arc.fits"
            arc_out_path = os.path.join(night_out, arc_out_name)
            arc_hdr.pop("BSCALE", None)
            arc_hdr.pop("BZERO", None)
            arc_save = arc_spec[0] if napert == 1 else arc_spec
            fits.writeto(arc_out_path, arc_save.astype(np.float32), arc_hdr, overwrite=True)

            ms_name = f"{stem}.ms.fits"
            ms_path = os.path.join(night_out, ms_name)
            ms_cube = np.stack([sci_spec, sci_bkg, sci_sig], axis=0)
            ms_hdr = hdr.copy()
            ms_hdr.pop("BSCALE", None)
            ms_hdr.pop("BZERO", None)
            ms_hdr["REFSPEC1"] = arc_out_name
            for ap_i, (xc, (lo, hi)) in enumerate(zip(centers, ap_limits), start=1):
                ms_hdr[f"APNUM{ap_i}"] = f"{ap_i} {ap_i} {xc + lo + 1.0:.2f} {xc + hi + 1.0:.2f}"
            fits.writeto(ms_path, ms_cube.astype(np.float32), ms_hdr, overwrite=True)

            # Reidentify against LampRepo and apply dispersion correction (dispcor)
            repo_fits = os.path.join(night_out, f"RepoArgon_{filt}.fits")
            repo_id = os.path.join(db_dir, f"idRepoArgon_{filt}")
            if not os.path.isfile(repo_fits) or not os.path.isfile(repo_id):
                raise FileNotFoundError(
                    f"Missing RepoArgon files for {filt} in {night_out}; run Task 5 or copy LampRepo files."
                )

            repo_data = fits.getdata(repo_fits)
            id_blocks = _parse_id_file(repo_id)

            wc_cube = np.zeros_like(ms_cube, dtype=np.float64)
            specs_meta = []
            id_entries = []

            for ap_i in range(napert):
                ap_num = ap_i + 1
                if ap_num not in id_blocks:
                    raise KeyError(f"Aperture {ap_num} missing from {repo_id}")
                repo_1d = _get_aperture_1d(repo_data, ap_i)
                sci_arc_1d = arc_spec[ap_i]
                disp_fn, fitted_feats, rms = _reidentify_and_fit(repo_1d, sci_arc_1d, id_blocks[ap_num], ap_num)

                pix_1b = np.arange(1.0, ny + 1.0, dtype=np.float64)
                wave_raw = disp_fn(pix_1b)
                w_min = float(min(wave_raw[0], wave_raw[-1]))
                w_max = float(max(wave_raw[0], wave_raw[-1]))
                w_lin = np.linspace(w_min, w_max, ny)
                dw = (w_max - w_min) / max(1, ny - 1)

                wc_cube[:, ap_i, :] = _resample_to_linear(wave_raw, ms_cube[:, ap_i, :], w_lin)
                xc = centers[ap_i]
                lo, hi = ap_limits[ap_i]
                specs_meta.append((ap_num, w_min, dw, xc + lo + 1.0, xc + hi + 1.0))
                id_entries.append(
                    (
                        ap_num,
                        xc + lo + 1.0,
                        xc + hi + 1.0,
                        id_blocks[ap_num].get("function", "spline3"),
                        id_blocks[ap_num].get("order", 1),
                        fitted_feats,
                        ny,
                    )
                )

            _write_id_file(os.path.join(db_dir, f"id{stem}_arc"), f"{stem}_arc", id_entries)

            wc_name = f"{stem}_wc.ms.fits"
            wc_path = os.path.join(night_out, wc_name)
            wc_hdr = _apply_multispec_wcs(ms_hdr, specs_meta, ny)
            wc_hdr.add_history("dispcor (Python): linearized wavelength calibration from LampRepo")
            fits.writeto(wc_path, wc_cube.astype(np.float32), wc_hdr, overwrite=True)

            filt2finalspecs[filt].append(wc_name)
            print(f"  Saved wavelength-calibrated spectrum: {wc_name}")

        for filt, wc_list in filt2finalspecs.items():
            if not wc_list:
                continue
            list_fname = os.path.join(night_out, f"FinalwcSpectralistin_{filt}.txt")
            with open(list_fname, "w") as foo:
                foo.write(" \n".join(wc_list) + " \n")
            print(f"List of final spectra in {list_fname}")

            if str(PC.SCOMBINE).strip().upper() == "YES":
                avg_name = f"{filt}_avg_{wc_list[0]}"
                avg_path = os.path.join(night_out, avg_name)
                try:
                    _scombine_median_scaled([os.path.join(night_out, p) for p in wc_list], avg_path)
                    print(f"Averaged {len(wc_list)} spectra (scale='median') -> {avg_name}")
                except Exception as exc:
                    print(f"ERROR: Could not scombine spectra in {list_fname}: {exc}")

    print("All nights over...")
