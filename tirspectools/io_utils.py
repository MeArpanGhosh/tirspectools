import os
import warnings
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clip
from astropy.visualization import ZScaleInterval
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt


def parse_section(sec_str):
    """Parse IRAF section '[x1:x2,y1:y2]' into Python slices (yslice, xslice)."""
    xpart, ypart = sec_str.strip().strip("[]").strip().split(",")
    x1, x2 = (int(v.strip()) for v in xpart.split(":"))
    y1, y2 = (int(v.strip()) for v in ypart.split(":"))
    return slice(max(0, y1 - 1), y2), slice(max(0, x1 - 1), x2)


def _prepare_float_header(hdr):
    """Strip integer scaling keywords before writing float32 FITS output."""
    out = hdr.copy()
    out.pop("BSCALE", None)
    out.pop("BZERO", None)
    return out


def fits_arith(op1, op, op2, out_path):
    """Pure-Python replacement for iraf.imarith (supports file or scalar op2)."""
    with fits.open(op1) as h1:
        d1 = np.asarray(h1[0].data, dtype=np.float64)
        hdr = _prepare_float_header(h1[0].header)

    if isinstance(op2, (int, float, np.floating, np.integer)):
        d2 = float(op2)
        op2_label = str(op2)
    else:
        d2 = np.asarray(fits.getdata(op2), dtype=np.float64)
        op2_label = os.path.basename(op2)

    if op == "-":
        res = d1 - d2
    elif op == "+":
        res = d1 + d2
    elif op == "*":
        res = d1 * d2
    elif op == "/":
        with np.errstate(divide="ignore", invalid="ignore"):
            res = np.where(np.isfinite(d2) & (d2 != 0), d1 / d2, 0.0)
    else:
        raise ValueError(f"Unsupported operator: {op}")

    hdr.add_history(f"imarith (Python): {os.path.basename(op1)} {op} {op2_label}")
    fits.writeto(out_path, res.astype(np.float32), hdr, overwrite=True)


def _robust_reject_mask(work, ys, xs, creject, sigma=3.0, n_iter=2):
    """Compute boolean outlier mask (True = keep) matching IRAF sigclip/pclip for small N."""
    valid = np.isfinite(work)
    if work.shape[0] < 3 or creject not in ("sigclip", "avgsigclip", "pclip"):
        return valid

    # Background noise floor from central statsec so quantized counts don't over-clip
    sec = work[:, ys, xs]
    sec_finite = sec[np.isfinite(sec)]
    if sec_finite.size > 10:
        sec_med = np.nanmedian(sec, axis=0)
        sec_mad = 1.4826 * np.nanmedian(np.abs(sec - sec_med))
        noise_floor = max(float(sec_mad), 1e-6)
    else:
        noise_floor = 1e-6

    keep = valid.copy()
    for _ in range(n_iter):
        masked = np.where(keep, work, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(masked, axis=0)
            if creject == "pclip":
                # Estimate spread from upper/lower quartiles or MAD when N is small
                q25 = np.nanpercentile(masked, 25, axis=0)
                q75 = np.nanpercentile(masked, 75, axis=0)
                spread = np.maximum(0.7413 * (q75 - q25), 1.4826 * np.nanmedian(np.abs(masked - med), axis=0))
            else:
                spread = 1.4826 * np.nanmedian(np.abs(masked - med), axis=0)
        spread = np.where(np.isfinite(spread), np.maximum(spread, noise_floor), noise_floor)
        keep = valid & (np.abs(work - med) <= sigma * spread)
    return keep


def ImgCombineWithZeroFloating(
    imglistfname,
    outputfile,
    cmethod="median",
    czero="median",
    creject="sigclip",
    cstatsection="[200:800,200:800]",
    scale=None,
):
    """Pure-Python replacement for iraf.imcombine with zero-floating / scaling."""
    if cmethod not in ("median", "average"):
        raise ValueError(f"Unsupported combine method '{cmethod}'; expected 'median' or 'average'.")
    if czero not in ("median", "average"):
        raise ValueError(f"Unsupported zero-stat method '{czero}'; expected 'median' or 'average'.")

    ys, xs = parse_section(cstatsection)
    stat_fn = np.nanmedian if czero == "median" else np.nanmean

    with open(imglistfname, "r") as f:
        img_paths = [line.strip() for line in f if line.strip()]
    if not img_paths:
        raise ValueError(f"No images found in combine list: {imglistfname}")

    stack = []
    ref_hdr = None
    total_ncombine = 0
    for p in img_paths:
        with fits.open(p) as hdul:
            if ref_hdr is None:
                ref_hdr = _prepare_float_header(hdul[0].header)
            total_ncombine += int(hdul[0].header.get("NCOMBINE", 1))
            stack.append(np.asarray(hdul[0].data, dtype=np.float64))
    stack = np.asarray(stack, dtype=np.float64)

    stats = []
    for img in stack:
        sub = img[ys, xs]
        val = float(stat_fn(sub)) if (sub.size > 0 and np.any(np.isfinite(sub))) else float(stat_fn(img))
        stats.append(val)
    stats = np.asarray(stats, dtype=np.float64)
    stat_avg = float(np.nanmean(stats))

    if scale == "median":
        factors = np.where(np.isfinite(stats) & (stats != 0), stat_avg / stats, 1.0)
        print(f"Scale factors ({czero}): {np.round(factors, 4).tolist()} :: ImgAvg={stat_avg:.3f}")
        work = stack * factors[:, None, None]
    else:
        zeroshifts = np.where(np.isfinite(stats) & np.isfinite(stat_avg), stat_avg - stats, 0.0)
        print(f"{czero} of images: {np.round(stats, 3).tolist()}")
        print(f"Zeroshifts of images: {np.round(zeroshifts, 3).tolist()} :: ImgAvg={stat_avg:.3f}")
        with open(outputfile + "_zeroshifts.txt", "w") as zf:
            for sh in zeroshifts:
                zf.write(f"{sh} \n")
        work = stack + zeroshifts[:, None, None]

    keep = _robust_reject_mask(work, ys, xs, creject)
    # If all frames were clipped at a pixel, fall back to unclipped finite values there
    has_kept = np.any(keep, axis=0)
    use_mask = np.where(has_kept[None, :, :], keep, np.isfinite(work))
    masked_work = np.where(use_mask, work, np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        combined = np.nanmedian(masked_work, axis=0) if cmethod == "median" else np.nanmean(masked_work, axis=0)

    ref_hdr["NCOMBINE"] = total_ncombine
    ref_hdr.add_history(f"imcombine (Python): {cmethod}, files={len(img_paths)}, NCOMBINE={total_ncombine}, reject={creject}")
    fits.writeto(outputfile, combined.astype(np.float32), ref_hdr, overwrite=True)


def image_mode(data, section=None):
    """Estimate mode (IRAF imstatistics 'mode' equivalent) via 3*median - 2*mean on clipped data."""
    arr = np.asarray(data, dtype=np.float64)
    sub = arr[parse_section(section)] if section else arr
    finite = sub[np.isfinite(sub)]
    if finite.size == 0:
        finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise ValueError("Cannot compute mode: image contains no finite pixels.")
    clipped = sigma_clip(finite, sigma=3.0)
    vals = clipped.compressed()
    if len(vals) == 0:
        return float(np.median(finite))
    return float(3.0 * np.median(vals) - 2.0 * np.mean(vals))


def _nan_safe_median_filter(data, size):
    """Run median_filter without propagating NaN/Inf across entire filter windows."""
    finite = np.isfinite(data)
    if np.all(finite):
        return median_filter(data, size=size)
    fill = float(np.nanmedian(data)) if np.any(finite) else 0.0
    return median_filter(np.where(finite, data, fill), size=size)


def DivideSmoothGradient(PC, inputimg, outputimg):
    """Divide out smooth 2D median-filtered continuum gradient."""
    with fits.open(inputimg) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float64)
        hdr = _prepare_float_header(hdul[0].header)
    print(f"Calculating median-filtered flat gradient using size: {PC.DVDMEDSMOOTHSIZE}")
    try:
        smooth = _nan_safe_median_filter(data, size=PC.DVDMEDSMOOTHSIZE)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(np.isfinite(smooth) & (smooth != 0), data / smooth, 1.0)
        hdr.add_history(f"Divided median filter Size:{PC.DVDMEDSMOOTHSIZE}")
        fits.writeto(outputimg, out.astype(np.float32), hdr, overwrite=True)
        return outputimg
    except MemoryError:
        print("*** MEMORY ERROR: Skipping median filter division ***")
        return inputimg


def SubtractSmoothGradient(PC, inputimg, outputimg):
    """Subtract smooth 2D median-filtered sky gradient."""
    with fits.open(inputimg) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float64)
        hdr = _prepare_float_header(hdul[0].header)
    print(f"Calculating median-filtered background gradient using size: {PC.MEDSMOOTHSIZE}")
    try:
        smooth = _nan_safe_median_filter(data, size=PC.MEDSMOOTHSIZE)
        out = data - smooth
        hdr.add_history(f"Subtracted median filter Size:{PC.MEDSMOOTHSIZE}")
        fits.writeto(outputimg, out.astype(np.float32), hdr, overwrite=True)
        return outputimg
    except MemoryError:
        print("*** MEMORY ERROR: Skipping median filter subtraction ***")
        return inputimg


def _decode_plio_linelist(words, npix):
    """
    Decode a single IRAF PLIO line list (big-endian 16-bit words) into a 1D int64 array.
    Supports both new-format (LL_VERSION == -100 / 0xFF9C at word 2) and old-format headers.
    """
    out = np.zeros(npix, dtype=np.int64)
    if len(words) < 3 or npix <= 0:
        return out

    version = int(words[2])
    if version > 0:
        # Old 3-word header: words[2] = OLL_LEN, first instruction at index 3
        hdrlen = 3
        ll_len = version
    else:
        if len(words) < 7:
            return out
        hdrlen = int(words[1])
        ll_len = (int(words[3]) & 0xFFFF) + ((int(words[4]) & 0xFFFF) << 15)

    if ll_len <= 0:
        return out

    end_idx = min(ll_len, len(words))
    pv = 1
    x = 0
    ip = hdrlen

    while ip < end_idx and x < npix:
        w = int(words[ip]) & 0xFFFF
        op = (w >> 12) & 0xF
        data = w & 0x0FFF
        ip += 1

        if op == 0:  # I_ZN: data zeros
            x += data
        elif op == 4:  # I_HN: data pixels of current pv
            end = min(npix, x + data)
            out[x:end] = pv
            x = end
        elif op == 5:  # I_PN: (data - 1) zeros followed by 1 pixel of current pv
            target = x + data - 1
            if 0 <= target < npix:
                out[target] = pv
            x += data
        elif op == 1:  # I_SH: 2-word instruction setting full 27-bit pv
            if ip >= end_idx:
                break
            hi_word = int(words[ip]) & 0xFFFF
            ip += 1
            pv = (hi_word << 12) + data
        elif op == 2:  # I_IH: increment pv
            pv += data
        elif op == 3:  # I_DH: decrement pv
            pv -= data
        elif op == 6:  # I_IS: increment pv, output 1 pixel
            pv += data
            if x < npix:
                out[x] = pv
                x += 1
        elif op == 7:  # I_DS: decrement pv, output 1 pixel
            pv -= data
            if x < npix:
                out[x] = pv
                x += 1

    return out


def read_iraf_pl(filepath, default_shape=(1024, 1024)):
    """
    Pure-Python reader for binary IRAF PLIO (.pl) pixel mask files.
    Parses SVDES + PLEXTERN headers, compressed LP index, and line lists.
    Returns a 2D boolean numpy array (True = masked / bad pixel).
    """
    with open(filepath, "rb") as f:
        raw = f.read()

    PLIO_SVMAGIC = 42582  # 123126B octal
    PL_MAGICVAL = 2014

    if len(raw) < 92:
        raise ValueError(f"File too small to be a valid IRAF .pl mask: {filepath}")

    sv = np.frombuffer(raw, dtype=">i4", count=3, offset=0)
    plex_off = None

    if int(sv[0]) == PLIO_SVMAGIC:
        sv_titlelen = int(sv[1])
        sv_masklen = int(sv[2])
        candidates = [
            len(raw) - sv_masklen * 2,
            12 + ((sv_titlelen + 1) & ~1),
            12 + sv_titlelen,
        ]
        for cand in candidates:
            if 12 <= cand <= len(raw) - 80:
                magic = int(np.frombuffer(raw, dtype=">i4", count=1, offset=cand)[0])
                if magic == PL_MAGICVAL:
                    plex_off = cand
                    break
    elif int(sv[0]) == PL_MAGICVAL:
        plex_off = 0

    if plex_off is None:
        raise ValueError(f"Not a valid IRAF PLIO .pl file (missing PLEXTERN header): {filepath}")

    plex = np.frombuffer(raw, dtype=">i4", count=20, offset=plex_off)
    naxes = int(plex[1])
    axlen = [int(v) for v in plex[2:9]]
    lllen = int(plex[10])
    nlp = int(plex[11])
    sz_index = int(plex[12])

    if naxes >= 2:
        nx, ny = axlen[0], axlen[1]
    elif naxes == 1:
        nx, ny = axlen[0], 1
    else:
        ny, nx = default_shape

    if nx <= 0 or ny <= 0:
        raise ValueError(f"Invalid mask dimensions ({ny}, {nx}) in {filepath}")

    index_off = plex_off + 80
    ll_off = index_off + sz_index * 2
    if ll_off > len(raw):
        raise ValueError(f"Truncated PLIO index in {filepath}")

    index_words = np.frombuffer(raw, dtype=">i2", count=sz_index, offset=index_off)
    lp = _decode_plio_linelist(index_words, nlp)

    avail_ll_words = (len(raw) - ll_off) // 2
    ll_words = np.frombuffer(raw, dtype=">i2", count=min(lllen, avail_ll_words), offset=ll_off)

    mask = np.zeros((ny, nx), dtype=bool)
    cache = {}
    for y in range(min(ny, len(lp))):
        off = int(lp[y])
        if off == 0:
            # Offset 0 is PL_EMPTYLINE in IRAF PLIO
            continue
        if off in cache:
            mask[y] = cache[off]
        elif 0 <= off < len(ll_words):
            row = _decode_plio_linelist(ll_words[off:], nx) != 0
            cache[off] = row
            mask[y] = row

    return mask


def _interpolate_bad_pixels(data, bpm):
    """IRAF fixpix-style linear interpolation across narrowest good-neighbor span."""
    out = data.copy()
    valid = (~bpm) & np.isfinite(data)
    if np.all(valid):
        return out
    if not np.any(valid):
        return np.zeros_like(out)

    ny, nx = data.shape
    bad_y, bad_x = np.where(~valid)

    # Nearest valid column to left/right along each row
    left_x = np.full((ny, nx), -1, dtype=np.int32)
    right_x = np.full((ny, nx), nx, dtype=np.int32)
    cur = np.full(ny, -1, dtype=np.int32)
    for x in range(nx):
        cur = np.where(valid[:, x], x, cur)
        left_x[:, x] = cur
    cur = np.full(ny, nx, dtype=np.int32)
    for x in range(nx - 1, -1, -1):
        cur = np.where(valid[:, x], x, cur)
        right_x[:, x] = cur

    # Nearest valid row below/above along each column
    down_y = np.full((ny, nx), -1, dtype=np.int32)
    up_y = np.full((ny, nx), ny, dtype=np.int32)
    cur = np.full(nx, -1, dtype=np.int32)
    for y in range(ny):
        cur = np.where(valid[y, :], y, cur)
        down_y[y, :] = cur
    cur = np.full(nx, ny, dtype=np.int32)
    for y in range(ny - 1, -1, -1):
        cur = np.where(valid[y, :], y, cur)
        up_y[y, :] = cur

    lx = left_x[bad_y, bad_x]
    rx = right_x[bad_y, bad_x]
    dy = down_y[bad_y, bad_x]
    uy = up_y[bad_y, bad_x]

    h_both = (lx >= 0) & (rx < nx)
    v_both = (dy >= 0) & (uy < ny)
    h_span = np.where(h_both, rx - lx, nx + ny + 1)
    v_span = np.where(v_both, uy - dy, nx + ny + 1)

    use_h = h_both & (h_span <= v_span)
    use_v = v_both & (v_span < h_span)

    if np.any(use_h):
        yy, xx = bad_y[use_h], bad_x[use_h]
        x1, x2 = lx[use_h], rx[use_h]
        t = (xx - x1) / (x2 - x1)
        out[yy, xx] = (1.0 - t) * data[yy, x1] + t * data[yy, x2]

    if np.any(use_v):
        yy, xx = bad_y[use_v], bad_x[use_v]
        y1, y2 = dy[use_v], uy[use_v]
        t = (yy - y1) / (y2 - y1)
        out[yy, xx] = (1.0 - t) * data[y1, xx] + t * data[y2, xx]

    # Single-sided border fallback
    rem = ~(use_h | use_v)
    if np.any(rem):
        for y, x, x1, x2, y1, y2 in zip(
            bad_y[rem], bad_x[rem], lx[rem], rx[rem], dy[rem], uy[rem]
        ):
            cands = []
            if x1 >= 0:
                cands.append((abs(x - x1), data[y, x1]))
            if x2 < nx:
                cands.append((abs(x2 - x), data[y, x2]))
            if y1 >= 0:
                cands.append((abs(y - y1), data[y1, x]))
            if y2 < ny:
                cands.append((abs(y2 - y), data[y2, x]))
            if cands:
                cands.sort(key=lambda item: item[0])
                out[y, x] = cands[0][1]

    return out


def FixBadPixels(PC, image_path, nightdir):
    """Pure-Python replacement for iraf.proto.fixpix using unmasked good-neighbor interpolation."""
    mask_name = PC.PhotBadPixelMaskName if PC.TODO == "P" else PC.SpecBadPixelMaskName
    candidates = [
        os.path.join(nightdir, mask_name),
        os.path.join(nightdir, os.path.splitext(mask_name)[0] + ".fits"),
        os.path.join(nightdir, os.path.splitext(mask_name)[0] + ".npy"),
    ]
    mask_path = next((p for p in candidates if os.path.isfile(p)), None)
    if mask_path is None:
        print(f"No Bad Pixel Mask found ({mask_name} in {nightdir}); skipping bad pixel interpolation.")
        return

    with fits.open(image_path, mode="update") as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float64)

        if mask_path.endswith(".pl"):
            bpm = read_iraf_pl(mask_path, default_shape=data.shape)
        elif mask_path.endswith(".npy"):
            bpm = np.load(mask_path).astype(bool)
        else:
            bpm = fits.getdata(mask_path).astype(bool)

        if bpm.shape != data.shape:
            raise ValueError(f"Bad pixel mask shape {bpm.shape} does not match image {data.shape}: {mask_path}")

        combined_mask = bpm | (~np.isfinite(data))
        n_bad = int(combined_mask.sum())
        fixed = _interpolate_bad_pixels(data, combined_mask)
        hdul[0].data = fixed.astype(np.float32)
        hdul[0].header.pop("BSCALE", None)
        hdul[0].header.pop("BZERO", None)
        hdul[0].header.add_history(f"Bad pixels interpolated ({n_bad} px) from {os.path.basename(mask_path)}")
        hdul.flush()
    print(f"FixBadPixels: interpolated {n_bad} pixel(s) in {os.path.basename(image_path)} using {os.path.basename(mask_path)}.")


def measure_star_2d(data, x0, y0, box=21):
    """Pure-Python equivalent of IRAF imexam 'a': returns (xc, yc, fwhm, ellip, pa, peak, sky)."""
    ny, nx = data.shape
    r = box // 2
    x_i, y_i = int(round(x0)), int(round(y0))
    x1, x2 = max(0, x_i - r), min(nx, x_i + r + 1)
    y1, y2 = max(0, y_i - r), min(ny, y_i + r + 1)

    if x2 <= x1 or y2 <= y1:
        return float(x0), float(y0), 4.0, 0.0, 0.0, 0.0, 0.0

    cut = np.asarray(data[y1:y2, x1:x2], dtype=np.float64)
    finite = cut[np.isfinite(cut)]
    if finite.size == 0:
        return float(x0), float(y0), 4.0, 0.0, 0.0, 0.0, 0.0

    yy, xx = np.mgrid[y1:y2, x1:x2]
    dist = np.hypot(xx - x0, yy - y0)

    # Estimate local sky from outer annulus (r >= 0.6 * half_box) when available
    outer = cut[(dist >= max(4.0, 0.6 * r)) & np.isfinite(cut)]
    sky_vals = outer if outer.size >= 15 else finite
    clipped_sky = sigma_clip(sky_vals, sigma=2.5).compressed()
    if len(clipped_sky) == 0:
        clipped_sky = sky_vals
    sky = float(np.median(clipped_sky))
    sky_std = float(np.std(clipped_sky)) if len(clipped_sky) > 1 else 0.0

    # Iterative centroiding within core aperture to suppress corner sky noise
    xc, yc = float(x0), float(y0)
    core_r = max(5.0, 0.65 * r)
    for _ in range(2):
        in_core = np.hypot(xx - xc, yy - yc) <= core_r
        sub = np.where(in_core & np.isfinite(cut), np.maximum(cut - sky, 0.0), 0.0)
        tot = float(np.sum(sub))
        if tot <= 0:
            return float(x0), float(y0), 4.0, 0.0, 0.0, 0.0, sky
        xc = float(np.sum(xx * sub) / tot)
        yc = float(np.sum(yy * sub) / tot)

    # Threshold at 2*sky_std above sky inside core_r to reduce noise inflation in 2nd moments
    in_core = np.hypot(xx - xc, yy - yc) <= core_r
    sig_mask = in_core & np.isfinite(cut) & ((cut - sky) > max(0.0, 2.0 * sky_std))
    if np.count_nonzero(sig_mask) < 5:
        sig_mask = in_core & np.isfinite(cut) & (cut > sky)
    sub = np.where(sig_mask, cut - sky, 0.0)
    tot = float(np.sum(sub))
    if tot <= 0:
        return xc, yc, 4.0, 0.0, 0.0, float(np.nanmax(cut) - sky), sky

    mxx = float(np.sum(((xx - xc) ** 2) * sub) / tot)
    myy = float(np.sum(((yy - yc) ** 2) * sub) / tot)
    mxy = float(np.sum((xx - xc) * (yy - yc) * sub) / tot)

    trace = mxx + myy
    det = np.sqrt(max(0.0, (mxx - myy) ** 2 + 4.0 * mxy ** 2))
    lam1 = max(0.25, 0.5 * (trace + det))
    lam2 = max(0.25, 0.5 * (trace - det))
    fwhm = 2.3548 * np.sqrt(0.5 * (lam1 + lam2))
    ellip = 1.0 - np.sqrt(lam2 / lam1)
    pa = (0.5 * np.degrees(np.arctan2(2.0 * mxy, mxx - myy))) % 180.0
    peak = float(np.nanmax(np.where(in_core, cut, np.nan)) - sky)
    return xc, yc, float(fwhm), float(ellip), float(pa), peak, sky


def measure_spec_1d(data, x0, y0, half_w=22, return_profile=False):
    """
    Pure-Python equivalent of IRAF imexam 'j' (1D Gaussian fit along spatial axis).
    When return_profile=True, also returns a dict with spatial & radial profile arrays.
    """
    ny, nx = data.shape
    y_i = int(np.clip(round(y0), 0, ny - 1))
    x1 = max(0, int(round(x0)) - half_w)
    x2 = min(nx, int(round(x0)) + half_w + 1)
    xs = np.arange(x1, x2, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ys = np.nanmedian(data[max(0, y_i - 3):min(ny, y_i + 4), x1:x2], axis=0)

    def gauss(x, a, c, s, b):
        return a * np.exp(-0.5 * ((x - c) / s) ** 2) + b

    finite = np.isfinite(ys)
    if np.sum(finite) < 5:
        prof = {
            "xs": xs,
            "ys": ys,
            "fit": np.full_like(xs, np.nan),
            "xc": float(x0),
            "y_row": y_i,
            "fwhm": 4.0,
            "sky": 0.0,
            "peak": 0.0,
        }
        return (float(x0), 4.0, prof) if return_profile else (float(x0), 4.0)

    xf, yf = xs[finite], ys[finite]
    sky_est = float(np.percentile(yf, 20))
    peak_est = float(np.max(yf) - sky_est)
    cen_est = float(xf[np.argmax(yf)])

    try:
        p0 = [max(peak_est, 1.0), cen_est, 2.5, sky_est]
        bounds = (
            [-np.inf, float(x1), 0.5, -np.inf],
            [np.inf, float(x2 - 1), float(half_w), np.inf],
        )
        popt, _ = curve_fit(gauss, xf, yf, p0=p0, bounds=bounds, maxfev=2000)
        xc = float(popt[1])
        fwhm = abs(float(popt[2])) * 2.3548
        fit_ys = gauss(xs, *popt)
        sky_val = float(popt[3])
        peak_val = float(popt[0])
    except Exception:
        xc, fwhm = cen_est, 4.0
        fit_ys = np.full_like(xs, np.nan)
        sky_val, peak_val = sky_est, peak_est

    if return_profile:
        prof = {
            "xs": xs,
            "ys": ys,
            "fit": fit_ys,
            "xc": xc,
            "y_row": y_i,
            "fwhm": fwhm,
            "sky": sky_val,
            "peak": peak_val,
        }
        return xc, fwhm, prof
    return xc, fwhm


def _show_trace_radial_popup(prof, state, image_name):
    """Open or update the 2-panel Spatial Trace Cut & Radial Profile popup window."""
    xs = prof["xs"]
    ys = prof["ys"]
    fit = prof["fit"]
    xc = prof["xc"]
    fwhm = prof["fwhm"]
    sky = prof["sky"]

    created = False
    if state.get("prof_fig") is None or not plt.fignum_exists(state["prof_fig"].number):
        pfig, (ax_spat, ax_rad) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        state["prof_fig"] = pfig
        state["prof_axes"] = (ax_spat, ax_rad)
        created = True
    else:
        pfig = state["prof_fig"]
        ax_spat, ax_rad = state["prof_axes"]
        ax_spat.clear()
        ax_rad.clear()

    # Panel 1: Spatial cross-cut (Flux vs X)
    ax_spat.plot(xs, ys, "ko-", ms=3.5, lw=1.0, label="Spatial Cut (median ±3 rows)")
    if np.any(np.isfinite(fit)):
        ax_spat.plot(xs, fit, "r-", lw=1.8, label=f"Gaussian Fit (FWHM={fwhm:.2f} px)")
    ax_spat.axhline(sky, color="gray", ls=":", lw=1.0, label=f"Sky={sky:.1f}")
    ax_spat.axvline(xc, color="limegreen", ls="--", lw=1.3, label=f"Centroid Xc={xc:.2f}")
    ax_spat.set_title(f"Spatial Trace Cut (Y={prof['y_row']})")
    ax_spat.set_xlabel("X Pixel (Spatial Axis)")
    ax_spat.set_ylabel("Counts (ADU)")
    ax_spat.grid(True, alpha=0.25)
    ax_spat.legend(fontsize=8, loc="best")

    # Panel 2: Radial profile (Sky-Subtracted Flux vs |X - Xc|)
    r_data = np.abs(xs - xc)
    flux_rad = ys - sky
    ax_rad.scatter(r_data, flux_rad, c="navy", s=24, alpha=0.85, label="Observed |X - Xc|")
    if np.any(np.isfinite(fit)):
        r_smooth = np.linspace(0.0, float(np.max(r_data)), 200)
        sigma = fwhm / 2.3548
        rad_fit = prof["peak"] * np.exp(-0.5 * (r_smooth / sigma) ** 2)
        ax_rad.plot(r_smooth, rad_fit, "r-", lw=1.8, label="Radial Gaussian Fit")
    ax_rad.axvline(0.5 * fwhm, color="darkorange", ls="--", lw=1.3, label=f"HWHM={0.5 * fwhm:.2f} px")
    ax_rad.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax_rad.set_title("Radial Profile of Trace")
    ax_rad.set_xlabel("Radial Distance |X - Xc| (pixels)")
    ax_rad.set_ylabel("Sky-Subtracted Counts (ADU)")
    ax_rad.grid(True, alpha=0.25)
    ax_rad.legend(fontsize=8, loc="best")

    pfig.suptitle(
        f"{image_name} | In image window: press 'q' to ACCEPT, 'd' to DISCARD",
        fontsize=10,
        fontweight="bold",
    )
    pfig.tight_layout()
    if created:
        pfig.show()
    pfig.canvas.draw()
    pfig.canvas.flush_events()


def interactive_imexam(image_path, mode="a", title="", require_mark_for_q=False):
    """
    Pure-Python interactive Matplotlib replacement for iraf.display + iraf.imexam.
    - Press `mode` ('a', 'j', or 'x') over target(s). In 'j' mode, pops up the 2-panel trace profile.
    - Press 'q' to accept and close.
    - Press 'd' to discard/reject and close (returns []).
    """
    data = fits.getdata(image_path)
    finite_vals = data[np.isfinite(data)]
    fill_val = float(np.median(finite_vals)) if finite_vals.size > 0 else 0.0
    clean_data = np.where(np.isfinite(data), data, fill_val)
    zscale = ZScaleInterval()
    vmin, vmax = zscale.get_limits(clean_data)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(data, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
    base_title = title or f"{os.path.basename(image_path)} | '{mode}' mark | 'q' accept | 'd' discard"
    ax.set_title(base_title)

    results = []
    state = {"prof_fig": None, "prof_axes": None}

    def _close_popup():
        if state.get("prof_fig") is not None and plt.fignum_exists(state["prof_fig"].number):
            plt.close(state["prof_fig"])
            state["prof_fig"] = None

    def _close_all():
        _close_popup()
        if plt.fignum_exists(fig.number):
            plt.close(fig)

    def on_key(event):
        if event.key == "d":
            results.clear()
            print("  [d] Discarding frame.")
            _close_all()
            return
        if event.key == "q":
            if require_mark_for_q and not results:
                msg = f"Mark target with '{mode}' first to accept, or press 'd' to discard!"
                print(f"  [!] {msg}")
                ax.set_title(msg, color="red")
                fig.canvas.draw_idle()
                return
            _close_all()
            return
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        if event.key == mode:
            x, y = float(event.xdata), float(event.ydata)
            if mode == "a":
                xc, yc, fwhm, ellip, pa, peak, sky = measure_star_2d(data, x, y)
                results.append({"x": xc, "y": yc, "fwhm": fwhm, "ellip": ellip, "pa": pa, "peak": peak, "sky": sky})
                ax.plot(xc, yc, "ro", mfc="none", ms=10)
                print(f"  [a] x={xc:.2f} y={yc:.2f} fwhm={fwhm:.2f} peak={peak:.1f}")
            elif mode == "j":
                xc, fwhm, prof = measure_spec_1d(data, x, y, return_profile=True)
                results.append({"x": xc, "y": y, "fwhm": fwhm})
                ax.axvline(xc, color="lime", lw=1)
                print(f"  [j] center_x={xc:.2f} y={y:.2f} fwhm={fwhm:.2f}")
                _show_trace_radial_popup(prof, state, os.path.basename(image_path))
            elif mode == "x":
                results.append({"x": x, "y": y})
                ax.plot(x, y, "cx", ms=8)
                print(f"  [x] sky_x={x:.2f} sky_y={y:.2f}")
            ax.set_title(base_title, color="black")
            fig.canvas.draw_idle()

    orig_quit = list(plt.rcParams.get("keymap.quit", []))
    plt.rcParams["keymap.quit"] = [k for k in orig_quit if k not in ("q", "d")]
    try:
        fig.canvas.mpl_connect("key_press_event", on_key)
        fig.canvas.mpl_connect("close_event", lambda _evt: _close_popup())
        plt.show()
    finally:
        plt.rcParams["keymap.quit"] = orig_quit
    return results
