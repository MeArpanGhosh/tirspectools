import os
import shlex
import shutil
import numpy as np
from astropy.io import fits
from scipy.ndimage import shift as nd_shift

from .config import LoadDirectories
from .io_utils import (
    DivideSmoothGradient,
    FixBadPixels,
    ImgCombineWithZeroFloating,
    SubtractSmoothGradient,
    fits_arith,
    image_mode,
    interactive_imexam,
    measure_star_2d,
)


def _strip_slope_prefix(name):
    """Strip standard 'Slope-' prefix from raw TIRSPEC frame names if present."""
    return name[6:] if name.startswith("Slope-") else name


def CombDith_FlatCorr_subrout(
    PC,
    method="median",
    FullFlatStatSection="[200:800,200:800]",
    YJFlatStatSection="[200:800,200:800]",
    HKFlatStatSection="[307:335,658:716]",
    SSFlatStatSection="[200:800,200:800]",
):
    """Task 4: Combine dither frames, build normalized flats/sky, flat-field, fix BPM, optional gradient removal."""
    directories = LoadDirectories(PC, CONF=False)
    for night in directories:
        print(f"Working on night: {night}")
        night_out = os.path.join(PC.MOTHERDIR, PC.OUTDIR, night)
        try:
            with open(os.path.join(night_out, "AllObjects-FinalFlat.List")) as f:
                flat_dic = {ln.split()[0]: ln.rstrip().split()[1:] for ln in f if ln.strip()}
            sky_dic = {}
            if PC.SEPARATESKY == "Y":
                with open(os.path.join(night_out, "AllObjects-FinalSky.List")) as f:
                    sky_dic = {ln.split()[0]: ln.rstrip().split()[1:] for ln in f if ln.strip()}
            with open(os.path.join(night_out, "AllObjects.List")) as f:
                filtr_dic = {ln.split()[0]: shlex.split(ln.rstrip())[1] for ln in f if ln.strip()}
            with open(os.path.join(night_out, "AllObjects2Combine.List")) as f:
                comb_lines = list(f)
        except OSError as exc:
            print(f"Skipping {night}: missing list file ({exc}).")
            continue

        groups = [[]]
        for ln in comb_lines:
            if not ln.split() and groups[-1]:
                groups.append([])
            elif ln.split():
                groups[-1].append(ln.split()[0])
        groups = [g for g in groups if g]

        outlog_path = os.path.join(night_out, "FirstoneANDcombinedImages.List")
        if not groups:
            print(f"No images to work on for {night}; skipping.")
            if os.path.isfile(outlog_path):
                os.remove(outlog_path)
            continue

        new_filt = "(None)"
        with open(outlog_path, "w") as outlog:
            for imglist in groups:
                parts = [p.strip().strip("'") for p in filtr_dic[imglist[0]][1:-1].split(",")]
                if len(parts) >= 3 and parts[2].startswith("S"):
                    if parts[0] == "GHKX":
                        stat_sec = HKFlatStatSection
                    elif parts[0] == "GYJX":
                        stat_sec = YJFlatStatSection
                    else:
                        stat_sec = SSFlatStatSection
                else:
                    stat_sec = FullFlatStatSection

                base0 = _strip_slope_prefix(imglist[0])
                base_last = _strip_slope_prefix(imglist[-1])
                if len(imglist) == 1:
                    out_comb = base0
                    shutil.copy2(os.path.join(night, imglist[0]), os.path.join(night_out, out_comb))
                else:
                    out_comb = f"{os.path.splitext(base0)[0]}_{method}_{os.path.splitext(base_last)[0]}.fits"
                    comb_list = os.path.join(night_out, out_comb + ".imcombine.List")
                    with open(comb_list, "w") as f:
                        f.write("\n".join(os.path.join(night, im) for im in imglist) + "\n")
                    ImgCombineWithZeroFloating(
                        comb_list,
                        os.path.join(night_out, out_comb),
                        cmethod=method,
                        czero="median",
                        creject="sigclip",
                        cstatsection=stat_sec,
                    )

                flats = sorted({fl for im in imglist for fl in flat_dic.get(im, [])})
                if not flats:
                    raise RuntimeError(f"No flat frames associated with {imglist[0]} in {night}/AllObjects-FinalFlat.List.")
                flat_list_path = os.path.join(night_out, os.path.splitext(out_comb)[0] + ".flatlist")
                with open(flat_list_path, "w") as f:
                    f.write("\n".join(os.path.join(night, fl) for fl in flats) + "\n")

                print(f"Image section used for normalizing Flat is {stat_sec}")
                out_flat = os.path.join(night_out, os.path.splitext(out_comb)[0] + "_flat.fits")
                ImgCombineWithZeroFloating(
                    flat_list_path,
                    out_flat,
                    cmethod="median",
                    czero="median",
                    creject="sigclip",
                    cstatsection=stat_sec,
                    scale="median",
                )

                n_out_flat = os.path.join(night_out, os.path.splitext(out_comb)[0] + "_Nflat.fits")
                if PC.TODO == "S" and PC.CONTINUUMGRADREMOVE == "Y":
                    n_out_flat = DivideSmoothGradient(PC, out_flat, n_out_flat)
                else:
                    mode_val = image_mode(fits.getdata(out_flat), stat_sec)
                    if mode_val == 0 or not np.isfinite(mode_val):
                        raise ValueError(f"Invalid flat mode {mode_val} for {out_flat}")
                    print(f"Flat normalization mode ({stat_sec}) = {mode_val:.3f}")
                    fits_arith(out_flat, "/", mode_val, n_out_flat)

                if PC.SEPARATESKY == "Y":
                    skys = sorted({sk for im in imglist for sk in sky_dic.get(im, [])})
                    if not skys:
                        raise RuntimeError(f"SEPARATE_SKY=Y but no sky frames found for {imglist[0]} in {night}.")
                    sky_list_path = os.path.join(night_out, os.path.splitext(out_comb)[0] + ".skylist")
                    with open(sky_list_path, "w") as f:
                        f.write("\n".join(os.path.join(night, sk) for sk in skys) + "\n")
                    out_sky = os.path.join(night_out, os.path.splitext(out_comb)[0] + "_sky.fits")
                    ImgCombineWithZeroFloating(
                        sky_list_path,
                        out_sky,
                        cmethod="median",
                        czero="median",
                        creject="pclip",
                        cstatsection=stat_sec,
                    )
                    out_ss = os.path.splitext(out_comb)[0] + "_SS.fits"
                    fits_arith(os.path.join(night_out, out_comb), "-", out_sky, os.path.join(night_out, out_ss))
                    out_comb = out_ss

                out_fc = os.path.splitext(out_comb)[0] + "_FC.fits"
                fits_arith(os.path.join(night_out, out_comb), "/", n_out_flat, os.path.join(night_out, out_fc))
                FixBadPixels(PC, os.path.join(night_out, out_fc), night)

                if PC.GRADREMOVE == "Y":
                    out_gs = os.path.splitext(out_fc)[0] + "_GS.fits"
                    out_fc = os.path.basename(
                        SubtractSmoothGradient(
                            PC,
                            os.path.join(night_out, out_fc),
                            os.path.join(night_out, out_gs),
                        )
                    )

                if PC.TODO == "P":
                    old_filt, new_filt = new_filt, filtr_dic[imglist[0]]
                    if old_filt != new_filt:
                        outlog.write("\n")
                outlog.write(f"{imglist[0]} {out_fc}\n")

        if PC.TODO == "P":
            print(f"Edit the spaces (if required) between image sets in {outlog_path} before Task 5.")


def AlignNcombine_subrout(PC, method="average"):
    """Task 5P: Align and combine photometry dither sets using centroid-refined shifts."""
    if PC.TODO == "S":
        print("Spectroscopy mode: skipping photometric dither align/combine.")
        return

    directories = LoadDirectories(PC, CONF=False)
    for night in directories:
        print(f"Working on night: {night}")
        night_out = os.path.join(PC.MOTHERDIR, PC.OUTDIR, night)
        try:
            with open(os.path.join(night_out, "AllObjects2Combine.List")) as f:
                xy_dic = {ln.split()[0]: (float(ln.split()[1]), float(ln.split()[2])) for ln in f if len(ln.split()) == 3}
            with open(os.path.join(night_out, "FirstoneANDcombinedImages.List")) as f:
                comb_lines = list(f)
        except OSError as exc:
            print(f"Skipping {night}: missing list file ({exc}).")
            continue

        if not xy_dic:
            print(f"No images to align in {night}; skipping.")
            continue

        groups, comb2first = [[]], {}
        for ln in comb_lines:
            toks = ln.split()
            if not toks and groups[-1]:
                groups.append([])
            elif len(toks) == 2:
                groups[-1].append(toks[1])
                comb2first[toks[1]] = toks[0]
        groups = [g for g in groups if g]

        with open(os.path.join(night_out, "FirstoneANDalignNcombinedImages.List"), "w") as outlog:
            for imglist in groups:
                if len(imglist) == 1:
                    outlog.write(f"{imglist[0]} {imglist[0]}\n")
                    continue

                out_comb = f"{os.path.splitext(imglist[0])[0]}_align{method}_{os.path.splitext(imglist[-1])[0]}.fits"
                stem = os.path.splitext(out_comb)[0]
                ref_img = imglist[0]
                ref_path = os.path.join(night_out, ref_img)
                xref, yref = xy_dic[comb2first[ref_img]]

                stars = interactive_imexam(ref_path, mode="a", title=f"Select 4-5 alignment stars in {ref_img}")
                ref_coords = [(s["x"], s["y"]) for s in stars] or [(xref, yref)]

                gscoo_path = os.path.join(night_out, stem + ".GScoo")
                with open(gscoo_path, "w") as gf:
                    for rx, ry in ref_coords:
                        gf.write(f"{rx:.3f}  {ry:.3f}\n")

                shifts_path = os.path.join(night_out, "shifts.in")
                dither_list_path = os.path.join(night_out, stem + ".ditherList")
                aligned_list_path = os.path.join(night_out, stem + ".AlignedditherList")
                comb_list_path = os.path.join(night_out, stem + ".imcombineInputList")

                from contextlib import ExitStack
                with ExitStack() as stack:
                    sf = stack.enter_context(open(shifts_path, "w"))
                    df = stack.enter_context(open(dither_list_path, "w"))
                    af = stack.enter_context(open(aligned_list_path, "w"))
                    cf = stack.enter_context(open(comb_list_path, "w"))
                    cf.write(ref_path + "\n")
                    for img in imglist[1:]:
                        xin, yin = xy_dic[comb2first[img]]
                        dx_init, dy_init = xref - xin, yref - yin
                        sf.write(f"{dx_init:.3f}   {dy_init:.3f}\n")
                        src_path = os.path.join(night_out, img)
                        df.write(src_path + "\n")

                        with fits.open(src_path) as hdul:
                            data = np.asarray(hdul[0].data, dtype=np.float64)
                            hdr = hdul[0].header.copy()
                        ny, nx = data.shape

                        dxs, dys = [], []
                        for rx, ry in ref_coords:
                            tx, ty = rx - dx_init, ry - dy_init
                            if 2 <= tx < nx - 2 and 2 <= ty < ny - 2:
                                xc, yc, *_ = measure_star_2d(data, tx, ty, box=25)
                                dxs.append(rx - xc)
                                dys.append(ry - yc)

                        if dxs:
                            dx, dy = float(np.median(dxs)), float(np.median(dys))
                        else:
                            print(f"WARNING: No alignment stars inside frame for {img}; using coarse shift ({dx_init:.2f}, {dy_init:.2f}).")
                            dx, dy = dx_init, dy_init

                        print(f"Aligning {img} -> {ref_img}: dx={dx:.2f}, dy={dy:.2f} (from {len(dxs)} star(s))")
                        shifted = nd_shift(data, shift=(dy, dx), order=0, mode="constant", cval=0.0)
                        s_path = os.path.join(night_out, "s" + img)
                        hdr.add_history(f"Aligned to {ref_img} (dx={dx:.2f}, dy={dy:.2f})")
                        fits.writeto(s_path, shifted.astype(np.float32), hdr, overwrite=True)
                        af.write(s_path + "\n")
                        cf.write(s_path + "\n")

                ImgCombineWithZeroFloating(
                    comb_list_path,
                    os.path.join(night_out, out_comb),
                    cmethod=method,
                    czero="median",
                    creject="sigclip",
                    cstatsection="[250:750,250:750]",
                )
                outlog.write(f"{imglist[0]} {out_comb}\n")


def Createlist_subrout(PC):
    """Task 6P: Generate Images4Photo.in."""
    directories = LoadDirectories(PC, CONF=False)
    exptime = 1
    written = 0
    out_path = os.path.join(PC.MOTHERDIR, PC.OUTDIR, "Images4Photo.in")
    with open(out_path, "w") as fout:
        for night in directories:
            night_out = os.path.join(PC.MOTHERDIR, PC.OUTDIR, night)
            try:
                with open(os.path.join(night_out, "AllObjects.List")) as f:
                    filtr_dic = {ln.split()[0]: shlex.split(ln.rstrip())[1] for ln in f if ln.strip()}
                with open(os.path.join(night_out, "FirstoneANDcombinedImages.List")) as f:
                    dither_dic = {ln.split()[1]: ln.split()[0] for ln in f if len(ln.split()) == 2}
                with open(os.path.join(night_out, "FirstoneANDalignNcombinedImages.List")) as f:
                    for ln in f:
                        toks = ln.split()
                        if len(toks) == 2:
                            filt = filtr_dic[dither_dic[toks[0]]]
                            fout.write(f'{os.path.join(night_out, toks[1])}  "{filt}"  {exptime}  {PC.THRESHOLD} \n')
                            written += 1
            except OSError as exc:
                print(f"Skipping {night}: {exc}")
    print(f"Wrote {written} image entry/entries to {out_path}.")
