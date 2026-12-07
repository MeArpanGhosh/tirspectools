import os
import re
import shlex
import subprocess
import numpy as np
from astropy.io import fits
from astropy.visualization import ZScaleInterval
import matplotlib.pyplot as plt

from .config import LoadDirectories, is_int_string
from .io_utils import interactive_imexam


def _match_with_optional_range(prompt_label, filt, default_re, slope_lines):
    """Select filenames matching regex, filter tuple, and optional integer filenumber range."""
    inp = input(f"Enter Regular Expression for {prompt_label} of filters {filt} (default: {default_re}) : ").strip()
    filenumb_re = re.compile(r".*")
    regex_str = default_re
    if inp:
        parts = inp.split()
        if len(parts) == 3 and is_int_string(parts[1]) and is_int_string(parts[2]):
            n1, n2 = int(parts[1]), int(parts[2])
            lo, hi = min(n1, n2), max(n1, n2)
            filenumb_re = re.compile("|".join(f".*-{i}\\..*" for i in range(lo, hi + 1)))
            regex_str = parts[0]
        else:
            regex_str = inp
    compiled = re.compile(regex_str)
    matched = []
    for line in slope_lines:
        toks = shlex.split(line)
        if len(toks) < 8:
            continue
        fname = toks[0]
        if (
            compiled.search(fname)
            and filt == tuple(p.upper() for p in toks[5:8])
            and filenumb_re.search(fname)
        ):
            matched.append(fname)
    print(f"  Matched {len(matched)} {prompt_label} frame(s) for filter {filt}.")
    return regex_str, matched


def SelectionofFrames_subrout(PC):
    """Task 1: Select object frames and associate Flat / Sky / Argon calibration lists."""
    if PC.TODO not in ("P", "S"):
        raise ValueError(f"Unsupported TODO mode: {PC.TODO}")

    directories = LoadDirectories(PC, CONF=True)
    FiltREdic, ArgonREdic, SkyREdic = {}, {}, {}
    ObjRE = input("Enter Regular Expression to select the objects from all dirs: ").strip()
    regexpObj = re.compile(ObjRE)

    for night in directories:
        print(f"Working on night : {night}")
        log_path = os.path.join(PC.MOTHERDIR, night, "SlopeimagesLog.txt")
        if not os.path.isfile(log_path):
            print(f"Missing {log_path}; skipping {night}.")
            continue
        with open(log_path, "r") as f:
            slope_lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]

        obj_lines = [ln.rstrip() for ln in slope_lines if regexpObj.search(shlex.split(ln)[0])]
        filt_set = set()
        night_out = os.path.join(PC.MOTHERDIR, PC.OUTDIR, night)
        selected_rows = []

        with open(os.path.join(night_out, "AllObjects.List"), "w") as f:
            for ln in obj_lines:
                toks = shlex.split(ln)
                if len(toks) < 8:
                    continue
                if (PC.TODO == "P" and toks[6].upper() == "G") or (PC.TODO == "S" and toks[6].upper() != "G"):
                    continue
                uls = tuple(p.upper() for p in toks[5:8])
                filt_set.add(uls)
                selected_rows.append((toks[0], uls))
                f.write(f'{toks[0]}    "{uls}"\n')

        print(f"Selected {len(selected_rows)} object frame(s) across {len(filt_set)} filter setup(s) in {night}.")
        if not filt_set:
            print(f"No images to reduce found in {night}.")
            continue

        Flatlistdic, Skylistdic, Argonlistdic = {}, {}, {}
        for filt in sorted(filt_set):
            default_flat = FiltREdic.get(filt, ObjRE if PC.TODO == "P" else ".*Continu.*")
            FiltREdic[filt], Flatlistdic[filt] = _match_with_optional_range("flat", filt, default_flat, slope_lines)

        if PC.SEPARATESKY == "Y":
            for filt in sorted(filt_set):
                default_sky = SkyREdic.get(filt, ObjRE + "_[Ss]ky.*")
                SkyREdic[filt], Skylistdic[filt] = _match_with_optional_range("Sky", filt, default_sky, slope_lines)

        if PC.TODO == "S":
            for filt in sorted(filt_set):
                default_arg = ArgonREdic.get(filt, ".*Argon.*")
                ArgonREdic[filt], Argonlistdic[filt] = _match_with_optional_range("Argon", filt, default_arg, slope_lines)

        flat_path = os.path.join(night_out, "AllObjects-Flat.List")
        argon_path = os.path.join(night_out, "AllObjects-Argon.List")
        sky_path = os.path.join(night_out, "AllObjects-Sky.List")

        with open(flat_path, "w") as ff:
            fa = open(argon_path, "w") if PC.TODO == "S" else None
            fs = open(sky_path, "w") if PC.SEPARATESKY == "Y" else None
            try:
                for fname, uls in selected_rows:
                    ff.write(fname + "  " + " ".join(Flatlistdic[uls]) + "\n")
                    if fa:
                        fa.write(fname + "  " + " ".join(Argonlistdic[uls]) + "\n")
                    if fs:
                        fs.write(fname + "  " + " ".join(Skylistdic[uls]) + "\n")
            finally:
                if fa:
                    fa.close()
                if fs:
                    fs.close()

        input(f"Edit Flat/Argon/Sky lists for {night}. Press Enter to open editor...")
        subprocess.call(PC.TEXTEDITOR.split() + [flat_path])
        if PC.TODO == "S":
            subprocess.call(PC.TEXTEDITOR.split() + [argon_path])
        if PC.SEPARATESKY == "Y":
            subprocess.call(PC.TEXTEDITOR.split() + [sky_path])


def Manual_InspectObj_subrout(PC):
    """Task 2: Inspect object frames and classify dither positions."""
    directories = LoadDirectories(PC, CONF=True)
    mode = "a" if PC.TODO == "P" else "j"
    if mode == "j":
        print("Press 'j' on trace to inspect spatial/radial profile, then 'q' to accept; press 'd' to discard.")
    else:
        print("Press 'a' on target, then 'q' to accept; press 'd' to discard.")

    for night in directories:
        night_out = os.path.join(PC.MOTHERDIR, PC.OUTDIR, night)
        obj_list_path = os.path.join(night_out, "AllObjects.List")
        if not os.path.isfile(obj_list_path):
            print(f"Skipping {night}: {obj_list_path} not found.")
            continue
        out_path = os.path.join(night_out, "AllObjects2Combine.List")

        newX, newY, newsX = 0.0, 0.0, 0.0
        new_filt = "(None)"
        accepted, discarded = 0, 0

        with open(obj_list_path, "r") as fin, open(out_path, "w") as fout:
            for line in fin:
                if not line.strip():
                    continue
                img = line.split()[0]
                res = interactive_imexam(
                    os.path.join(night, img),
                    mode=mode,
                    title=f"{night}/{img} | '{mode}' mark, 'q' accept, 'd' discard",
                    require_mark_for_q=True,
                )
                if not res:
                    print(f"Discarding {night}/{img}")
                    discarded += 1
                    continue

                accepted += 1
                old_filt = new_filt
                new_filt = shlex.split(line)[1]
                if PC.TODO == "P":
                    oldX, oldY = newX, newY
                    newX, newY, fwhm = res[-1]["x"], res[-1]["y"], res[-1]["fwhm"]
                    shifted = np.hypot(newX - oldX, newY - oldY) > fwhm
                else:
                    oldsX = newsX
                    newsX, fwhm = res[-1]["x"], res[-1]["fwhm"]
                    shifted = abs(newsX - oldsX) > fwhm

                if shifted or (new_filt != old_filt):
                    fout.write("\n")
                fout.write(f"{img} {newX:.2f} {newY:.2f}\n")

        print(f"Night {night}: accepted {accepted}, discarded {discarded} frame(s).")
        input(f"Review {out_path} in editor. Press Enter to continue...")
        subprocess.call(PC.TEXTEDITOR.split() + [out_path])


def Manual_InspectFlat_subrout(PC):
    """Task 3: Inspect Flats, Sky, and Argon calibration frames."""
    directories = LoadDirectories(PC, CONF=True)
    pairs = [("AllObjects-Flat.List", "AllObjects-FinalFlat.List")]
    if PC.TODO == "S":
        pairs.append(("AllObjects-Argon.List", "AllObjects-FinalArgon.List"))
    if PC.SEPARATESKY == "Y":
        pairs.append(("AllObjects-Sky.List", "AllObjects-FinalSky.List"))

    accept_all_night = False
    accept_all_every = False
    zscale = ZScaleInterval()

    for night in directories:
        night_out = os.path.join(PC.MOTHERDIR, PC.OUTDIR, night)
        for inp_name, out_name in pairs:
            inp_path = os.path.join(night_out, inp_name)
            if not os.path.isfile(inp_path):
                print(f"Skipping missing {inp_path}.")
                continue
            always_remove, always_accept = set(), set()
            with open(inp_path, "r") as fin, open(os.path.join(night_out, out_name), "w") as fout:
                for line in fin:
                    toks = line.rstrip().split()
                    if len(toks) <= 1:
                        continue
                    sci, cals = toks[0], [c for c in toks[1:] if c not in always_remove]
                    final_cals = list(cals)
                    if not accept_all_night:
                        plt.ion()
                        for img in cals:
                            if img in always_accept:
                                continue
                            data = fits.getdata(os.path.join(night, img))
                            finite = data[np.isfinite(data)]
                            vmin, vmax = zscale.get_limits(finite) if finite.size else (0.0, 1.0)
                            fig, ax = plt.subplots(figsize=(6, 6))
                            ax.imshow(data, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
                            ax.set_title(f"{night}/{img} (Sci: {sci})")
                            fig.canvas.draw()
                            fig.canvas.flush_events()
                            plt.pause(0.05)
                            v = input('Enter "r" reject, "ra" reject always, "aa" accept always, "acceptall", "acceptallnights", or Enter: ').strip()
                            plt.close(fig)
                            if v == "r":
                                final_cals.remove(img)
                            elif v == "ra":
                                final_cals.remove(img)
                                always_remove.add(img)
                            elif v == "aa":
                                always_accept.add(img)
                            elif v == "acceptall":
                                accept_all_night = True
                                print("Accepting all remaining calibration images for this night.")
                                break
                            elif v == "acceptallnights":
                                accept_all_night = accept_all_every = True
                                print("Accepting all remaining calibration images for all nights.")
                                break
                        plt.ioff()
                    if not final_cals:
                        print(f"ALERT: No calibration images remaining for {night} {sci}")
                    fout.write(" ".join([sci] + final_cals) + "\n")
        if not accept_all_every:
            accept_all_night = False
