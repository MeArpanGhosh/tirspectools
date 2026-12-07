import os
import sys
import time

from .config import Backup_subrout, InitialTest, PipelineConfig
from .photometry import Photometry, Sextractor_subrout, Star_sky_subrout
from .reduction import AlignNcombine_subrout, CombDith_FlatCorr_subrout, Createlist_subrout
from .selection import Manual_InspectFlat_subrout, Manual_InspectObj_subrout, SelectionofFrames_subrout
from .spectroscopy import SpectralExtraction_subrout, SpectralPairSubtraction_subrout


def main():
    """Standalone CLI entrypoint for the pure-Python TIRSPEC reduction pipeline."""
    print("TIRSPEC Pure-Python Data Reduction Pipeline")
    print(f"Time: {time.strftime('%c')}")
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} TIRSPECscript.conf")
        print("Note: Run from the directory containing all night data directories.")
        sys.exit(1)

    try:
        PC = PipelineConfig(ConfigFilename=sys.argv[1])
    except OSError as exc:
        print(
            f"Error: Cannot open configuration file {sys.argv[1]}: {exc}\n"
            "Set up TIRSPECscript.conf before running the pipeline."
        )
        sys.exit(1)

    print("Running Initial Tests...")
    try:
        InitialTest(PC)
    except Exception as exc:
        print(f"ERROR: Initial check failed: {exc}")
        sys.exit(1)

    out_root = os.path.join(PC.MOTHERDIR, PC.OUTDIR)
    print(f"IMP: All outputs of this run will be written to {out_root}")
    if os.path.isdir(out_root):
        print(f"WARNING: Output directory {out_root} already exists. Files may be overwritten.")
    os.makedirs(out_root, exist_ok=True)

    mode_str = "Photometry" if PC.TODO == "P" else "Spectroscopy"
    print(f"\n--- Welcome to TIRSPEC {mode_str} Pipeline ---")
    print(f"0  Backup files to ../{PC.BACKUPDIR}")
    print("1  Selection of object frames, Flats/Sky/Argons")
    print("2  Manually inspect and classify object images")
    print("3  Manually inspect Flats/Sky/Argons")
    print("4  Combine dither frames, flat/sky correction, BPM interpolation")
    if PC.TODO == "P":
        print("5  Align and combine dither sets (Photometry)")
        print("6  Create Images4Photo.in")
        print("7  Select Stars and Sky regions on first image")
        print("8  Detect brightest 30 stars (Photutils DAOStarFinder)")
        print("9  Do Photometry (Aperture + optional ePSF)")
    else:
        print("5  Spectrum pair subtraction (A-B)")
        print("6  Extract wavelength-calibrated 1D spectra & scombine")

    steps_file = os.path.join(out_root, "StepsFinished")
    if os.path.isfile(steps_file):
        with open(steps_file, "r") as sf:
            steps_done = sf.read().strip() or "Nothing..."
    else:
        steps_done = "Nothing..."
    print(f"Steps finished: {steps_done}")

    try:
        for task in input("Enter task numbers (space separated): ").split():
            print(f"Time now: {time.strftime('%c')}")
            if task == "0":
                print(f"RUNNING TASK:0 Backup files in current directory to ../{PC.BACKUPDIR}")
                Backup_subrout(PC)
            elif task == "1":
                print("RUNNING TASK:1 Selection of object frames to reduce")
                SelectionofFrames_subrout(PC)
            elif task == "2":
                print("RUNNING TASK:2 Manually inspect and classify object images")
                Manual_InspectObj_subrout(PC)
            elif task == "3":
                print("RUNNING TASK:3 Manually inspect Flats/Sky/Argons")
                Manual_InspectFlat_subrout(PC)
            elif task == "4":
                print("RUNNING TASK:4 Combine dither frames, flat/sky correction, BPM interpolation")
                CombDith_FlatCorr_subrout(PC, method=PC.IMGCOMBMETHOD)
            elif task == "5":
                if PC.TODO == "P":
                    print("RUNNING TASK:5 Align and combine dither sets (Photometry)")
                    AlignNcombine_subrout(PC, method=PC.DITHERCOMBMETHOD)
                else:
                    print("RUNNING TASK:5 Spectrum pair subtraction (A-B)")
                    SpectralPairSubtraction_subrout(PC)
            elif task == "6":
                if PC.TODO == "P":
                    print("RUNNING TASK:6 Create Images4Photo.in")
                    Createlist_subrout(PC)
                else:
                    print("RUNNING TASK:6 Extract wavelength-calibrated 1D spectra & scombine")
                    SpectralExtraction_subrout(PC)
            elif task == "7" and PC.TODO == "P":
                print("RUNNING TASK:7 Select Stars and Sky regions on first image")
                Star_sky_subrout(PC)
            elif task == "8" and PC.TODO == "P":
                print("RUNNING TASK:8 Detect brightest 30 stars (Photutils DAOStarFinder)")
                Sextractor_subrout(PC)
            elif task == "9" and PC.TODO == "P":
                print("RUNNING TASK:9 Do Photometry")
                Photometry(PC)
            else:
                print(f"Skipping unknown/inapplicable task: {task}")
                continue

            with open(steps_file, "a") as sf:
                sf.write(task + " ")
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(2)

    print("All tasks over.")


if __name__ == "__main__":
    main()
