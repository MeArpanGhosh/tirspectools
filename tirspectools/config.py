import math
import os
import shlex
import shutil
import sys


def is_number(s):
    """Return True if string s represents a finite floating-point number."""
    try:
        return math.isfinite(float(s))
    except (ValueError, TypeError):
        return False


def is_int_string(s):
    """Return True if string s represents an integer."""
    try:
        int(s)
        return True
    except (ValueError, TypeError):
        return False


def is_interactive(PC):
    """Return True when VERBOSE/interactive prompts are enabled in config."""
    return str(getattr(PC, "VER", "yes")).strip().lower() in ("yes", "y", "true", "1")


class PipelineConfig:
    """Collection of variables parsed from TIRSPECscript.conf."""

    def __init__(self, ConfigFilename=None):
        self.MOTHERDIR = os.getcwd()
        if ConfigFilename is not None:
            self.LoadFromFile(ConfigFilename)

    def LoadFromFile(self, ConfigFilename):
        """Parse TIRSPECscript.conf preserving exact VARIABLE=<space>Value semantics."""
        with open(ConfigFilename, "r") as configfile:
            for con in configfile:
                con = con.strip()
                if not con or con.startswith("#"):
                    continue
                parts = con.split()
                if len(parts) < 2:
                    continue
                key, val = parts[0], parts[1]
                if key == "OUTPUTDIR=":
                    self.OUTDIR = val
                elif key == "VERBOSE=":
                    self.VER = val
                elif key == "TODO=":
                    self.TODO = val.upper()
                elif key == "TEXTEDITOR=":
                    self.TEXTEDITOR = shlex.split(con)[1]
                elif key == "IMGCOMB=":
                    self.IMGCOMBMETHOD = val
                elif key == "DITHERCOMB=":
                    self.DITHERCOMBMETHOD = val
                elif key == "SEPARATE_SKY=":
                    self.SEPARATESKY = val[0].upper()
                elif key == "GRADIENT_REMOVE=":
                    self.GRADREMOVE = val[0].upper()
                elif key == "GRAD_FILT_SIZE=":
                    self.MEDSMOOTHSIZE = (int(parts[1]), int(parts[2]))
                elif key == "BPMPHOTO=":
                    self.PhotBadPixelMaskName = val
                elif key == "BPMSPEC=":
                    self.SpecBadPixelMaskName = val
                elif key == "THRESHOLD=":
                    self.THRESHOLD = float(val)
                elif key == "EPADU=":
                    self.EPADU = float(val)
                elif key == "READNOISE=":
                    self.READNOISE = float(val)
                elif key == "DATAMAX=":
                    self.DATAMAX = val
                elif key == "XYMATCHMIN=":
                    self.XYMATCHMIN = int(val)
                elif key == "APERTURE=":
                    self.APERTURE = val
                elif key == "ANNULUS=":
                    self.ANNULUS = val
                elif key == "DANNULUS=":
                    self.DANNULUS = val
                elif key == "EXPTIME=":
                    self.EXPTIMEHDR = val
                elif key == "FILTER=":
                    self.FILTERHDR = val
                elif key == "UT=":
                    self.UTHDR = val
                elif key == "ODATE=":
                    self.DATEHDR = val
                elif key == "OBJECT=":
                    self.OBJECTHDR = val
                elif key == "COMMENT=":
                    self.COMMENTHDR = val
                elif key == "OUTPUT=":
                    self.OUTPUTFILE = val
                elif key == "BACKUP=":
                    self.BACKUPDIR = val
                elif key == "CONVOLVEIMG=":
                    self.CONVOLVEIMG = con.split(None, 1)[1].strip()
                elif key == "DOPSF=":
                    self.DOPSF = val
                elif key == "ARGONDIRECTORY=":
                    self.LAMPREPODIR = val
                elif key == "SPECAPERTURE=":
                    self.SPECAPERTURE = val
                elif key == "SPECAPERTURE_LLIMIT=":
                    self.SPECAPERTURE_LLIMIT = val
                elif key == "SPECAPERTURE_ULIMIT=":
                    self.SPECAPERTURE_ULIMIT = val
                elif key == "BACKGROUND=":
                    self.BACKGROUND = val
                elif key == "TRACEFUNC=":
                    self.TRACEFUNC = val
                elif key == "TRACEORDER=":
                    self.TRACEORDER = val
                elif key == "NORMFUNC=":
                    self.NORMFUNC = val
                elif key == "NORMORDER=":
                    self.NORMORDER = val
                elif key == "SCOMBINE=":
                    self.SCOMBINE = val
                elif key == "DISPAXIS=":
                    self.DISPAXIS = val
                elif key == "REMOVE_CONTINUUM_GRAD=":
                    self.CONTINUUMGRADREMOVE = val[0].upper()
                elif key == "CONT_GRAD_FILT_SIZE=":
                    self.DVDMEDSMOOTHSIZE = (int(parts[1]), int(parts[2]))


def InitialTest(PC):
    """Sanity checks for pure-Python pipeline (no IRAF/PyRAF/SExtractor required)."""
    todo = getattr(PC, "TODO", None)
    if todo not in ("P", "S"):
        raise ValueError(f"Invalid TODO='{todo}' in config; expected 'P' (Photometry) or 'S' (Spectroscopy).")

    if todo == "S":
        if not os.path.exists(PC.LAMPREPODIR):
            raise FileNotFoundError(
                f"Lamp Repository directory not found: {PC.LAMPREPODIR}\n"
                "Extract CodesForUser/data.tar.gz and set ARGONDIRECTORY= in TIRSPECscript.conf."
            )
    print(f"Initial checks passed (pure-Python mode, TODO={todo}).")


def LoadDirectories(PC, CONF=False):
    """Loads/confirms night directories containing SlopeimagesLog.txt."""
    out_root = os.path.join(PC.MOTHERDIR, PC.OUTDIR)
    os.makedirs(out_root, exist_ok=True)
    dir_file = os.path.join(out_root, "directories")

    if not os.path.isfile(dir_file):
        subdirs = sorted(
            d for d in next(os.walk(PC.MOTHERDIR))[1]
            if os.path.isfile(os.path.join(PC.MOTHERDIR, d, "SlopeimagesLog.txt"))
        )
        with open(dir_file, "w") as f:
            f.write("\n".join(subdirs) + "\n")

    with open(dir_file, "r") as f:
        directories = [line.strip().rstrip("/") for line in f if line.strip()]

    if CONF:
        inp = input(f"Enter the directories to analyse (default: {','.join(directories)}) : ").strip()
        if inp:
            candidates = [d.strip().rstrip("/") for d in inp.split(",") if d.strip()]
            valid_dirs = []
            for d in candidates:
                if d and os.path.isdir(os.path.join(PC.MOTHERDIR, d)):
                    valid_dirs.append(d)
                else:
                    print(f"Cannot find the data directory: {d} in {PC.MOTHERDIR}")
                    print(f"WARNING: Removing non-existing directory: {d} from list")
            directories = valid_dirs
            with open(dir_file, "w") as f:
                f.write("\n".join(directories) + "\n")

    for d in directories:
        out_night = os.path.join(out_root, d)
        os.makedirs(out_night, exist_ok=True)
        log_path = os.path.join(PC.MOTHERDIR, d, "SlopeimagesLog.txt")
        if not os.path.isfile(log_path):
            print(f"WARNING: {log_path} missing.")

    if not directories:
        print("ERROR: No valid directories to reduce data found.")
        sys.exit(1)
    return directories


def Backup_subrout(PC):
    """Copies all files in current directory to ../PC.BACKUPDIR."""
    src_abs = os.path.abspath(".")
    dst = os.path.join("..", PC.BACKUPDIR)
    dst_abs = os.path.abspath(dst)
    if dst_abs == src_abs or dst_abs.startswith(src_abs + os.sep):
        raise ValueError(f"Backup destination {dst_abs} cannot be inside working directory {src_abs}.")
    print(f"Copying files to {dst}")
    shutil.copytree(".", dst, dirs_exist_ok=True, ignore_dangling_symlinks=True)
    print(f"Backup completed to {dst_abs}")
