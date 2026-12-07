"""Pure-Python TIRSPEC Photometry & Spectroscopy Data Reduction Pipeline."""

import importlib

__version__ = "1.0.0"

_EXPORTS = {
    "PipelineConfig": ".config",
    "InitialTest": ".config",
    "LoadDirectories": ".config",
    "Backup_subrout": ".config",
    "SelectionofFrames_subrout": ".selection",
    "Manual_InspectObj_subrout": ".selection",
    "Manual_InspectFlat_subrout": ".selection",
    "CombDith_FlatCorr_subrout": ".reduction",
    "AlignNcombine_subrout": ".reduction",
    "Createlist_subrout": ".reduction",
    "SpectralPairSubtraction_subrout": ".spectroscopy",
    "SpectralExtraction_subrout": ".spectroscopy",
    "Star_sky_subrout": ".photometry",
    "Sextractor_subrout": ".photometry",
    "Photometry": ".photometry",
}

__all__ = ["__version__", *_EXPORTS.keys()]


def __getattr__(name):
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name, __name__)
    return getattr(mod, name)
