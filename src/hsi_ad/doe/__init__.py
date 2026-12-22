"""Design of experiments: used only to configure the baselines, never an HLA (Ch. 6)."""
from .plans import grid_search, ofat, smac, taguchi_l25  # noqa: F401
from .taguchi import TaguchiResult, l16, l25, sn_larger, sn_smaller, taguchi  # noqa: F401
