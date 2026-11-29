"""hsi_ad — automated design of classical hyperspectral image segmentation algorithms.

Scope (thesis Ch. 1): a high-level algorithm (HLA) searches a space of primitives / parameters to
build or configure a segmentation algorithm for each of four classical paradigms (multilevel
thresholding, region growing, watershed, edge detection). Each is compared with the literature
baseline tuned by Grid Search / Design of Experiments (the low-level algorithm, LLA) on five
benchmark scenes, scored by OA, AA, mIoU, per-class F1 and macro F1.
"""
__version__ = "0.2.0"
