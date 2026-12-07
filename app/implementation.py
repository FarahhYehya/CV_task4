"""D32 / D36: which code runs the methods that exist in BOTH Python and C++: chosen once, at import.

CV_IMPL (set by run.py --impl, default "cpp"):
  "cpp"    -> the C++ module project4
  "python" -> the Python reference files (optimal_otsu, spectral_agglomerative, kmeans_segmentation)

Only these 7 functions switch (both sides take the same arguments and return the same types and shapes):
  optimal_threshold, otsu_threshold, spectral_threshold, kmeans_segmentation, agglomerative_segmentation,
  to_grayscale, compute_histogram
Local thresholding, region growing, mean shift and random_color_labels exist only in C++: the routes
call project4 for them directly.
"""

import os

CV_IMPL = os.environ.get("CV_IMPL", "cpp")

if CV_IMPL == "python":
    from kmeans_segmentation import kmeans_segmentation
    from optimal_otsu import optimal_threshold, otsu_threshold
    from spectral_agglomerative import (
        agglomerative_segmentation,
        compute_histogram,
        spectral_threshold,
        to_grayscale,
    )
elif CV_IMPL == "cpp":
    import project4

    optimal_threshold = project4.thresholding.optimal_threshold
    otsu_threshold = project4.thresholding.otsu_threshold
    spectral_threshold = project4.thresholding.spectral_threshold
    kmeans_segmentation = project4.segmentation.kmeans_segmentation
    agglomerative_segmentation = project4.segmentation.agglomerative_segmentation
    to_grayscale = project4.to_grayscale
    compute_histogram = project4.compute_histogram
else:
    # Fail at start: never run silently with an implementation nobody asked for.
    raise RuntimeError(f"CV_IMPL must be 'cpp' or 'python', got {CV_IMPL!r}")
