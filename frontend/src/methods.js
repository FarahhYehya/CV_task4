// Every method the backend serves, with every parameter it accepts.
// Names and defaults are copied exactly from app/thresholding_routes.py and app/segmentation_routes.py.
// min/max: the C++ valid range, and for a few params a lower "safe" max so one request can't freeze the server.
//
// Param fields:
//   name    : the form field name sent to the backend (must match the route)
//   type    : "int" | "float" | "select" | "text"
//   default : same as the route default
//   unit    : shown next to the input
//   help    : one short line shown under the input
//   showIf  : optional (values) => boolean; hide the input when the backend ignores it

export const METHODS = [
  // ---------------- Point a: thresholding ----------------
  {
    id: "optimal",
    group: "Thresholding",
    label: "Optimal",
    endpoint: "/api/threshold/optimal",
    params: [
      { name: "eps", type: "float", default: 0.5, min: 0.01, step: 0.1, unit: "gray levels", help: "Stop when T changes by less than this." },
      { name: "max_iter", type: "int", default: 100, min: 1, max: 1000, unit: "iterations", help: "Hard stop for the loop." },
    ],
  },
  {
    id: "otsu",
    group: "Thresholding",
    label: "Otsu",
    endpoint: "/api/threshold/otsu",
    params: [],
  },
  {
    id: "spectral",
    group: "Thresholding",
    label: "Spectral (multi-level)",
    endpoint: "/api/threshold/spectral",
    params: [
      { name: "n_classes", type: "int", default: 3, min: 2, max: 256, unit: "classes", help: "Number of gray classes (thresholds = n_classes - 1)." },
    ],
  },
  {
    id: "local",
    group: "Thresholding",
    label: "Local (blocks)",
    endpoint: "/api/threshold/local",
    params: [
      { name: "block_size", type: "int", default: 64, min: 8, max: 1024, unit: "pixels", help: "Side of each square block." },
      { name: "method", type: "select", default: "otsu", options: ["optimal", "otsu", "spectral"], help: "Global method run inside each block." },
      { name: "n_classes", type: "int", default: 3, min: 2, max: 256, unit: "classes", help: "Used only when method = spectral.", showIf: (values) => values.method === "spectral" },
      { name: "min_std", type: "float", default: 0, min: 0, step: 0.5, unit: "gray levels", help: "Blocks with std ≤ this use the whole-image threshold (0 = only flat blocks). Raise it (e.g. 5) if plain areas show speckle." },
    ],
  },

  // ---------------- Point b: segmentation ----------------
  {
    id: "kmeans",
    group: "Segmentation",
    label: "K-means",
    endpoint: "/api/segment/kmeans",
    params: [
      { name: "k", type: "int", default: 4, min: 1, max: 32, unit: "clusters", help: "Number of clusters." },
      { name: "n_init", type: "int", default: 5, min: 1, max: 20, unit: "runs", help: "Runs with different starts; the best is kept." },
      { name: "max_iter", type: "int", default: 100, min: 1, max: 1000, unit: "iterations", help: "Hard stop for each run." },
      { name: "tol", type: "float", default: 0.01, min: 0, step: 0.01, unit: "gray levels", help: "Stop when no center moves more than this." },
      { name: "seed", type: "int", default: 0, min: 0, max: 2147483647, unit: "", help: "Random seed (same seed = same result)." },
    ],
  },
  {
    id: "region-growing",
    group: "Segmentation",
    label: "Region growing",
    endpoint: "/api/segment/region-growing",
    params: [
      { name: "T", type: "float", default: 20.0, min: 0.1, step: 1, unit: "gray levels", help: "Add a pixel if its distance to the region mean is below T." },
      { name: "connectivity", type: "select", default: 4, options: [4, 8], help: "Neighbours checked around each pixel." },
      { name: "seeds", type: "text", default: "", placeholder: "[[x, y], ...]  or click the original image", help: "Empty = automatic seeds from the histogram peaks." },
      { name: "n_peaks", type: "int", default: 3, min: 1, max: 256, unit: "peaks", help: "Used only when seeds is empty.", showIf: (values) => !values.seeds.trim() },
    ],
  },
  {
    id: "agglomerative",
    group: "Segmentation",
    label: "Agglomerative",
    endpoint: "/api/segment/agglomerative",
    params: [
      { name: "n_clusters", type: "int", default: 5, min: 1, max: 64, unit: "clusters", help: "Merge until this many clusters remain." },
      { name: "linkage", type: "select", default: "ward", options: ["single", "complete", "average", "centroid", "ward"], help: "How the distance between two clusters is measured." },
      { name: "bins_per_channel", type: "int", default: 8, min: 1, max: 16, unit: "bins", help: "Color boxes per channel (more = finer but much slower)." },
    ],
  },
  {
    id: "mean-shift",
    group: "Segmentation",
    label: "Mean shift",
    endpoint: "/api/segment/mean-shift",
    params: [
      { name: "bandwidth", type: "float", default: 30.0, min: 0.1, step: 1, unit: "gray levels", help: "Window radius in color space. Start with 30–40 (color) or 20–30 (gray); smaller = more clusters." },
      { name: "bins_per_channel", type: "int", default: 16, min: 1, max: 64, unit: "bins", help: "Color boxes per channel. 16 is enough (32 is much slower, almost the same result)." },
      { name: "eps", type: "float", default: 0.5, min: 0.01, step: 0.1, unit: "gray levels", help: "Stop climbing when the window moves less than this." },
    ],
  },
];

/** The default value of every param of a method, e.g. { eps: 0.5, max_iter: 100 }. */
export function defaultValues(method) {
  return Object.fromEntries(method.params.map((param) => [param.name, param.default]));
}
