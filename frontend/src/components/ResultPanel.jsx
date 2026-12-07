import { pngSrc } from "../api.js";
import { round } from "../format.js";
import { CARD } from "../styles.js";
import Histogram from "./Histogram.jsx";
import ImageFigure from "./ImageFigure.jsx";

// The image keys the backend can return (thresholding: binary/segmented, segmentation: segmented/labels).
const IMAGE_KEYS = ["binary", "segmented", "labels"];

/** Every result image, under the exact backend key names. Shown next to the original image (App.jsx). */
export function ResultImages({ result }) {
  return IMAGE_KEYS.filter((key) => key in result).map((key) => (
    <ImageFigure key={key} caption={key} src={pngSrc(result[key])} />
  ));
}

/**
 * "Result details": every number the backend returned, then the histogram (thresholding only),
 * then the per-block table (local only), then the cluster swatches (segmentation only).
 */
export default function ResultPanel({ result }) {
  const hasDetails = "T" in result || "thresholds" in result || "histogram" in result || "clusters" in result;
  if (!hasDetails) return null;

  // spectral -> a flat list [t1, t2, ...]. local -> a grid: thresholds[block_row][block_col] = that block's list.
  const thresholdList = "thresholds" in result && !Array.isArray(result.thresholds[0]) ? result.thresholds : null;
  const blockGrid = "thresholds" in result && !thresholdList ? result.thresholds : null;
  // The red lines on the histogram: [T] (optimal / otsu), the list (spectral), none for local (one T per block).
  const histogramLines = "T" in result ? [result.T] : (thresholdList ?? []);

  return (
    <section className={`${CARD} space-y-4`}>
      <h2 className="font-semibold text-gray-900">Result details</h2>

      {"T" in result && (
        <p className="text-sm text-gray-700">
          <b>T</b> = {round(result.T)} gray levels
        </p>
      )}
      {thresholdList && (
        <p className="text-sm text-gray-700">
          <b>thresholds</b> = [{thresholdList.map(round).join(", ")}] gray levels
        </p>
      )}

      {"histogram" in result && <Histogram histogram={result.histogram} lines={histogramLines} />}

      {blockGrid && <BlockThresholds thresholds={blockGrid} />}

      {"clusters" in result && <ClusterSwatches clusters={result.clusters} unassigned={result.unassigned} />}
    </section>
  );
}

/** Segmentation: one swatch per cluster (its color in "segmented", its color in "labels", its share), biggest first. */
// Region growing / mean shift can return hundreds of tiny clusters: show the biggest ones only.
const MAX_SWATCHES = 24;

function ClusterSwatches({ clusters, unassigned }) {
  const shown = clusters.slice(0, MAX_SWATCHES);
  const hidden = clusters.slice(MAX_SWATCHES);
  const hiddenFraction = hidden.reduce((sum, cluster) => sum + cluster.fraction, 0);
  return (
    <div className="text-sm text-gray-700">
      <b>{clusters.length} clusters</b> (color in segmented · color in labels · share of the pixels):
      <ul className="mt-2 flex flex-wrap gap-2">
        {shown.map((cluster, index) => (
          <li key={index} className="flex items-center gap-2 rounded border border-gray-200 px-2 py-1">
            <span className="h-6 w-6 rounded border border-gray-300" style={{ backgroundColor: cluster.color }} title={cluster.color} />
            <span className="h-3 w-3 rounded-full border border-gray-300" style={{ backgroundColor: cluster.label_color }} title="color in labels" />
            <span className="font-mono text-xs">{cluster.color}</span>
            <span className="text-xs text-gray-500">{(cluster.fraction * 100).toFixed(1)}%</span>
          </li>
        ))}
        {hidden.length > 0 && (
          <li className="flex items-center rounded border border-gray-200 px-2 py-1 text-xs text-gray-500">
            + {hidden.length} smaller clusters ({(hiddenFraction * 100).toFixed(1)}%)
          </li>
        )}
        {unassigned > 0 && (
          <li className="flex items-center gap-2 rounded border border-dashed border-gray-300 px-2 py-1">
            <span className="h-6 w-6 rounded border border-gray-300 bg-black" />
            <span className="text-xs">no region</span>
            <span className="text-xs text-gray-500">{(unassigned * 100).toFixed(1)}%</span>
          </li>
        )}
      </ul>
    </div>
  );
}

/** Local: every block's threshold(s), one cell = one block, same layout as the image. */
function BlockThresholds({ thresholds }) {
  return (
    <div className="text-sm text-gray-700">
      <b>thresholds</b> per block (gray levels, one cell = one block, same layout as the image):
      <div className="mt-1 max-h-64 overflow-auto rounded border border-gray-200">
        <table className="border-collapse text-xs">
          <tbody>
            {thresholds.map((row, rowIndex) => (
              <tr key={rowIndex}>
                {row.map((blockThresholds, colIndex) => (
                  <td key={colIndex} className="border border-gray-200 px-1 text-center">
                    {blockThresholds.map(round).join(", ")}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
