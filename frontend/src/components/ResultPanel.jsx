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
 * then the per-block table (local only). Nothing is shown for segmentation (it returns images only).
 */
export default function ResultPanel({ result }) {
  const hasDetails = "T" in result || "thresholds" in result || "histogram" in result;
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
    </section>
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
