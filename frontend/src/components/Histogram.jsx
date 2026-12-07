import { Bar, BarChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { round } from "../format.js";

const BAR_COLOR = "#2563eb"; // blue-600 (D38: blue + gray)
const LINE_COLOR = "#dc2626"; // red-600: only the threshold lines, so they stand out

/**
 * The gray histogram of the whole image (D33), with one red line per threshold.
 *
 * Input : histogram = 256 pixel counts (index = gray level 0..255), lines = the thresholds in gray levels
 *         (e.g. [T] for optimal / otsu, the list for spectral, [] for local)
 * Output: a bar chart. x = gray level, y = pixels.
 */
export default function Histogram({ histogram, lines }) {
  const data = histogram.map((count, level) => ({ level, count }));

  return (
    <div>
      <p className="mb-1 text-sm font-medium text-gray-700">
        Histogram <span className="font-normal text-gray-500">(x: gray level 0–255, y: pixels)</span>
      </p>
      <ResponsiveContainer width="100%" height={220}>
        {/* top: 20 leaves room for the "T = ..." label above the line */}
        <BarChart data={data} margin={{ top: 20, right: 8, bottom: 0, left: 0 }} barCategoryGap={0}>
          <CartesianGrid stroke="#e5e7eb" vertical={false} />
          {/* type="number": Optimal's T is a float (e.g. 58.62); a category axis could not place a line there */}
          <XAxis dataKey="level" type="number" domain={[0, 255]} ticks={[0, 32, 64, 96, 128, 160, 192, 224, 255]} />
          <YAxis width={48} />
          <Tooltip
            formatter={(count) => [`${count} pixels`, "count"]}
            labelFormatter={(level) => `gray level ${level}`}
          />
          <Bar dataKey="count" fill={BAR_COLOR} isAnimationActive={false} />
          {lines.map((threshold, index) => (
            <ReferenceLine
              key={index}
              x={threshold}
              stroke={LINE_COLOR}
              strokeWidth={2}
              // Only one line gets a label: many spectral labels would overlap (their values are listed above the chart).
              label={
                lines.length === 1
                  ? { value: `T = ${round(threshold)}`, position: "top", fill: LINE_COLOR, fontSize: 11 }
                  : undefined
              }
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
