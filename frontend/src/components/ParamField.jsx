import { INPUT } from "../styles.js";

/**
 * One input for one backend parameter (see methods.js for the param fields).
 * The label is the exact backend name, so what you see is what is sent.
 */
export default function ParamField({ param, value, onChange }) {
  let input;
  if (param.type === "select") {
    input = (
      <select className={INPUT} value={value} onChange={(e) => onChange(e.target.value)}>
        {param.options.map((option) => (
          <option key={option} value={option}>
            {option}
          </option>
        ))}
      </select>
    );
  } else if (param.type === "text") {
    input = (
      <input
        type="text"
        className={INPUT}
        value={value}
        placeholder={param.placeholder}
        onChange={(e) => onChange(e.target.value)}
      />
    );
  } else {
    // "int" or "float": the browser blocks typing letters; min/max show the valid range.
    // float -> step="any": the browser accepts every decimal (0.5, 0.3, 30, ...). With a fixed step
    // it accepts only min + k * step (e.g. min 0.01, step 0.1 -> 0.41, 0.51 but NOT 0.5).
    input = (
      <input
        type="number"
        className={INPUT}
        value={value}
        min={param.min}
        max={param.max}
        step={param.type === "int" ? 1 : "any"}
        required
        onChange={(e) => onChange(e.target.value)}
      />
    );
  }

  return (
    <label className="block space-y-1">
      <span className="block text-sm font-medium text-gray-700">
        {param.name}
        {param.unit && <span className="font-normal text-gray-500"> ({param.unit})</span>}
      </span>
      {input}
      <span className="block text-xs text-gray-500">{param.help}</span>
    </label>
  );
}
