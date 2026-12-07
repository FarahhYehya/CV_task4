/** A number with at most 2 decimals, for showing gray levels (e.g. 58.6234 -> 58.62). */
export function round(value) {
  return Math.round(value * 100) / 100;
}
