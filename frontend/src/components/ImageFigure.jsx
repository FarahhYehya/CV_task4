/**
 * One image with its caption on top. Used for the original and for every result image,
 * so they all have the same look and the same max height (easy to compare side by side).
 *
 * Optional: hint (gray text after the caption), onClick + clickable (crosshair cursor, region growing seeds).
 */
export default function ImageFigure({ caption, src, hint, onClick, clickable = false }) {
  return (
    <figure className="space-y-1">
      <figcaption className="text-sm font-medium text-gray-700">
        {caption}
        {hint && <span className="font-normal text-gray-500"> ({hint})</span>}
      </figcaption>
      <img
        src={src}
        alt={caption}
        onClick={onClick}
        className={`max-h-80 rounded border border-gray-200 object-contain ${clickable ? "cursor-crosshair" : ""}`}
      />
    </figure>
  );
}
