import { useEffect, useState } from "react";
import { METHODS, defaultValues } from "./methods.js";
import { getImplementation, runMethod } from "./api.js";
import { CARD, INPUT } from "./styles.js";
import ImageFigure from "./components/ImageFigure.jsx";
import ParamField from "./components/ParamField.jsx";
import ResultPanel, { ResultImages } from "./components/ResultPanel.jsx";

/**
 * The one page: pick an image -> pick a method -> set its params -> Run -> see the result.
 */
// "Thresholding", "Segmentation" (in the order they appear in METHODS)
const GROUPS = [...new Set(METHODS.map((m) => m.group))];

// GET /api/implementation value -> badge text. Any other value: no badge (never a wrong name).
const IMPLEMENTATION_NAMES = { cpp: "C++", python: "Python" };

// D38: blue + gray only
const RUN_BUTTON =
  "flex flex-1 items-center justify-center gap-2 rounded bg-blue-600 py-2 font-medium text-white " +
  "hover:bg-blue-700 disabled:bg-gray-400";
const RESET_BUTTON =
  "rounded border border-gray-300 bg-white px-4 py-2 text-gray-700 hover:bg-gray-100 disabled:text-gray-400";

export default function App() {
  const [file, setFile] = useState(null); // the uploaded image (File)
  const [originalUrl, setOriginalUrl] = useState(null); // a local URL to show it
  const [methodId, setMethodId] = useState(METHODS[0].id);
  const [values, setValues] = useState(defaultValues(METHODS[0])); // { param_name: value }
  const [result, setResult] = useState(null); // the backend JSON
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);
  const [implementation, setImplementation] = useState(null); // "cpp" | "python" | null (unknown)

  const method = METHODS.find((m) => m.id === methodId);
  const visibleParams = method.params.filter((param) => !param.showIf || param.showIf(values));
  const isRegionGrowing = methodId === "region-growing";

  // Free the old local image URL when the image changes (avoids a memory leak).
  useEffect(() => {
    if (!file) {
      setOriginalUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setOriginalUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // Once: ask the backend which code it runs (C++ or Python). No badge if the backend is down.
  useEffect(() => {
    getImplementation().then(setImplementation).catch(() => setImplementation(null));
  }, []);

  /** The params back to the backend defaults of `nextMethod`, and the old result / error cleared. */
  function resetTo(nextMethod) {
    setValues(defaultValues(nextMethod));
    setResult(null);
    setError(null);
  }

  function chooseMethod(id) {
    setMethodId(id);
    resetTo(METHODS.find((m) => m.id === id)); // every method starts from the backend defaults
  }

  function setValue(name, value) {
    setValues((old) => ({ ...old, [name]: value }));
  }

  // Region growing only: a click on the original image adds that pixel as a seed [x, y].
  function addSeedFromClick(event) {
    if (!isRegionGrowing) return;
    const img = event.currentTarget;
    // The image may be shown smaller than its real size -> scale the click back to real pixels.
    const x = clamp(Math.floor((event.nativeEvent.offsetX * img.naturalWidth) / img.clientWidth), img.naturalWidth);
    const y = clamp(Math.floor((event.nativeEvent.offsetY * img.naturalHeight) / img.clientHeight), img.naturalHeight);
    let seeds;
    try {
      seeds = values.seeds.trim() ? JSON.parse(values.seeds) : [];
    } catch {
      setError("The seeds box is not valid JSON. Clear it, then click again.");
      return;
    }
    setValue("seeds", JSON.stringify([...seeds, [x, y]]));
    setError(null); // a click that worked removes an old "not valid JSON" message
  }

  async function run(event) {
    event.preventDefault(); // stop the browser from reloading the page on form submit
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const shownValues = Object.fromEntries(visibleParams.map((param) => [param.name, values[param.name]]));
      setResult(await runMethod(method.endpoint, file, shownValues));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 text-gray-900">
      <div className="mx-auto max-w-7xl space-y-6 p-6">
        <header className="flex items-center justify-between">
          <h1 className="text-2xl font-bold">Task 4: Thresholding and Segmentation</h1>
          {IMPLEMENTATION_NAMES[implementation] && (
            <span className="rounded-full bg-gray-200 px-3 py-1 text-sm text-gray-700">
              Backend: {IMPLEMENTATION_NAMES[implementation]}
            </span>
          )}
        </header>

        <form onSubmit={run} className="grid items-start gap-6 md:grid-cols-[20rem_1fr]">
          {/* Left: image, method, params, buttons */}
          <fieldset disabled={loading} className={`${CARD} space-y-5`}>
            <Section title="1. Image">
              <input
                type="file"
                accept="image/*"
                required
                aria-label="Image"
                className="block w-full text-sm text-gray-700 file:mr-3 file:rounded file:border-0 file:bg-gray-100 file:px-3 file:py-1 file:text-gray-700 hover:file:bg-gray-200"
                onChange={(e) => {
                  setFile(e.target.files[0] ?? null);
                  resetTo(method); // old seeds may be outside the new image
                }}
              />
            </Section>

            <Section title="2. Method">
              <select aria-label="Method" className={INPUT} value={methodId} onChange={(e) => chooseMethod(e.target.value)}>
                {GROUPS.map((group) => (
                  <optgroup key={group} label={group}>
                    {METHODS.filter((m) => m.group === group).map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>
            </Section>

            <Section title="3. Parameters">
              {visibleParams.length === 0 && <p className="text-sm text-gray-500">This method has no parameters.</p>}
              {visibleParams.map((param) => (
                <ParamField key={param.name} param={param} value={values[param.name]} onChange={(v) => setValue(param.name, v)} />
              ))}
            </Section>

            <div className="flex gap-2 border-t border-gray-200 pt-4">
              <button type="submit" className={RUN_BUTTON}>
                {loading && <span aria-hidden="true" className="h-4 w-4 animate-spin rounded-full border-2 border-white border-t-transparent" />}
                {loading ? "Running..." : "Run"}
              </button>
              {/* type="button": otherwise a button inside a form submits it */}
              <button type="button" className={RESET_BUTTON} onClick={() => resetTo(method)}>
                Reset
              </button>
            </div>

            {error && <p role="alert" className="rounded bg-red-100 p-2 text-sm text-red-700">{error}</p>}
          </fieldset>

          {/* Right: original + result images side by side, then the result details */}
          <div className="space-y-6">
            <section className={CARD}>
              {originalUrl ? (
                <div className="flex flex-wrap gap-4">
                  <ImageFigure
                    caption="original"
                    src={originalUrl}
                    hint={isRegionGrowing ? "click to add a seed, or type them in the seeds box" : null}
                    onClick={addSeedFromClick}
                    clickable={isRegionGrowing}
                  />
                  {result && <ResultImages result={result} />}
                </div>
              ) : (
                <p className="py-12 text-center text-sm text-gray-500">Choose an image to start.</p>
              )}
            </section>
            {result && <ResultPanel result={result} />}
          </div>
        </form>
      </div>
    </div>
  );
}

/** A numbered part of the left card: a small heading + its content. */
function Section({ title, children }) {
  return (
    <div className="space-y-2">
      <h2 className="text-sm font-semibold text-gray-900">{title}</h2>
      {children}
    </div>
  );
}

/** Keeps a pixel index inside 0..size-1. */
function clamp(value, size) {
  return Math.min(Math.max(value, 0), size - 1);
}
