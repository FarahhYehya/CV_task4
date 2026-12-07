const BACKEND_DOWN = "Cannot reach the backend. Is uvicorn running on port 8000?";

/**
 * Sends the image + the params to one backend endpoint and returns the JSON result.
 *
 * Input : endpoint ("/api/..."), file (the uploaded image), values ({ param_name: value })
 * Output: the backend JSON, e.g. { binary: "<base64 png>", T: 120 }
 * Throws: Error with a short message (400 -> the backend's message, 500 -> only the error id).
 */
export async function runMethod(endpoint, file, values) {
  // multipart/form-data: the field names must match the FastAPI Form(...) names.
  const form = new FormData();
  form.append("file", file);
  for (const [name, value] of Object.entries(values)) {
    form.append(name, String(value));
  }

  let response;
  try {
    response = await fetch(endpoint, { method: "POST", body: form });
  } catch {
    throw new Error(BACKEND_DOWN);
  }

  const data = await response.json().catch(() => ({}));
  if (response.ok) return data;

  if (response.status === 500) {
    // Our backend's 500 always has an id. No id = the Vite proxy could not reach the backend.
    if (!data.id) throw new Error(BACKEND_DOWN);
    throw new Error(`Internal Server Error (id: ${data.id})`);
  }
  // 400 from our handler -> { error }
  if (data.error) throw new Error(data.error);
  // 422 from FastAPI validation -> { detail: [{ loc, msg }, ...] }
  if (Array.isArray(data.detail)) {
    throw new Error(data.detail.map((d) => `${d.loc.at(-1)}: ${d.msg}`).join("; "));
  }
  throw new Error(`Request failed (HTTP ${response.status})`);
}

/**
 * Which code the backend runs for the methods that exist in both Python and C++ (D32).
 * Output: "cpp" or "python". Throws if the backend can't be reached.
 */
export async function getImplementation() {
  const response = await fetch("/api/implementation");
  if (!response.ok) throw new Error(`Request failed (HTTP ${response.status})`);
  return (await response.json()).implementation;
}

/** base64 PNG text from the backend -> something an <img src> can show. */
export function pngSrc(base64) {
  return `data:image/png;base64,${base64}`;
}
