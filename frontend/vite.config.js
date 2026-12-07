import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // The browser calls /api/... on the Vite port (5173); Vite forwards it to FastAPI (8000).
    // Same origin for the browser -> no CORS needed, and the backend stays unchanged.
    proxy: { "/api": "http://localhost:8000" },
  },
});
