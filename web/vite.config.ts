import { defineConfig } from "vite";

// Dev server on :5173 proxies the race server on :8000. `npm run build` writes web/dist,
// which the race server serves itself.
export default defineConfig({
  server: {
    host: "127.0.0.1",
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
    },
  },
  build: { target: "es2022", chunkSizeWarningLimit: 1200 },
});
