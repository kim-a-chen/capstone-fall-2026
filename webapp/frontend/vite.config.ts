import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // Proxy /transcribe and /health to the FastAPI backend during dev
      "/transcribe": "http://localhost:8000",
      "/health": "http://localhost:8000",
    },
  },
});
