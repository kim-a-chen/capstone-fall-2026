import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Relative asset paths, so the built page works wherever GitHub Pages serves it from (…/demo/).
export default defineConfig({
  plugins: [react()],
  base: "./",
  build: { outDir: "../docs/demo", emptyOutDir: true },
});
