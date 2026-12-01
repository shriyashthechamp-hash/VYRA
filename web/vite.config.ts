import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    port: 5174,
    proxy: {
      "/health": "http://localhost:8008",
      "/predict": "http://localhost:8008",
      "/model-info": "http://localhost:8008",
      "/samples": "http://localhost:8008",
      "/history": "http://localhost:8008",
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    chunkSizeWarningLimit: 1000,
  },
});
