import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/health": "http://localhost:8000",
      "/metrics": "http://localhost:8000",
      "/predict": "http://localhost:8000",
      "/history": "http://localhost:8000",
      "/events": "http://localhost:8000",
    },
  },
});
