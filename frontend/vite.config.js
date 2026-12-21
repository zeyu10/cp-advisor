import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backendTarget = process.env.BACKEND_URL || "http://localhost:8000";
const backendPaths = [
  "/openapi.json", "/docs", "/health", "/predict", "/users", "/questions",
  "/insights", "/rag", "/agent", "/plans", "/reports", "/feedback",
  "/history", "/predictions",
];

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": {
        target: backendTarget,
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
      ...Object.fromEntries(backendPaths.map((path) => [path, { target: backendTarget, changeOrigin: true }])),
    },
  },
});
