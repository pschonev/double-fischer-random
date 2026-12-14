import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
  server: {
    host: "127.0.0.1",
    port: 47321,
    strictPort: true,
    open: true,
    proxy: {
      "/api": "http://127.0.0.1:47322",
    },
  },
});
