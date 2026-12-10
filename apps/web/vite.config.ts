import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Browser code NEVER calls localhost directly: all API/artifact URLs are relative,
// and Vite proxies them to the backend during development.
export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: 5173,
    allowedHosts: true,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8420',
        changeOrigin: true,
      },
      '/artifacts': {
        target: 'http://127.0.0.1:8420',
        changeOrigin: true,
      },
    },
  },
  preview: {
    host: '0.0.0.0',
    port: 5173,
    allowedHosts: true,
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
    chunkSizeWarningLimit: 900,
  },
});
