import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The built UI is served by meowd itself at the same origin. During `npm run dev`
// we proxy to a running daemon (override with MEOWAI_DEV_API).
const target = process.env.MEOWAI_DEV_API || 'http://127.0.0.1:18787';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: false,
    proxy: {
      '/api': { target, changeOrigin: true },
      '/v1': { target, changeOrigin: true },
      '/health': { target, changeOrigin: true },
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'es2022',
  },
});
