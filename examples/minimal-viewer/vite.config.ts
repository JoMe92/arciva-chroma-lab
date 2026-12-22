import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import wasm from 'vite-plugin-wasm';
import topLevelAwait from 'vite-plugin-top-level-await';



export default defineConfig({
  resolve: {
    alias: {
    },
  },
  plugins: [
    react(),
    wasm(),
    topLevelAwait()
  ],
  test: {
    globals: true,
    environment: 'jsdom',
    setupFiles: './src/setupTests.ts',
  },
  worker: {
    plugins: () => [
      wasm()
    ]
  },
  optimizeDeps: {
    exclude: ['quickfix-renderer']
  },
  build: {
    target: 'esnext',
  },
  server: {
    fs: {
      allow: ['../..']
    }
  }
});
