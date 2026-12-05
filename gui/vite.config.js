import { defineConfig } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';

export default defineConfig({
  plugins: [svelte()],
  build: {
    assetsDir: '_app'
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8742',
      '/v1': 'http://127.0.0.1:8742',
      '/assets': 'http://127.0.0.1:8742',
      '/ws': {
        target: 'ws://127.0.0.1:8742',
        ws: true
      }
    }
  }
});
