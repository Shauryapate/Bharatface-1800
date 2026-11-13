import { defineConfig } from 'vite';

// BF_PROXY_TARGET is read from the process environment (set by Docker Compose).
// It is deliberately not VITE_-prefixed, so it never reaches browser code.
export default defineConfig(({ mode }) => {
  const proxyTarget = process.env.BF_PROXY_TARGET;
  return {
    server: {
      host: '0.0.0.0', // inside the container; Compose publishes it on 127.0.0.1 only
      port: Number(process.env.BF_WEB_PORT || 5173),
      strictPort: true,
      // /docs and /openapi.json: the private API's OpenAPI page, which has no
      // published port of its own (phase 6: the API is on an internal network).
      proxy: proxyTarget
        ? Object.fromEntries(
            ['/api', '/docs', '/openapi.json'].map((path) => [path, { target: proxyTarget }]),
          )
        : undefined,
    },
    build: {
      outDir: `dist/${mode}`,
      emptyOutDir: true,
      sourcemap: mode !== 'demo',
    },
    test: {
      environment: 'jsdom',
      include: ['src/**/*.test.js'],
    },
  };
});
