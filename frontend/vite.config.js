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
      // Only /api is proxied: the API serves no /docs or /openapi.json page.
      proxy: proxyTarget
        ? Object.fromEntries(
            ['/api'].map((path) => [path, { target: proxyTarget }]),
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
