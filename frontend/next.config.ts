import type { NextConfig } from "next";

// Where the Next.js server forwards /api/* requests. Inside docker compose this is
// http://api:8000; for `npm run dev` on the host it defaults to localhost:8000.
// NOTE: rewrites are compiled into the build output, so this value is read at
// `next build` time (the Dockerfile passes it in as a build argument).
const apiInternalUrl = process.env.API_INTERNAL_URL ?? "http://localhost:8000";

const nextConfig: NextConfig = {
  // Self-contained server bundle (server.js + minimal node_modules) for a small
  // production Docker image.
  output: "standalone",
  cacheComponents: true,
  partialPrefetching: true,
  experimental: {
    // Allow 25 MB document uploads (+ multipart overhead) through the /api/* rewrite proxy.
    proxyClientMaxBodySize: "30mb",
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  // Same-origin API: the browser only ever talks to the Next.js origin, so auth
  // cookies (milestone 1.3) are first-party and no CORS configuration is needed.
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: `${apiInternalUrl}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
