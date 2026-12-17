/**
 * Cloudflare Pages Function: passes /ingest/* on to PostHog's US servers, so the
 * analytics script talks only to this site (https://posthog.com/docs/advanced/proxy/cloudflare).
 * Static files (the PostHog script's extras) come from the assets host; events go to the API host.
 * The reader's cookies for this site are not passed on.
 */

const API_HOST = "us.i.posthog.com";
const ASSET_HOST = "us-assets.i.posthog.com";

export async function onRequest({ request }) {
  const url = new URL(request.url);
  const path = url.pathname.replace(/^\/ingest/, "") || "/";
  const host = path.startsWith("/static/") || path.startsWith("/array/") ? ASSET_HOST : API_HOST;
  const target = new URL(`https://${host}${path}${url.search}`);

  const headers = new Headers(request.headers);
  headers.delete("cookie");
  headers.set("host", host);
  const ip = request.headers.get("CF-Connecting-IP");
  if (ip) headers.set("X-Forwarded-For", ip);

  return fetch(target, {
    method: request.method,
    headers,
    body: ["GET", "HEAD"].includes(request.method) ? undefined : request.body,
    redirect: "manual",
  });
}
