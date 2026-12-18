/**
 * Cloudflare Pages Function: tells the analytics script whether this reader must be
 * asked before cookies and recordings. EU, EEA, UK, and Swiss rules need a yes
 * first; elsewhere the privacy page tells readers instead. Only the yes/no leaves
 * this function, never the country.
 */

const ASK_FIRST = new Set([
  // EU
  "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT", "LV",
  "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
  // EEA, UK, Switzerland
  "IS", "LI", "NO", "GB", "CH",
]);

export function onRequestGet({ request }) {
  const country = request.cf?.country || request.headers.get("CF-IPCountry") || "";
  // Unknown country: ask, to be safe.
  const ask = !country || country === "XX" || ASK_FIRST.has(country);
  return new Response(JSON.stringify({ ask }), {
    headers: { "Content-Type": "application/json", "Cache-Control": "private, no-store" },
  });
}
