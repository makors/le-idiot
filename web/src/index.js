// Le Idiot: serves the chat site (static assets) and proxies the OpenAI-compatible API to Modal.
const UPSTREAM = "https://makors--le-idiot-api.us-east.modal.run";
const ALLOWED = new Set(["/v1/chat/completions", "/v1/completions", "/v1/models", "/health"]);
const MAX_BODY = 64 * 1024;

const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
  "Access-Control-Max-Age": "86400",
};

const json = (status, obj) =>
  new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json", ...cors } });

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const isApi = url.pathname.startsWith("/v1/") || url.pathname === "/health" || url.hostname.startsWith("api.");

    if (!isApi) return env.ASSETS.fetch(request);
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: cors });
    if (!ALLOWED.has(url.pathname)) {
      return json(404, { error: { message: "Not found", type: "invalid_request_error", code: 404 } });
    }

    let body;
    if (request.method === "POST") {
      body = await request.text();
      if (body.length > MAX_BODY) {
        return json(413, { error: { message: "Request too large", type: "invalid_request_error", code: 413 } });
      }
    }

    const upstream = await fetch(UPSTREAM + url.pathname, {
      method: request.method,
      headers: { "Content-Type": "application/json" },
      body,
    });
    const headers = new Headers(upstream.headers);
    for (const [k, v] of Object.entries(cors)) headers.set(k, v);
    headers.delete("Access-Control-Allow-Credentials");
    return new Response(upstream.body, { status: upstream.status, headers });
  },
};
