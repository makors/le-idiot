// Le Idiot: serves the chat site (static assets) and proxies the OpenAI-compatible API to Modal.
// Each model is its own Modal app. "le-idiot" stays the default for requests that name no model.
const UPSTREAMS = {
  "le-idiot": "https://makors--le-idiot-api.us-east.modal.run",
  "le-idiot-pro": "https://makors--le-idiot-pro-api.us-east.modal.run",
  "le-idiot-corporate": "https://makors--le-idiot-corporate-api.us-east.modal.run",
};
const DEFAULT_MODEL = "le-idiot";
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

    if (url.pathname === "/v1/models") {
      return json(200, { object: "list", data: Object.keys(UPSTREAMS).map((id) => ({ id, object: "model", owned_by: "le-idiot" })) });
    }

    let body, model = url.searchParams.get("model") || DEFAULT_MODEL;
    if (request.method === "POST") {
      body = await request.text();
      if (body.length > MAX_BODY) {
        return json(413, { error: { message: "Request too large", type: "invalid_request_error", code: 413 } });
      }
      try { model = JSON.parse(body).model || DEFAULT_MODEL; } catch {}
    }
    if (!UPSTREAMS[model]) {
      return json(404, { error: { message: `Model '${model}' not found. Available: ${Object.keys(UPSTREAMS).join(", ")}`, type: "invalid_request_error", code: 404 } });
    }

    const upstream = await fetch(UPSTREAMS[model] + url.pathname, {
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
