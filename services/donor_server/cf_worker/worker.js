// Cloudflare Worker — WHOOP donor collector.
// Free *.workers.dev URL, no domain needed. Stores raw blobs in R2.
// POST /donate  {device, dir, ts, b64}   -> writes R2 object donor/<device>/<ts>_<dir>.bin
// GET  /stats                            -> per-device blob counts

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (request.method === "POST" && url.pathname === "/donate") {
      let obj;
      try { obj = await request.json(); } catch { return json({ error: "bad json" }, 400); }

      const device = safe(obj.device || request.headers.get("X-Donor-Device") || "unknown", 40);
      const dir = safe(obj.dir || request.headers.get("X-Donor-Dir") || "NA", 4);
      const ts = String(parseInt(obj.ts) || Date.now());
      let bytes;
      try { bytes = Uint8Array.from(atob(obj.b64 || ""), c => c.charCodeAt(0)); }
      catch { return json({ error: "bad b64" }, 400); }
      if (!bytes.length) return json({ ok: true, stored: 0 });

      const key = `donor/${device}/${ts}_${dir}.bin`;
      await env.DONOR_BUCKET.put(key, bytes, {
        httpMetadata: { contentType: "application/octet-stream" },
        customMetadata: { device, dir, ts },
      });
      return json({ ok: true, stored: bytes.length, key });
    }

    if (request.method === "GET" && url.pathname === "/stats") {
      const list = await env.DONOR_BUCKET.list({ prefix: "donor/", limit: 1000 });
      const per = {};
      let total = 0;
      for (const o of list.objects) {
        const dev = o.key.split("/")[1];
        per[dev] = (per[dev] || 0) + 1;
        total += o.size;
      }
      return json({ donors: Object.keys(per).length, blobs: list.objects.length, total_bytes: total, per_device: per });
    }

    return json({ service: "whoop-donor-collect", endpoints: ["POST /donate", "GET /stats"] });
  },
};

function safe(s, n) { return String(s).replace(/[^A-Za-z0-9_-]/g, "").slice(0, n) || "unknown"; }
function json(o, status = 200) {
  return new Response(JSON.stringify(o), { status, headers: { "content-type": "application/json" } });
}
