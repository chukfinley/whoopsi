# Cloudflare Worker donor collector (no domain needed)

Gives you a free `https://whoop-donor.<your-subdomain>.workers.dev/donate` endpoint.

## Deploy

```bash
cd donor_server/cf_worker
npm i -g wrangler
wrangler login                                   # browser auth
wrangler r2 bucket create whoop-donor-data       # one-time
wrangler deploy                                   # prints your *.workers.dev URL
```

Then build the APK against it:

```bash
cd ../../work/whoop_apk
./build_donor_apk.sh https://whoop-donor.<your-subdomain>.workers.dev/donate
```

## Pull donated data down

```bash
wrangler r2 object get whoop-donor-data --prefix donor/ ...   # or use the S3 API
# then decode with tools/decode_h2_traffic.py + sanitize.py (strips auth tokens)
```

## Notes

- Free tier: 100k requests/day, R2 10 GB free. donor.js batches (flushes at 128 KB / 15 s), so a
  night of data is a handful of requests per donor.
- The raw blobs are HTTP/2 wire bytes. Auth tokens live in HPACK-compressed headers — they are
  **not** stripped in-app (can't reliably strip compressed headers on-device). Run
  `sanitize.py` right after decoding server-side and delete the raw blobs, so decoded data at rest
  carries no `Authorization` / account identifiers.
