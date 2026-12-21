# Live demo gateway

This Worker serves the live build and its same-origin `/api/live/*` API. It is off by
default. Nothing in this folder provisions a GPU, adds a payment method, or deploys
anything automatically. The separate showcase build never needs this gateway.

The frontend's local adapter reuses `handleLiveRequest` and `LiveAdmission`. No
Cloudflare dependency or account is required for local development. Wrangler is
needed only to validate/deploy this configuration later. Build `dist-live-share`
before running Wrangler from this folder.

## Public endpoints

- `GET /api/live/config` reports gateway availability and upload/output limits. When
  enabled and configured, it sets a signed anonymous `HttpOnly; SameSite=Strict`
  cookie. In production the cookie also requires HTTPS. This endpoint never contacts
  the GPU.
- `POST /api/live/warmup` accepts `{request_id, turnstile_token}` and returns the
  backend's validated `LiveModelConfig`. It is subject to all protections below.
- `POST /api/live/generate` accepts `LiveGenerateInput` and returns a complete,
  validated `LiveAnswer`. The shared definitions live in `src/live-contract.ts`.

The UI must use fresh UUIDs, a Turnstile widget with `action: 'live-demo'`, and a
fresh token for each POST. There is no SSE emulation, automatic retry, GPU health
polling, or heartbeat. For RunPod, a visitor must select **Start GPU** for a warmup. The direct HTTP
backend still warms on entry after verification or immediately on loopback. Opening the overview or
reading gateway config alone never starts the GPU. The showcase build has no such
warmup or gateway connection.

## RunPod Serverless

The live gateway uses a **queue-based** endpoint running this repository's
[worker](../../runpod_worker.py). The worker reuses the existing batch-one
LLaVA model and VisPruner code. The standard Pod image starts SSH and a generic
vLLM endpoint lacks the visual-token controls this Playground needs.

1. Build the worker with [Build RunPod Serverless worker](../../../.github/workflows/runpod.yml).
   A qualifying worker change on `runpod-serverless` triggers this workflow.
   Use the successful build's exact image tag
   `kingcorsair/gpu_profiling_project:runpod-<40-character-build-commit>`.
   The source SHA in answers identifies the worker build. Later frontend commits
   can use this same image. To build locally from a clean checkout use
   `docker buildx build --platform linux/amd64 --build-arg GIT_COMMIT="$(git rev-parse HEAD)" -f csnbs/Dockerfile.runpod -t gpu-profiling-runpod --load .`.
2. In [RunPod Serverless](https://console.runpod.io/serverless), choose a Docker
   image and a queue endpoint. Set **Model** to `liuhaotian/llava-v1.5-7b` for
   [model caching](https://docs.runpod.io/serverless/endpoints/model-caching).
   The [Dockerfile](../../Dockerfile.runpod) expects the pinned snapshot
   `4481d270cc22fd5c4d1bb5df129622006ccd9234` and bundles the separate CLIP encoder.
   A missing or changed revision stops startup. Check the cached revision before
   rebuilding. Leave the start command at the image default. No API key belongs
   in the GPU container.
3. Choose one A40 Flex GPU, **zero active workers**, **one maximum worker**,
   20 GB container disk, 5-second idle timeout, 120-second execution timeout
   and no network volume. Use one GPU type so the hardware metadata matches.
   Disable automatic credit reloads and review the funding and usage limits
   before enabling GPU work.
4. Create a [restricted key](https://docs.runpod.io/get-started/credentials)
   with access only to this endpoint. For local use put these lines into
   `csnbs/frontend/.env.local` and fill in the two blank values. Leave
   `LIVE_LOCAL_UPSTREAM_URL` unset.

```dotenv
MODEL_PROVIDER=runpod
RUNPOD_ENDPOINT_ID=
RUNPOD_API_KEY=
```

From the repository root, run the following commands. The health check reads
`/health` only. It checks authentication and reachability, not model readiness.

```sh
npm --prefix csnbs/frontend ci
npm --prefix csnbs/frontend run runpod:check
npm --prefix csnbs/frontend run dev:live
```

Open [the live Playground](http://127.0.0.1:5180/#/playground). Once paid usage
is authorized, click **Start GPU** and wait for Ready. Use the sample or upload
a still JPEG, PNG or WebP up to 5 MiB and 4,096 pixels per side. Run 576, then
128 with the same image and question. Each startup or answer can incur charges.
Warmup reports the loaded model's settings without running an image through it.

### Worker timing

Both measurements start when the worker enters the generation handler, before
image validation and preprocessing. They exclude queueing, worker startup and
network delays.

- **Server total time** (`total_ms`) includes generation, answer decoding and token accounting.
- **Time to first token** (`ttft_ms`) ends when the first generated token reaches
  the CPU, including an end-of-sequence token if it comes first. The timer skips
  the initial prompt. Without a generated token callback this field stays null.

The worker uses a Transformers streamer internally, which adds a CPU transfer
per token. The browser still receives the complete answer in one response.
The HTTP benchmark runs without this streamer. To enable timings on an existing
endpoint, update its image to the new successful build's exact tag. Older images
return null timings, displayed as **Not reported**.

### Monthly allowance

One gateway reserves **$0.25 before each admitted RunPod call**, including
warmups, cold starts, errors and timeouts. The $10 allowance permits at most 40
calls per UTC calendar month. Only rejections before admission are free. The
allowance persists across restarts in the deployment's Durable Object or, for
local development, in the ignored `.runpod-budget.local/` directory. Missing
write access or corrupt data blocks submission. Keep one gateway per endpoint.
Separate checkouts and deployments have independent counters.

This is a conservative request limit for the settings above. It cannot enforce
a hard ceiling on the provider's invoice. [RunPod charges](https://docs.runpod.io/serverless/pricing)
depend on startup, execution, waiting, storage and current rates. Other callers,
deployments and direct API requests bypass this counter. Leave paid execution
disabled if an account-wide dollar cap is required and cannot be enforced.

### Job protocol

The gateway submits one `POST /runsync?wait=90000` with
`{ input: { action: "warmup" | "generate", request_id, ...validatedFields } }`.
A pending result triggers bounded GETs to `/status/<same-job-id>`. Only
`COMPLETED` output enters model validation. No job is resubmitted. The client
and worker share the [live contract](../src/live-contract.ts). The gateway
limits execution to 120 seconds and sets job TTL to 180 seconds.
[RunPod API reference](https://docs.runpod.io/serverless/endpoints/operation-reference).

If the gateway times out while the last confirmed job state was `IN_QUEUE`,
the Playground shows **GPU wait timed out**. Check the endpoint's **Workers**
tab for capacity. A queue can also mean that a worker is starting. A timeout
without a confirmed queue state cannot establish a capacity shortage.

The gateway keeps the original 240-second admission lease when completion is
uncertain. Its retry hint covers only the remaining time, typically about 120
seconds after a 120-second wait. The Playground keeps a minimum 30-second
warmup hold and honors longer retry hints. When the countdown ends, **Retry GPU
startup** submits a new, potentially billable warmup only if clicked. The timer
does not check GPU availability or submit jobs.

## Production configuration and account ownership

Before a teammate chooses to deploy, that teammate must supply their hosting
accounts, budget/spend controls, an authenticated model service, a domain/route,
and a Turnstile widget configured for the final hostname. Account ownership and
billing are outside this source code. Keep `LIVE_ENABLED=false` until verified.

Set `ALLOWED_ORIGINS` to the exact HTTPS site origin (or comma-separated origins).
Set `TURNSTILE_SITE_KEY` to the widget's public key. For RunPod, set
`MODEL_PROVIDER=runpod` and `RUNPOD_ENDPOINT_ID` in Wrangler. Leave
`MODEL_UPSTREAM_URL` unset. For Modal, use `MODEL_PROVIDER=http` and
set `MODEL_UPSTREAM_URL` to the private backend base URL. Configure these **Worker secrets**,
never Vite variables or committed files:

- `COOKIE_SECRET`: independent random secret, at least 32 characters.
- `IP_HASH_SECRET`: a different random secret, at least 32 characters.
- `TURNSTILE_SECRET`: Turnstile server secret.
- For RunPod, set `RUNPOD_API_KEY` using `wrangler secret put RUNPOD_API_KEY`.
- For Modal, supply `MODAL_KEY` and `MODAL_SECRET` instead.

The Worker sends credentials only to the selected backend. RunPod requests use the fixed https://api.runpod.ai host. Responses and
errors never return them or upstream URLs. Redirects are refused. Native Modal
Web Functions must enable `requires_proxy_auth=True`; protecting only this Worker
would leave a directly callable, billable endpoint. The checked-in configuration
disables the workers.dev hostname and needs an explicitly selected production
route/custom domain. Static assets come only from the filtered live share build.

`LOCAL_DEVELOPMENT=true` skips Turnstile/proxy authentication only for incoming
loopback URLs with loopback origins. Direct HTTP upstreams must also be loopback.
The RunPod adapter always requires its own API key, even in development. A
public URL with that flag fails closed. The local adapter must bind only loopback
and discard/ignore spoofed forwarded IP headers. It must never be exposed through
a public tunnel. Production requires HTTPS, authentication secrets, and Cloudflare's
client IP header. No CORS access is enabled.

## Admission, retention, and limits

One SQLite-backed Durable Object serializes admission globally. It keeps one
current UTC-day counter record, one model config cached for ten minutes, and
request-ID tombstones with a 48-hour idempotency window. Tombstones have no request
contents and expire logically after 48 hours; expired records are removed during
the next daily admission cleanup. Traffic is capped at 150 admitted GPU calls a
day (100 generation attempts plus 50 warmups). Anonymous browser and keyed IP-hash
counters rotate at UTC midnight. No raw IPs, prompts, images, answers, challenge
tokens, or credentials are stored or logged by application code. Platform-level
retention and logging still require the account owner's review.

| Limit | Generation | Warmup |
| --- | ---: | ---: |
| Per signed browser cookie / UTC day | 5 | 3 |
| Per HMAC-hashed IP / UTC day | 10 | 6 |
| Global / UTC day | 100 | 50 |

Both kinds also share a three-second browser and one-second IP burst gap. Only
one admitted GPU request can be in flight; the next gets a busy response rather
than joining a billable queue. Requests consume allowance when admitted, including
backend errors or client disconnects. Reusing an admitted UUID within 48 hours
returns a duplicate error and **does not replay the GPU call or retain its answer**.
A new UUID is a new billable attempt. A cookie reset cannot bypass the IP/global
limits. These are request limits, **not a dollar spending cap**.

Uploads are bounded while reading the body, not just via Content-Length. Decoded
files are capped at 5 MiB; only JPEG/PNG/WebP signatures are accepted. Questions are
at most 2,000 characters. Output requests are at most 128 tokens and never exceed
the backend-advertised limit. The chosen visual-token count and fixed important
ratio must match the current server configuration. The baseline 576-token option
must be present. A fake/not-ready backend cannot admit generation.

## Backend obligations and timeout limits

A direct HTTP backend must implement authenticated `POST /warmup` and `POST /generate`.
`/warmup` must return the model config when ready; `/generate` must return the exact
request ID plus actual execution metadata. Config must report real token options,
fixed ratio, hardware, model, method, git revision, and `server_mode`. The gateway
does not modify serving or measurement code and does not fabricate timing results.

Backend configuration must enforce one container/one concurrent execution, bounded
image dimensions and safe decoding, output-token limits, **a hard execution deadline
of at most 180 seconds**, and scale-to-zero after at most **120 seconds idle**. Use 5 seconds for RunPod.
The Worker times out upstream I/O after 120 seconds. A timeout or broken response
holds the admission lease for 240 seconds from admission. A completed direct HTTP response or a terminal RunPod job releases admission sooner. A disconnected
browser or aborted HTTP request does **not** prove that GPU work stopped. Only the
backend's deadline/serialization and the hosting owner's spend cap can bound that
work; the lease alone is not sufficient. The gateway never automatically retries.

Turning `LIVE_ENABLED=false` immediately refuses new calls, including warmups. It
cannot cancel an already running backend operation. The account owner must retain
a backend shutdown/kill switch and monitor actual charges.

## References used

- [SQLite-backed Durable Object storage](https://developers.cloudflare.com/durable-objects/api/sqlite-storage-api/)
- [SQLite namespace configuration](https://developers.cloudflare.com/durable-objects/best-practices/access-durable-objects-storage/)
- [Turnstile server-side validation](https://developers.cloudflare.com/turnstile/get-started/server-side-validation/)
- [Modal proxy authentication](https://modal.com/docs/guide/webhook-proxy-auth)
