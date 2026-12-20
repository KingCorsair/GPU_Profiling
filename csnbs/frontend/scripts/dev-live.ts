/** Loopback only. The live Playground can start a paid GPU when explicitly configured. */
import { createServer as createHTTPServer } from 'node:http';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { randomBytes } from 'node:crypto';
import { Readable } from 'node:stream';
import { parseEnv } from 'node:util';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { handleLiveRequest, LiveAdmission, LIVE_LIMITS, runpodEndpoint } from '../gateway/worker.ts';
import type { DurableStorage, GatewayEnv } from '../gateway/worker.ts';

// The signed sessions and daily counters are temporary in development. Persist
// just the RunPod allowance so restarting Vite cannot renew a month's quota.
const budgetDir = new URL('../.runpod-budget.local/', import.meta.url);
class LocalStorage implements DurableStorage {
  private values = new Map<string, unknown>();
  async get<T>(key: string): Promise<T | undefined> {
    if (/^runpod-month-\d{4}-\d{2}$/.test(key)) {
      try { return JSON.parse(await readFile(new URL(key, budgetDir), 'utf8')); }
      catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error; }
    }
    return structuredClone(this.values.get(key)) as T | undefined;
  }
  async put<T>(key: string, value: T): Promise<void> {
    if (/^runpod-month-\d{4}-\d{2}$/.test(key)) {
      await mkdir(budgetDir, { recursive: true, mode: 0o700 });
      // Preserve the previous reservation if a write is interrupted. The
      // single local gateway serializes updates before submitting GPU work.
      const pending = new URL(key + '.tmp', budgetDir);
      await writeFile(pending, JSON.stringify(value), { mode: 0o600, flush: true });
      await rename(pending, new URL(key, budgetDir));
    } else this.values.set(key, structuredClone(value));
  }
  async delete(key: string): Promise<boolean> { return this.values.delete(key); }
  async list<T>(options: { prefix?: string; limit?: number } = {}): Promise<Map<string, T>> {
    return new Map([...this.values.entries()].filter(([key]) => key.startsWith(options.prefix ?? '')).sort(([a], [b]) => a.localeCompare(b))
      .slice(0, options.limit ?? Infinity).map(([key, value]) => [key, structuredClone(value) as T]));
  }
}

const directory = fileURLToPath(new URL('../', import.meta.url));
// Vite debug logging prints the values returned by loadEnv. Read private
// gateway settings separately, keeping development file and shell precedence.
const localSettings: Record<string, string> = {};
for (const name of ['.env', '.env.local', '.env.development', '.env.development.local']) {
  try {
    Object.assign(localSettings, parseEnv(await readFile(new URL('../' + name, import.meta.url), 'utf8')));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
  }
}
const settings: NodeJS.ProcessEnv = { ...localSettings, ...process.env };
const port = Number(settings.LIVE_DEV_PORT || '5180');
if (!Number.isInteger(port) || port < 1024 || port > 65535 || port === 8787) throw new Error('LIVE_DEV_PORT must be an available port from 1024 to 65535, other than 8787.');
const upstream = settings.LIVE_LOCAL_UPSTREAM_URL?.trim();
const provider = settings.MODEL_PROVIDER?.trim() || 'http';
if (!['http', 'runpod'].includes(provider)) throw new Error('MODEL_PROVIDER must be http or runpod.');
const runpod = provider === 'runpod';
const checkOnly = process.argv.includes('--check-runpod');
const connection = {
  MODEL_UPSTREAM_URL: upstream,
  RUNPOD_ENDPOINT_ID: settings.RUNPOD_ENDPOINT_ID?.trim(),
  RUNPOD_API_KEY: settings.RUNPOD_API_KEY?.trim(),
};
if (runpod || checkOnly) {
  const endpoint = runpodEndpoint(connection);
  if (!endpoint) {
    console.error('Set RUNPOD_ENDPOINT_ID and RUNPOD_API_KEY in .env.local and remove LIVE_LOCAL_UPSTREAM_URL.');
    process.exit(1);
  }
  if (checkOnly) {
    // Explicit connectivity check only. Never submit a job to test the key.
    try {
      const response = await fetch(`${endpoint}/health`, {
        headers: { authorization: `Bearer ${connection.RUNPOD_API_KEY}` },
        redirect: 'error', signal: AbortSignal.timeout(15_000),
      });
      if (!response.ok) {
        console.error(`RunPod health check returned HTTP ${response.status}. Check the endpoint ID and key permissions.`);
        process.exit(1);
      }
      const data = await response.json();
      if (!data?.workers || !data?.jobs) throw new Error('Invalid response');
      console.log('RunPod accepted the health check. No GPU job submitted. Model readiness has not been tested.');
      if (!runpod) console.log('Set MODEL_PROVIDER=runpod to enable the live Playground.');
    } catch {
      console.error('Could not get a valid RunPod health response. Check connectivity and endpoint type.');
      process.exit(1);
    }
    process.exit(0);
  }
}
if (upstream) {
  const url = new URL(upstream);
  if (!['localhost', '127.0.0.1', '[::1]'].includes(url.hostname) || !['http:', 'https:'].includes(url.protocol)
      || url.username || url.password || url.search || url.hash) throw new Error('LIVE_LOCAL_UPSTREAM_URL must be a loopback HTTP(S) URL without credentials, query, or fragment.');
}

// Production environment variables cannot turn this loopback helper into a public gateway.
const admission = new LiveAdmission({ storage: new LocalStorage() });
const env: GatewayEnv = {
  LIVE_ENABLED: upstream || runpod ? 'true' : 'false', LOCAL_DEVELOPMENT: 'true',
  ALLOWED_ORIGINS: [`http://127.0.0.1:${port}`, `http://localhost:${port}`].join(','),
  MODEL_PROVIDER: provider,
  ...connection,
  COOKIE_SECRET: randomBytes(32).toString('hex'), IP_HASH_SECRET: randomBytes(32).toString('hex'),
  LIVE_LIMITER: { idFromName: name => name, get: () => admission },
};

const gateway = createHTTPServer(async (incoming, outgoing) => {
  try {
    // Never honor a caller-supplied Host or forwarded address for the development bypass.
    const path = incoming.url || '/';
    if (!path.startsWith('/') || path.startsWith('//')) { outgoing.writeHead(400); outgoing.end(); return; }
    const headers = new Headers();
    for (const [key, value] of Object.entries(incoming.headers)) {
      if (value && !['host', 'cf-connecting-ip', 'x-forwarded-for', 'x-forwarded-host'].includes(key)) headers.set(key, Array.isArray(value) ? value.join(', ') : value);
    }
    const request = new Request(`http://127.0.0.1:8787${path}`, {
      method: incoming.method, headers,
      ...(!['GET', 'HEAD'].includes(incoming.method || 'GET') ? { body: Readable.toWeb(incoming), duplex: 'half' } : {}),
    } as RequestInit);
    const response = await handleLiveRequest(request, env);
    outgoing.writeHead(response.status, Object.fromEntries(response.headers.entries()));
    outgoing.end(Buffer.from(await response.arrayBuffer()));
  } catch {
    if (!outgoing.headersSent) outgoing.writeHead(503, { 'content-type': 'application/json', 'cache-control': 'no-store' });
    outgoing.end(JSON.stringify({ error: { code: 'gateway_unavailable', message: 'The local demo connection is unavailable.' } }));
  }
});
gateway.requestTimeout = 30_000;
gateway.headersTimeout = 15_000;

await new Promise<void>((resolve, reject) => { gateway.once('error', reject); gateway.listen(8787, '127.0.0.1', resolve); });
try {
  const vite = await createViteServer({ root: directory, mode: 'live', server: { host: '127.0.0.1', port, strictPort: true } });
  await vite.listen();
  console.log(`Live Playground: http://127.0.0.1:${port}/#/playground`);
  if (runpod) console.log(`RunPod configured. Start GPU submits a paid warmup. Each GPU call reserves ${LIVE_LIMITS.runpodReservationCents} cents of the $${LIVE_LIMITS.runpodMonthlyCents / 100} monthly demo allowance.`);
  else console.log(upstream ? 'Local model connection configured; only visiting Playground can trigger model work.' : 'No model connected. The interface will show its unavailable-service state.');
  console.log('The local gateway does not provision cloud resources.');
  const stop = async () => { await vite.close(); gateway.closeAllConnections(); gateway.close(); };
  process.once('SIGINT', () => void stop());
  process.once('SIGTERM', () => void stop());
} catch (error) {
  gateway.closeAllConnections(); gateway.close();
  throw error;
}
