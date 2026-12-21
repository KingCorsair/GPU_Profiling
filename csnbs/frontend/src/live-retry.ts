import { liveErrorMessage } from './live-api';

export function retryLabel(until: number, now: number) {
  const seconds = Math.ceil((until - now) / 1000);
  if (seconds <= 0) return null;
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor(seconds / 60) % 60;
  return `Retry in ${hours ? hours + 'h ' : ''}${hours || minutes ? minutes + 'm ' : ''}${seconds % 60}s`;
}

// Sleeping tabs can miss ticks. Always recompute from the same deadline.
export function watchRetry(until: number, onChange: (label: string | null) => void, visibility: EventTarget = document) {
  let timer: ReturnType<typeof setTimeout>;
  function stop() {
    clearTimeout(timer);
    visibility.removeEventListener('visibilitychange', update);
  }
  function update() {
    clearTimeout(timer);
    const now = Date.now();
    const label = retryLabel(until, now);
    if (label === null) stop();
    else timer = setTimeout(update, (until - now) % 1000 || 1000);
    onChange(label);
  }
  visibility.addEventListener('visibilitychange', update);
  update();
  return stop;
}

const titles: Record<string, string> = {
  monthly_limit: 'Monthly limit reached', quota_exceeded: 'Daily limit reached',
  rate_limited: 'Rate limited', busy: 'Busy', starting: 'Starting', off: 'Offline', disabled: 'Offline',
  runpod_queue_timeout: 'GPU wait timed out', upstream_timeout: 'Request timed out',
  verification_failed: 'Verification needed', upstream_unavailable: 'Connection failed',
  gateway_unavailable: 'Gateway unavailable',
};

export function connectionIssue(code: string, runpod: boolean) {
  const title = titles[code] ?? 'Connection needed';
  if (code === 'monthly_limit') return { title, detail: 'The GPU allowance resets on the first day of next month at 00:00 UTC.' };
  if (code === 'quota_exceeded') return { title, detail: 'The daily demo allowance resets at 00:00 UTC.' };
  const reason = code === 'off' ? 'The model reported that it is offline.'
    : runpod && code === 'upstream_timeout' ? 'RunPod did not confirm completion. The request may still be waiting for GPU capacity or running.'
    : liveErrorMessage(code);
  const detail = runpod && code !== 'disabled' ? reason + ' A manual retry can incur another charge.' : reason;
  return { title, detail };
}
