// Public Hugging Face inputs only. No tokens, external media files, or local uploads.

const MiB = 1024 ** 2
const limits = 'Browser download limit reached. Use Nightbench Inspect locally.'
const incompatible = 'Expected complete LeRobot data with finite float32 state and action vectors.'
const hex = Array.from({ length: 256 }, (_, i) => i.toString(16).padStart(2, '0'))

export function requireThat(ok, reason = incompatible) {
  if (!ok) throw new Error(reason)
}
export function integer(v) {
  const n = Number(v)
  requireThat((typeof v === 'number' || typeof v === 'bigint') && Number.isSafeInteger(n) && n >= 0)
  return n
}
export async function digest(data) {
  const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', data))
  return Array.from(bytes, n => hex[n]).join('')
}

// Stop reading as soon as the byte limit is reached, even on streamed responses.
export async function download(path, maxBytes) {
  let response
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      response = await fetch('https://huggingface.co/' + path, {
        credentials: 'omit', referrerPolicy: 'no-referrer', signal: AbortSignal.timeout(60000)
      })
      if (attempt || ![502, 503, 504].includes(response.status)) break
      await response.body?.cancel()
    } catch (error) {
      if (error.name === 'TimeoutError') throw new Error('The Hub took too long to respond. Try a smaller dataset.')
      if (attempt) throw new Error('The browser could not reach the Hub. Try again, use an example, or run the local CLI.')
    }
    await new Promise(resolve => setTimeout(resolve, 750))
  }
  requireThat(response.ok, response.status === 429
    ? 'Hugging Face is rate limiting downloads. Please try again later.'
    : 'Could not read this public dataset. Check its ID, revision, and access settings.')
  const reader = response.body.getReader()
  const chunks = []
  let total = 0
  try {
    requireThat(Number(response.headers.get('Content-Length')) <= maxBytes, limits)
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      total += value.length
      requireThat(total <= maxBytes, limits)
      chunks.push(value)
    }
  } finally {
    await reader.cancel().catch(() => {})
  }
  return new Blob(chunks).arrayBuffer()
}
export function json(bytes) {
  try { return JSON.parse(new TextDecoder().decode(bytes)) }
  catch { throw new Error('This dataset has unreadable metadata.') }
}

