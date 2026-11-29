import type { ApiError } from './types'

const API_BASE = import.meta.env.VITE_API_BASE ?? ''

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`
}

function getCookie(name: string): string | null {
  const match = document.cookie.match(new RegExp(`(?:^|; )${name.replace(/[$()*+.?[\\\]^{|}]/g, '\\$&')}=([^;]*)`))
  return match ? decodeURIComponent(match[1]) : null
}

function dispatchUnauthorized(): void {
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent('auth:unauthorized'))
  }
}

let csrfRefreshPromise: Promise<boolean> | null = null

function refreshSessionCsrf(): Promise<boolean> {
  if (csrfRefreshPromise) return csrfRefreshPromise
  csrfRefreshPromise = (async () => {
    try {
      const res = await fetch(`${API_BASE}/api/v1/auth/session`, {
        method: 'GET',
        credentials: 'include',
      })
      return res.ok
    } catch {
      return false
    } finally {
      csrfRefreshPromise = null
    }
  })()
  return csrfRefreshPromise
}

export class HttpError extends Error {
  status: number
  detail: string

  constructor(status: number, detail: string) {
    super(detail)
    this.status = status
    this.detail = detail
  }
}

function formatDetail(payload: ApiError | string | null, fallback: string): string {
  if (!payload) return fallback
  if (typeof payload === 'string') return payload
  if (typeof payload.detail === 'string') return payload.detail
  if (Array.isArray(payload.detail)) {
    return payload.detail.map((item) => item.msg || JSON.stringify(item)).join('; ')
  }
  return fallback
}

export async function api<T>(
  path: string,
  options: RequestInit & { json?: unknown; formData?: FormData; idempotencyKey?: string } = {},
): Promise<T> {
  const headers = new Headers(options.headers || {})
  const method = (options.method || 'GET').toUpperCase()
  const isAuthBootstrap =
    path.startsWith('/api/v1/auth/login') ||
    path.startsWith('/api/v1/auth/setup') ||
    path.startsWith('/api/v1/auth/session')
  const isMutation = method !== 'GET' && method !== 'HEAD' && method !== 'OPTIONS'

  if (options.json !== undefined) {
    headers.set('Content-Type', 'application/json')
  }
  if (isMutation) {
    let csrf = getCookie('preference_platform_csrf')
    if (!csrf && !isAuthBootstrap) {
      await refreshSessionCsrf()
      csrf = getCookie('preference_platform_csrf')
    }
    if (csrf) {
      headers.set('X-CSRF-Token', csrf)
    }
  }
  if (options.idempotencyKey) {
    headers.set('Idempotency-Key', options.idempotencyKey)
  }

  const body =
    options.formData ?? (options.json !== undefined ? JSON.stringify(options.json) : options.body)
  const isStreamBody =
    typeof ReadableStream !== 'undefined' && options.body instanceof ReadableStream

  const doFetch = () =>
    fetch(apiUrl(path), {
      ...options,
      headers,
      credentials: 'include',
      body,
    })

  let response = await doFetch()

  if (response.status === 403 && isMutation && !isAuthBootstrap && !isStreamBody) {
    const refreshed = await refreshSessionCsrf()
    const csrf = getCookie('preference_platform_csrf')
    if (refreshed && csrf) {
      headers.set('X-CSRF-Token', csrf)
      response = await doFetch()
    }
  }

  if (response.status === 204) {
    return undefined as T
  }

  const contentType = response.headers.get('content-type') || ''
  const isJson = contentType.includes('application/json')
  const payload = isJson ? await response.json() : await response.text()

  if (!response.ok) {
    if (response.status === 401 && !isAuthBootstrap) {
      dispatchUnauthorized()
    }
    throw new HttpError(response.status, formatDetail(payload as ApiError, `请求失败 (${response.status})`))
  }
  return payload as T
}

export function mediaUrl(contentId: string, mediaId: string): string {
  return apiUrl(`/api/v1/contents/${contentId}/media/${mediaId}`)
}

export function magnetSummary(magnet: string): string {
  if (!magnet) return '无磁力链接'
  const match = magnet.match(/btih:([a-fA-F0-9]{8,40})/i)
  if (match) return `magnet …${match[1].slice(0, 8).toLowerCase()}`
  return magnet.length > 36 ? `${magnet.slice(0, 36)}…` : magnet
}

export async function copyText(text: string): Promise<void> {
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text)
      return
    } catch {
      // Fall through for browsers that expose Clipboard API but deny its use.
    }
  }

  const textarea = document.createElement('textarea')
  textarea.value = text
  textarea.readOnly = true
  textarea.setAttribute('aria-hidden', 'true')
  Object.assign(textarea.style, {
    position: 'fixed',
    inset: '0 auto auto 0',
    width: '1px',
    height: '1px',
    opacity: '0',
    fontSize: '16px',
  })
  document.body.appendChild(textarea)
  textarea.select()
  textarea.setSelectionRange(0, text.length)

  try {
    if (!document.execCommand('copy')) throw new Error('copy command was rejected')
  } finally {
    textarea.remove()
  }
}
