import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from 'react'
import { AlertCircle, RotateCcw } from 'lucide-react'
import { mediaUrl } from '../api/client'

type AuthImageProps = {
  contentId: string
  mediaId: string
  alt?: string
  className?: string
  imgClassName?: string
  /** 进入视口后再请求；内容库网格建议开启 */
  lazy?: boolean
  aspectRatio?: string
  style?: CSSProperties
}

const MAX_BLOB_CACHE = 200
const blobCache = new Map<string, string>()
const mountedCounts = new Map<string, number>()
const inflightLoads = new Map<string, Promise<string>>()

function cacheKey(contentId: string, mediaId: string) {
  return `${contentId}/${mediaId}`
}

function getCachedBlob(key: string): string | null {
  const existing = blobCache.get(key)
  if (!existing) return null
  // Refresh LRU order
  blobCache.delete(key)
  blobCache.set(key, existing)
  return existing
}

function putCachedBlob(key: string, objectUrl: string): string {
  const existing = blobCache.get(key)
  if (existing) {
    if (existing !== objectUrl) {
      URL.revokeObjectURL(objectUrl)
    }
    blobCache.delete(key)
    blobCache.set(key, existing)
    return existing
  }

  while (blobCache.size >= MAX_BLOB_CACHE) {
    let victimKey: string | undefined
    for (const candidateKey of blobCache.keys()) {
      if ((mountedCounts.get(candidateKey) ?? 0) === 0) {
        victimKey = candidateKey
        break
      }
    }
    if (!victimKey) {
      victimKey = blobCache.keys().next().value
    }
    if (!victimKey) break
    const victimUrl = blobCache.get(victimKey)
    blobCache.delete(victimKey)
    if (victimUrl && (mountedCounts.get(victimKey) ?? 0) === 0) {
      URL.revokeObjectURL(victimUrl)
    }
  }

  blobCache.set(key, objectUrl)
  return objectUrl
}

function loadMediaBlobUrl(contentId: string, mediaId: string): Promise<string> {
  const key = cacheKey(contentId, mediaId)
  const cached = getCachedBlob(key)
  if (cached) {
    return Promise.resolve(cached)
  }

  const inflight = inflightLoads.get(key)
  if (inflight) {
    return inflight
  }

  const promise = (async () => {
    const response = await fetch(mediaUrl(contentId, mediaId), { credentials: 'include' })
    if (!response.ok) {
      if (response.status === 401 && typeof window !== 'undefined') {
        window.dispatchEvent(new CustomEvent('auth:unauthorized'))
      }
      const detail =
        response.status === 401
          ? '未登录或会话过期'
          : response.status === 410
            ? '原图已缺失'
            : `加载失败 (${response.status})`
      throw new Error(detail)
    }
    const blob = await response.blob()
    return putCachedBlob(key, URL.createObjectURL(blob))
  })().finally(() => {
    inflightLoads.delete(key)
  })

  inflightLoads.set(key, promise)
  return promise
}

export function AuthImage({
  contentId,
  mediaId,
  alt = '',
  className,
  imgClassName = 'h-full w-full object-cover',
  lazy = true,
  aspectRatio,
  style,
}: AuthImageProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const activeKeyRef = useRef(cacheKey(contentId, mediaId))
  const [visible, setVisible] = useState(!lazy)
  const [retryCount, setRetryCount] = useState(0)
  const [src, setSrc] = useState<string | null>(() => {
    if (!contentId || !mediaId) return null
    return getCachedBlob(cacheKey(contentId, mediaId))
  })
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (!contentId || !mediaId || !src) return
    const key = cacheKey(contentId, mediaId)
    mountedCounts.set(key, (mountedCounts.get(key) ?? 0) + 1)
    return () => {
      const next = (mountedCounts.get(key) ?? 1) - 1
      if (next <= 0) {
        mountedCounts.delete(key)
        if (blobCache.get(key) !== src) {
          URL.revokeObjectURL(src)
        }
      } else {
        mountedCounts.set(key, next)
      }
    }
  }, [contentId, mediaId, src])

  useEffect(() => {
    if (!lazy) {
      setVisible(true)
      return
    }
    const node = containerRef.current
    if (!node || typeof IntersectionObserver === 'undefined') {
      setVisible(true)
      return
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setVisible(true)
          observer.disconnect()
        }
      },
      { rootMargin: '200px' },
    )
    observer.observe(node)
    return () => observer.disconnect()
  }, [lazy])

  useLayoutEffect(() => {
    if (!contentId || !mediaId) {
      setSrc(null)
      return
    }
    const key = cacheKey(contentId, mediaId)
    const cached = getCachedBlob(key)
    if (cached) {
      activeKeyRef.current = key
      setSrc(cached)
      setError('')
      setLoading(false)
    } else if (key !== activeKeyRef.current) {
      activeKeyRef.current = key
      setSrc(null)
      setError('')
    }
  }, [contentId, mediaId])

  useEffect(() => {
    if (!visible || !contentId || !mediaId) return

    const key = cacheKey(contentId, mediaId)
    const cached = getCachedBlob(key)
    if (cached) {
      activeKeyRef.current = key
      setSrc(cached)
      setError('')
      setLoading(false)
      return
    }

    if (key !== activeKeyRef.current) {
      setSrc(null)
      activeKeyRef.current = key
    }

    let cancelled = false
    setLoading(true)
    setError('')

    const load = async () => {
      try {
        const objectUrl = await loadMediaBlobUrl(contentId, mediaId)
        if (cancelled) return
        setSrc(objectUrl)
        setLoading(false)
      } catch (err) {
        if (!cancelled) {
          setSrc(null)
          setError(err instanceof Error ? err.message : '无法加载图片')
          setLoading(false)
        }
      }
    }

    void load()
    return () => {
      cancelled = true
    }
  }, [visible, contentId, mediaId, retryCount])

  const triggerRetry = () => {
    if (!contentId || !mediaId) return
    const key = cacheKey(contentId, mediaId)
    const stale = blobCache.get(key)
    if (stale && (mountedCounts.get(key) ?? 0) === 0) {
      URL.revokeObjectURL(stale)
    }
    blobCache.delete(key)
    setError('')
    setRetryCount((count) => count + 1)
  }

  const containerStyle = aspectRatio ? { aspectRatio, ...style } : { ...style }

  return (
    <div
      ref={containerRef}
      style={{ containerType: 'inline-size', ...containerStyle }}
      className={['relative h-full w-full bg-elevated/60', className].filter(Boolean).join(' ')}
    >
      {src ? (
        <img src={src} alt={alt} className={imgClassName} draggable={false} />
      ) : error ? (
        <div className="flex h-full w-full flex-col items-center justify-center gap-1 overflow-hidden px-1.5 py-1.5 text-center">
          <AlertCircle size={16} className="shrink-0 text-danger" />
          <span className="line-clamp-1 hidden max-w-full text-[0.7rem] font-medium text-muted @[120px]:block">
            {error}
          </span>
          <span
            role="button"
            tabIndex={0}
            aria-label="重试加载图片"
            title="重试加载图片"
            onClick={(event) => {
              event.preventDefault()
              event.stopPropagation()
              triggerRetry()
            }}
            onKeyDown={(event) => {
              if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault()
                event.stopPropagation()
                triggerRetry()
              }
            }}
            className="mt-0.5 inline-flex min-h-7 min-w-7 cursor-pointer items-center justify-center gap-1 rounded-md border border-line-strong bg-surface px-1.5 py-0.5 text-[11px] font-medium text-ink transition-colors hover:bg-overlay select-none"
          >
            <RotateCcw size={11} />
            <span className="hidden @[120px]:inline">重试</span>
          </span>
        </div>
      ) : (
        <div
          className={`grid h-full w-full place-items-center px-3 text-center text-xs text-subtle ${
            visible && loading ? 'animate-pulse bg-elevated/80' : 'bg-elevated/40'
          }`}
        >
          {visible && loading ? <span className="sr-only">正在加载图片…</span> : null}
        </div>
      )}
    </div>
  )
}