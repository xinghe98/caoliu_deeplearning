import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  ArrowUp,
  CheckCircle2,
  Download,
  Image as ImageIcon,
  RefreshCw,
  RotateCcw,
  Search,
  X,
} from 'lucide-react'
import { contentApi, jobsApi, xunleiApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import { AuthImage } from '../components/AuthImage'
import { useToast } from '../components/Toast'
import { clampProgress } from '../components/content/XunleiPushPanel'
import type { ContentRead, DownloadSummaryRead } from '../api/types'

const PAGE_SIZE = 24

const LIBRARY_TABS = [
  ['all', '全部'],
  ['1', '喜欢'],
  ['0', '不喜欢'],
  ['unwatched_complete', '已下未看'],
  ['xunlei_any', '迅雷下载'],
  ['watched', '已看过'],
  ['unlabeled', '未标注'],
] as const

type LibraryTab = (typeof LIBRARY_TABS)[number][0]

function isLibraryTab(value: string | null): value is LibraryTab {
  return LIBRARY_TABS.some(([tab]) => tab === value)
}

function labelText(item: ContentRead) {
  if (item.current_label === 1) return item.is_watched ? '喜欢 · 已看' : '喜欢'
  if (item.current_label === 0) return item.is_watched ? '不喜欢 · 已看' : '不喜欢'
  if (item.is_watched) return '已看过'
  return '未标注'
}

function scoreText(item: ContentRead) {
  if (item.probability == null) return '待预测'
  return `${(item.probability * 100).toFixed(0)}%`
}

function isPositivePrediction(item: ContentRead) {
  const threshold = item.decision_threshold ?? 0.5
  if (item.prediction != null) return item.prediction === 1
  return item.probability != null && item.probability >= threshold
}

function crawledAtText(createdAt: string) {
  const time = new Date(createdAt)
  if (Number.isNaN(time.getTime())) return '未知'
  return `采集于 ${time.toLocaleDateString('zh-CN')}`
}

function labeledAtText(labeledAt: string | null | undefined) {
  if (!labeledAt) return null
  const time = new Date(labeledAt)
  if (Number.isNaN(time.getTime())) return null
  const y = time.getFullYear()
  const m = String(time.getMonth() + 1).padStart(2, '0')
  const d = String(time.getDate()).padStart(2, '0')
  return `标注于 ${y}/${m}/${d}`
}

function coverDownloadBadge(download: DownloadSummaryRead) {
  const pct = clampProgress(download.progress)
  if (download.phase === 'complete') {
    return {
      text: '已下载',
      className: 'text-jade',
      kind: 'complete' as const,
      pct,
    }
  }
  if (download.phase === 'running') {
    return {
      text: '下载中',
      className: 'text-accent',
      kind: 'running' as const,
      pct,
    }
  }
  if (download.phase === 'pending') {
    return {
      text: '排队中',
      className: 'text-warn',
      kind: 'idle' as const,
      pct,
    }
  }
  if (download.phase === 'paused') {
    return {
      text: '已暂停',
      className: 'text-muted',
      kind: 'idle' as const,
      pct,
    }
  }
  if (download.phase === 'error') {
    return {
      text: '下载异常',
      className: 'text-danger',
      kind: 'error' as const,
      pct,
    }
  }
  return {
    text: '任务缺失',
    className: 'text-muted',
    kind: 'idle' as const,
    pct,
  }
}

function useDebouncedValue<T>(value: T, delayMs: number): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const timer = window.setTimeout(() => setDebounced(value), delayMs)
    return () => window.clearTimeout(timer)
  }, [value, delayMs])
  return debounced
}

export function LibraryPage() {
  const queryClient = useQueryClient()
  const { push } = useToast()
  const [searchParams, setSearchParams] = useSearchParams()
  const rawTab = searchParams.get('tab')
  const label: LibraryTab = isLibraryTab(rawTab) ? rawTab : '1'
  const urlQuery = searchParams.get('q') ?? ''

  const [searchInput, setSearchInput] = useState(() => urlQuery)
  const lastSyncedQueryRef = useRef(urlQuery)
  const debouncedSearch = useDebouncedValue(searchInput.trim(), 300)
  const [showTop, setShowTop] = useState(false)
  const sentinelRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (urlQuery !== lastSyncedQueryRef.current) {
      lastSyncedQueryRef.current = urlQuery
      setSearchInput(urlQuery)
    }
  }, [urlQuery])

  useEffect(() => {
    if (debouncedSearch === lastSyncedQueryRef.current) return
    lastSyncedQueryRef.current = debouncedSearch
    setSearchParams(
      (prev) => {
        const next = new URLSearchParams(prev)
        if (debouncedSearch) next.set('q', debouncedSearch)
        else next.delete('q')
        return next
      },
      { replace: true },
    )
  }, [debouncedSearch, setSearchParams])

  const handleTabChange = useCallback(
    (nextTab: LibraryTab) => {
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev)
          if (nextTab === '1') next.delete('tab')
          else next.set('tab', nextTab)
          return next
        },
        { replace: true },
      )
    },
    [setSearchParams],
  )

  const clearSearch = useCallback(() => {
    lastSyncedQueryRef.current = ''
    setSearchInput('')
    setSearchParams(
      (prev) => {
        const next = new URLSearchParams(prev)
        next.delete('q')
        return next
      },
      { replace: true },
    )
  }, [setSearchParams])

  const resetFiltersAndSearch = useCallback(() => {
    lastSyncedQueryRef.current = ''
    setSearchInput('')
    setSearchParams(
      (prev) => {
        const next = new URLSearchParams(prev)
        next.set('tab', 'all')
        next.delete('q')
        return next
      },
      { replace: true },
    )
  }, [setSearchParams])

  const query = useInfiniteQuery({
    queryKey: ['contents', label, debouncedSearch],
    initialPageParam: null as string | null,
    queryFn: ({ pageParam }) => {
      const q = debouncedSearch || undefined
      if (label === '1') return contentApi.list({ label: 1, limit: PAGE_SIZE, cursor: pageParam, q })
      if (label === '0') return contentApi.list({ label: 0, limit: PAGE_SIZE, cursor: pageParam, q })
      if (label === 'unwatched_complete') {
        return contentApi.list({
          download_filter: 'unwatched_complete',
          limit: PAGE_SIZE,
          cursor: pageParam,
          q,
        })
      }
      if (label === 'xunlei_any') {
        return contentApi.list({ download_filter: 'any', limit: PAGE_SIZE, cursor: pageParam, q })
      }
      if (label === 'unlabeled') return contentApi.list({ unlabeled: true, limit: PAGE_SIZE, cursor: pageParam, q })
      if (label === 'watched') return contentApi.list({ watched: true, limit: PAGE_SIZE, cursor: pageParam, q })
      return contentApi.list({ limit: PAGE_SIZE, cursor: pageParam, q })
    },
    getNextPageParam: (lastPage) => lastPage.next_cursor ?? undefined,
    refetchInterval: 15_000,
  })

  const syncMutation = useMutation({
    mutationFn: () => xunleiApi.sync(),
    onSuccess: (res) => {
      void queryClient.invalidateQueries({ queryKey: ['contents'] })
      void queryClient.invalidateQueries({ queryKey: ['feed'] })
      void queryClient.invalidateQueries({ queryKey: ['xunlei-status'] })
      const renameNote =
        res.renamed_count && res.renamed_count > 0
          ? `，自动重命名视频 ${res.renamed_count} 条`
          : ''
      const errNote = res.error_count > 0 ? `，异常 ${res.error_count} 条` : ''
      push({
        message: `已同步迅雷状态：完成 ${res.completed_count} 条，下载中 ${res.active_count} 条${renameNote}${errNote}`,
      })
    },
    onError: (err) => {
      push({ message: err instanceof HttpError ? err.detail : '同步迅雷状态失败' })
    },
  })

  const stats = useQuery({
    queryKey: ['job-stats'],
    queryFn: jobsApi.stats,
    refetchInterval: 5000,
  })

  const items = useMemo(() => query.data?.pages.flatMap((page) => page.items) ?? [], [query.data])
  const scored = stats.data?.scored_contents ?? 0
  const total = stats.data?.contents_total ?? 0
  const remaining = (stats.data?.predict_pending ?? 0) + (stats.data?.predict_running ?? 0)
  const pct = total > 0 ? Math.min(100, Math.round((scored / total) * 100)) : 0

  useEffect(() => {
    const onScroll = () => setShowTop(window.scrollY > 400)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  useEffect(() => {
    const node = sentinelRef.current
    if (!node || typeof IntersectionObserver === 'undefined') return
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return
        if (query.hasNextPage && !query.isFetchingNextPage && !query.isFetchNextPageError) {
          void query.fetchNextPage()
        }
      },
      { rootMargin: '400px' },
    )
    observer.observe(node)
    return () => observer.disconnect()
  }, [query.hasNextPage, query.isFetchingNextPage, query.isFetchNextPageError, query.fetchNextPage, label, debouncedSearch, items.length])

  return (
    <div className="space-y-5 pb-24 sm:space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-ink sm:text-2xl">内容库</h1>
        <p className="mt-1 text-xs text-muted sm:text-sm">全量归档检索与迅雷下载状态</p>
      </div>

      <div
        role="group"
        aria-label="内容库标签筛选"
        className="-mx-3 flex max-w-[calc(100%+1.5rem)] gap-1 overflow-x-auto border-b border-line px-3 scrollbar-none sm:mx-0 sm:max-w-full sm:px-0"
      >
        {LIBRARY_TABS.map(([value, text]) => (
          <button
            key={value}
            type="button"
            aria-pressed={label === value}
            onClick={() => handleTabChange(value)}
            className={[
              'min-h-11 shrink-0 cursor-pointer whitespace-nowrap border-b-2 px-3 text-sm transition-colors duration-150',
              label === value
                ? 'border-accent font-semibold text-ink'
                : 'border-transparent text-muted hover:text-ink',
            ].join(' ')}
          >
            {text}
          </button>
        ))}
      </div>

      <div className="flex items-center gap-2">
        <div className="relative min-w-0 flex-1">
          <label htmlFor="library-search" className="sr-only">
            搜索标题
          </label>
          <Search
            size={16}
            className="pointer-events-none absolute top-1/2 left-3.5 -translate-y-1/2 text-subtle"
          />
          <input
            id="library-search"
            type="search"
            value={searchInput}
            onChange={(event) => setSearchInput(event.target.value)}
            placeholder="搜索标题关键词..."
            className="ui-input pr-10 pl-9 [&::-webkit-search-cancel-button]:hidden [&::-webkit-search-decoration]:hidden"
          />
          {searchInput ? (
            <button
              type="button"
              aria-label="清除搜索关键词"
              onClick={clearSearch}
              className="absolute top-1/2 right-1 grid h-9 w-9 -translate-y-1/2 cursor-pointer place-items-center rounded-lg text-subtle transition-colors hover:text-ink"
            >
              <X size={16} />
            </button>
          ) : null}
        </div>

        <button
          type="button"
          disabled={syncMutation.isPending}
          onClick={() => syncMutation.mutate()}
          className="ui-btn-secondary shrink-0"
        >
          <RefreshCw
            size={15}
            className={`shrink-0 text-muted ${syncMutation.isPending ? 'animate-spin' : ''}`}
          />
          <span className="sm:hidden">{syncMutation.isPending ? '同步中' : '同步'}</span>
          <span className="hidden sm:inline">{syncMutation.isPending ? '同步中…' : '同步迅雷'}</span>
        </button>
      </div>

      {remaining > 0 || (total > 0 && scored < total) ? (
        <div className="rounded-xl border border-line bg-surface p-3.5 sm:p-4">
          <div className="flex items-center justify-between gap-3 text-xs">
            <span className="min-w-0 truncate text-muted">
              模型{stats.data?.active_model_version ? ` (${stats.data.active_model_version})` : ''} 预测打分进度 ({scored}/{total}{remaining > 0 ? `，剩${remaining}` : ''})
            </span>
            <span className="shrink-0 font-mono font-medium tabular-nums text-ink">{pct}%</span>
          </div>
          <div className="ui-progress mt-2.5">
            <div
              className="ui-progress-fill bg-model"
              style={{ transform: `scaleX(${pct / 100})` }}
            />
          </div>
        </div>
      ) : null}

      {query.isLoading ? <LibrarySkeleton /> : null}
      {query.isError ? (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-danger/40 bg-danger/10 p-4 text-sm text-danger"
        >
          <span>内容库无法加载，请检查服务连接后重试。</span>
          <button
            type="button"
            onClick={() => void query.refetch()}
            className="ui-btn-secondary shrink-0"
          >
            <RefreshCw size={14} /> 重新加载
          </button>
        </div>
      ) : null}

      {!query.isLoading && !query.isError ? (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 sm:gap-4 lg:grid-cols-4 xl:grid-cols-5">
          {items.map((item) => {
            const cover = item.media[0]
            const dlBadge = item.download ? coverDownloadBadge(item.download) : null
            return (
              <Link
                key={item.id}
                to={`/library/${item.id}`}
                state={{ fromLibrary: true }}
                className="group flex min-w-0 flex-col overflow-hidden rounded-xl border border-line bg-surface transition-colors duration-150 hover:border-line-strong"
              >
                <div className="relative aspect-[4/3] w-full overflow-hidden bg-canvas">
                  {cover ? (
                    <AuthImage
                      contentId={item.id}
                      mediaId={cover.id}
                      lazy
                      imgClassName="h-full w-full object-cover"
                    />
                  ) : (
                    <div className="grid h-full w-full place-items-center text-subtle">
                      <ImageIcon size={24} />
                    </div>
                  )}

                  {(() => {
                    const positive = isPositivePrediction(item)
                    const threshold = item.decision_threshold ?? 0.5
                    const tooltip =
                      item.probability == null
                        ? '等待后台模型打分'
                        : `校准偏好度 ${(item.probability * 100).toFixed(1)}% · 判定阈值 ${(threshold * 100).toFixed(1)}%`
                    return (
                      <div
                        title={tooltip}
                        className="absolute top-2 right-2 inline-flex items-center gap-1 rounded-md border border-line bg-canvas/90 px-1.5 py-0.5 font-mono text-[11px] font-medium tabular-nums text-ink"
                      >
                        {positive ? <span className="h-1.5 w-1.5 rounded-full bg-model" /> : null}
                        {scoreText(item)}
                      </div>
                    )
                  })()}

                  {dlBadge && item.download ? (
                    <>
                      <div
                        title={
                          item.download.rename_status === 'renamed' &&
                          item.download.renamed_files?.length
                            ? `播放器文件名：${item.download.renamed_files[0].new_name}`
                            : `迅雷归档：${item.download.archive_name || item.title_clean}`
                        }
                        className="absolute inset-x-2 bottom-2 flex max-w-[calc(100%-1rem)] items-center justify-between gap-1.5 overflow-hidden whitespace-nowrap rounded-md border border-line bg-canvas/92 px-2 py-1 text-[11px] font-medium"
                      >
                        <span className={`flex min-w-0 items-center gap-1 truncate ${dlBadge.className}`}>
                          {dlBadge.kind === 'complete' ? (
                            <CheckCircle2 size={11} className="shrink-0" />
                          ) : dlBadge.kind === 'error' ? (
                            <AlertTriangle size={11} className="shrink-0" />
                          ) : (
                            <Download size={11} className="shrink-0" />
                          )}
                          <span className="truncate">{dlBadge.text}</span>
                        </span>
                        {item.download.phase === 'running' || item.download.phase === 'paused' ? (
                          <span className="shrink-0 font-mono tabular-nums text-ink">
                            <span className="inline-block w-[3ch] text-right">{dlBadge.pct}</span>%
                          </span>
                        ) : null}
                      </div>
                      {item.download.phase === 'running' || item.download.phase === 'paused' ? (
                        <div
                          aria-hidden="true"
                          className="absolute inset-x-0 bottom-0 h-0.5 overflow-hidden bg-accent/20"
                        >
                          <div
                            className={`h-full w-full origin-left transition-transform duration-300 ${
                              item.download.phase === 'paused' ? 'bg-muted' : 'bg-accent'
                            }`}
                            style={{ transform: `scaleX(${dlBadge.pct / 100})` }}
                          />
                        </div>
                      ) : null}
                    </>
                  ) : null}
                </div>

                <div className="min-w-0 space-y-1 p-2.5 sm:p-3">
                  <h2 className="line-clamp-2 break-words text-xs font-medium leading-snug text-ink transition-colors duration-150 group-hover:text-accent sm:text-sm">
                    {item.title_clean || '无标题'}
                  </h2>
                  <p
                    className={`truncate text-[11px] font-medium ${
                      item.current_label === 1
                        ? 'text-like'
                        : item.current_label === 0
                          ? 'text-muted'
                          : item.is_watched
                            ? 'text-jade'
                            : 'text-subtle'
                    }`}
                  >
                    {labelText(item)}
                  </p>
                  {labeledAtText(item.labeled_at) ? (
                    <p className="truncate text-[11px] tabular-nums text-subtle">
                      {labeledAtText(item.labeled_at)}
                    </p>
                  ) : null}
                  <p className="hidden truncate text-[11px] tabular-nums text-subtle sm:block">
                    {crawledAtText(item.created_at)}
                  </p>
                </div>
              </Link>
            )
          })}
        </div>
      ) : null}

      <div ref={sentinelRef} className="flex min-h-12 items-center justify-center">
        {query.isFetchingNextPage ? (
          <span
            aria-label="正在加载更多"
            className="inline-block h-6 w-6 animate-spin rounded-full border-2 border-line-strong border-t-accent"
          />
        ) : query.isFetchNextPageError ? (
          <button
            type="button"
            onClick={() => void query.fetchNextPage()}
            className="ui-btn-danger"
          >
            <RefreshCw size={14} /> 加载更多失败，点击重试
          </button>
        ) : null}
      </div>

      {!query.isLoading && !query.isError && items.length === 0 ? (
        <div className="mx-auto max-w-md py-14 text-center text-muted">
          <p className="text-sm font-semibold text-ink sm:text-base">
            {debouncedSearch ? '无相符的检索结果' : '当前筛选下暂无记录'}
          </p>
          <p className="mt-1.5 text-xs leading-relaxed text-muted">
            {debouncedSearch
              ? '尝试减少检索关键词，或一键重置筛选与搜索条件。'
              : label === 'unwatched_complete' || label === 'xunlei_any'
                ? '当前没有匹配的迅雷下载记录，可点击右上方「同步迅雷」拉取最新状态，或在待筛选页按 D 推送新资源。'
                : '可切换上方标签视图查看全部资源，或前往待筛选推荐完成标注。'}
          </p>
          {debouncedSearch !== '' || label !== 'all' ? (
            <button
              type="button"
              onClick={resetFiltersAndSearch}
              className="ui-btn-secondary mt-5"
            >
              <RotateCcw size={14} /> 重置筛选与搜索
            </button>
          ) : null}
        </div>
      ) : null}

      {showTop ? (
        <button
          type="button"
          aria-label="回到顶部"
          className="fixed right-4 bottom-[max(1.25rem,env(safe-area-inset-bottom,0px))] z-30 grid h-11 w-11 cursor-pointer place-items-center rounded-full border border-line-strong bg-elevated text-ink shadow-lg transition-colors hover:bg-overlay"
          onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
        >
          <ArrowUp size={18} />
        </button>
      ) : null}
    </div>
  )
}

function LibrarySkeleton() {
  return (
    <div
      className="grid grid-cols-2 gap-3 sm:grid-cols-3 sm:gap-4 lg:grid-cols-4 xl:grid-cols-5"
      aria-label="正在加载内容库"
    >
      {Array.from({ length: 10 }, (_, index) => (
        <div
          key={index}
          className="animate-pulse overflow-hidden rounded-xl border border-line bg-surface"
        >
          <div className="aspect-[4/3] w-full bg-elevated" />
          <div className="space-y-2 p-2.5 sm:p-3">
            <div className="h-3.5 w-4/5 rounded bg-elevated" />
            <div className="h-3 w-2/5 rounded bg-elevated" />
          </div>
        </div>
      ))}
    </div>
  )
}
