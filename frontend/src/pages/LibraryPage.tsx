import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  ArrowUp,
  CheckCircle2,
  Download,
  Image as ImageIcon,
  Layers,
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
      className: 'bg-emerald-600/90 border-emerald-300/45 text-white',
      kind: 'complete' as const,
    }
  }
  if (download.phase === 'running') {
    return {
      text: `下载中 ${pct}%`,
      className: 'bg-[#5B4EFF]/90 border-white/40 text-white',
      kind: 'running' as const,
    }
  }
  if (download.phase === 'pending') {
    return {
      text: '排队中',
      className: 'bg-slate-800/85 border-white/25 text-slate-100',
      kind: 'idle' as const,
    }
  }
  if (download.phase === 'paused') {
    return {
      text: '已暂停',
      className: 'bg-slate-800/85 border-white/25 text-slate-100',
      kind: 'idle' as const,
    }
  }
  if (download.phase === 'error') {
    return {
      text: '下载异常',
      className: 'bg-rose-600/90 border-rose-300/45 text-white',
      kind: 'error' as const,
    }
  }
  return {
    text: '任务缺失',
    className: 'bg-slate-800/85 border-white/25 text-slate-200',
    kind: 'idle' as const,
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
    <div className="space-y-3.5 sm:space-y-7 pb-16">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-2.5 sm:gap-4 border-b border-white/60 pb-3 sm:pb-5">
        <div>
          <div className="eyebrow hidden sm:flex items-center gap-1.5 text-[#5B4EFF]">
            <Layers size={13} className="text-[#5B4EFF]" />
            RESOURCE ARCHIVE
          </div>
          <h1 className="page-heading sm:mt-1 text-xl sm:text-3xl md:text-4xl font-extrabold text-slate-900">内容库</h1>
          <p className="mt-1 hidden sm:block text-xs sm:text-sm text-slate-600 font-medium">
            全量归档资源检索 · 人工标签、预测分与 NAS 迅雷状态筛选
          </p>
        </div>

        <div
          role="group"
          aria-label="内容库标签筛选"
          className="flex gap-1 sm:gap-1.5 rounded-full border border-white/90 bg-white/70 backdrop-blur-2xl p-1 sm:p-1.5 shadow-sm overflow-x-auto no-scrollbar scrollbar-none max-w-full"
        >
          {LIBRARY_TABS.map(([value, text]) => (
            <button
              key={value}
              type="button"
              aria-pressed={label === value}
              onClick={() => handleTabChange(value)}
              className={[
                'shrink-0 min-h-8 sm:min-h-10 rounded-full px-3 sm:px-4 py-1 sm:py-1.5 text-xs font-bold transition-all duration-200 cursor-pointer',
                label === value
                  ? 'bg-[#5B4EFF] text-white shadow-[0_4px_14px_rgba(91,78,255,0.38)]'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-white/80',
              ].join(' ')}
            >
              {text}
            </button>
          ))}
        </div>
      </div>

      <div className="flex items-center gap-2 sm:gap-3">
        <div className="relative flex-1">
          <span className="sr-only">搜索标题</span>
          <Search size={16} className="pointer-events-none absolute top-1/2 left-3.5 sm:left-4.5 -translate-y-1/2 text-slate-400" />
          <input
            type="search"
            value={searchInput}
            onChange={(event) => setSearchInput(event.target.value)}
            placeholder="搜索标题关键词..."
            className="min-h-10 sm:min-h-13 w-full rounded-full border border-white/90 bg-white/80 backdrop-blur-2xl py-2 sm:py-3.5 pr-10 pl-9 sm:pl-12 text-xs sm:text-sm font-semibold text-slate-900 outline-none shadow-sm transition-all placeholder:text-slate-400 focus:border-[#5B4EFF] focus:bg-white focus:ring-4 focus:ring-[#5B4EFF]/15 [&::-webkit-search-cancel-button]:hidden [&::-webkit-search-decoration]:hidden"
          />
          {searchInput && (
            <button
              type="button"
              aria-label="清除搜索关键词"
              onClick={clearSearch}
              className="absolute top-1/2 right-1.5 sm:right-2 -translate-y-1/2 grid h-8 w-8 sm:h-9 sm:w-9 place-items-center text-slate-400 hover:text-slate-900 rounded-full hover:bg-white transition-colors cursor-pointer"
            >
              <X size={16} />
            </button>
          )}
        </div>

        <button
          type="button"
          disabled={syncMutation.isPending}
          onClick={() => syncMutation.mutate()}
          className="quiet-button shrink-0 inline-flex !min-h-10 sm:!min-h-13 items-center gap-1.5 sm:gap-2 rounded-full !px-3.5 sm:!px-5 text-xs sm:text-sm font-bold disabled:cursor-not-allowed disabled:opacity-60"
        >
          <RefreshCw
            size={15}
            className={`shrink-0 text-[#5B4EFF] ${syncMutation.isPending ? 'animate-spin' : ''}`}
          />
          <span className="sm:hidden">{syncMutation.isPending ? '同步中' : '同步'}</span>
          <span className="hidden sm:inline">{syncMutation.isPending ? '同步中…' : '同步迅雷'}</span>
        </button>
      </div>

      {remaining > 0 || (total > 0 && scored < total) ? (
        <div className="rounded-2xl sm:rounded-3xl border border-white/90 bg-white/70 backdrop-blur-2xl p-3.5 sm:p-5 shadow-xs">
          <div className="flex items-center justify-between gap-3 text-[0.7rem] sm:text-xs font-bold text-slate-600">
            <span className="truncate">
              模型{stats.data?.active_model_version ? ` (${stats.data.active_model_version})` : ''} 预测打分进度 ({scored}/{total}{remaining > 0 ? `，剩${remaining}` : ''})
            </span>
            <span className="tabular-nums font-extrabold text-[#5B4EFF] text-xs sm:text-sm">{pct}%</span>
          </div>
          <div className="mt-2.5 h-2 sm:h-2.5 overflow-hidden rounded-full bg-slate-200/60 border border-white/40">
            <div className="h-full rounded-full bg-gradient-to-r from-[#6C5CE7] to-[#5B4EFF] transition-all duration-300 shadow-[0_0_12px_rgba(91,78,255,0.4)]" style={{ width: `${pct}%` }} />
          </div>
        </div>
      ) : null}

      {query.isLoading ? <LibrarySkeleton /> : null}
      {query.isError ? (
        <div role="alert" className="flex flex-wrap items-center justify-between gap-4 rounded-3xl border border-rose-200 bg-rose-500/10 p-6 text-sm font-bold text-rose-700 backdrop-blur-xl">
          <span>内容库无法加载，请检查服务连接后重试。</span>
          <button
            type="button"
            onClick={() => void query.refetch()}
            className="quiet-button inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-bold"
          >
            <RefreshCw size={14} /> 重新加载
          </button>
        </div>
      ) : null}

      {!query.isLoading && !query.isError ? (
        <div className="grid grid-cols-2 gap-3 sm:gap-6 lg:grid-cols-4 xl:grid-cols-5">
          {items.map((item) => {
            const cover = item.media[0]
            const dlBadge = item.download ? coverDownloadBadge(item.download) : null
            return (
              <Link
                key={item.id}
                to={`/library/${item.id}`}
                state={{ fromLibrary: true }}
                className="glass-card glass-card-interactive group block cursor-pointer overflow-hidden rounded-2xl sm:rounded-3xl"
              >
                <div className="aspect-[4/3] overflow-hidden bg-[#0D0C1D] relative">
                  {cover ? (
                    <AuthImage
                      contentId={item.id}
                      mediaId={cover.id}
                      lazy
                      className="h-full w-full object-cover transition-transform duration-500 group-hover:scale-110"
                    />
                  ) : (
                    <div className="grid h-full place-items-center text-xs text-slate-500">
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
                        className={`absolute top-2 right-2 sm:top-3 sm:right-3 inline-flex items-center gap-1 rounded-full backdrop-blur-xl px-2 sm:px-3 py-0.5 text-[0.65rem] sm:text-[0.72rem] font-extrabold tabular-nums text-white ${
                          positive
                            ? 'bg-[#5B4EFF]/90 border border-white/45 shadow-[0_4px_14px_rgba(91,78,255,0.45)]'
                            : 'bg-black/65 border border-white/20 shadow-lg'
                        }`}
                      >
                        {positive ? <span className="h-1.5 w-1.5 rounded-full bg-white" /> : null}
                        {scoreText(item)}
                      </div>
                    )
                  })()}

                  {dlBadge && item.download ? (
                    <div
                      title={
                        item.download.rename_status === 'renamed' &&
                        item.download.renamed_files?.length
                          ? `播放器文件名：${item.download.renamed_files[0].new_name}`
                          : `迅雷归档：${item.download.archive_name || item.title_clean}`
                      }
                      className={`absolute bottom-2 left-2 sm:bottom-3 sm:left-3 inline-flex items-center gap-1 rounded-full border backdrop-blur-xl px-2 sm:px-2.5 py-0.5 text-[0.64rem] sm:text-[0.7rem] font-extrabold tabular-nums shadow-md ${dlBadge.className}`}
                    >
                      {dlBadge.kind === 'complete' ? (
                        <CheckCircle2 size={11} className="shrink-0" />
                      ) : dlBadge.kind === 'error' ? (
                        <AlertTriangle size={11} className="shrink-0" />
                      ) : (
                        <Download size={11} className="shrink-0" />
                      )}
                      <span>{dlBadge.text}</span>
                    </div>
                  ) : null}
                </div>

                <div className="space-y-1 sm:space-y-1.5 p-2.5 sm:p-3.5">
                  <h2 className="line-clamp-2 text-xs font-bold leading-snug sm:leading-relaxed text-slate-900 group-hover:text-[#5B4EFF] transition-colors">
                    {item.title_clean || '无标题'}
                  </h2>
                  <div className="flex items-center justify-between gap-1 text-[0.68rem] sm:text-[0.72rem]">
                    <span className={`font-extrabold truncate ${
                      item.current_label === 1
                        ? 'text-rose-600'
                        : item.current_label === 0
                        ? 'text-slate-800'
                        : item.is_watched
                        ? 'text-[#5B4EFF]'
                        : 'text-slate-400'
                    }`}>
                      {labelText(item)}
                    </span>
                  </div>
                  {labeledAtText(item.labeled_at) ? (
                    <p className="hidden sm:block truncate text-[0.68rem] font-medium text-slate-500">
                      {labeledAtText(item.labeled_at)}
                    </p>
                  ) : null}
                  <p className="hidden sm:block truncate text-[0.68rem] font-medium text-slate-400">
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
          <span className="inline-block h-7 w-7 animate-spin rounded-full border-3 border-[#5B4EFF]/20 border-t-[#5B4EFF]" />
        ) : query.isFetchNextPageError ? (
          <button
            type="button"
            onClick={() => void query.fetchNextPage()}
            className="quiet-button inline-flex items-center gap-2 rounded-full px-5 py-2 text-xs font-bold text-rose-600 border-rose-200"
          >
            <RefreshCw size={14} /> 加载更多失败，点击重试
          </button>
        ) : null}
      </div>

      {!query.isLoading && !query.isError && items.length === 0 ? (
        <div className="mx-auto max-w-md py-14 text-center text-slate-500 font-medium">
          <p className="text-sm sm:text-base font-bold text-slate-900">
            {debouncedSearch ? '无相符的检索结果' : '当前筛选下暂无记录'}
          </p>
          <p className="mt-1.5 text-xs leading-relaxed">
            {debouncedSearch
              ? '尝试减少检索关键词，或一键重置筛选与搜索条件。'
              : label === 'unwatched_complete' || label === 'xunlei_any'
                ? '当前没有匹配的迅雷下载记录，可点击右上方「同步迅雷」拉取最新状态，或在待筛选页按 D 推送新资源。'
                : '可切换上方标签视图查看全部资源，或前往待筛选推荐完成标注。'}
          </p>
          {(debouncedSearch !== '' || label !== 'all') ? (
            <button
              type="button"
              onClick={resetFiltersAndSearch}
              className="quiet-button mt-5 inline-flex items-center gap-1.5 rounded-full px-5 py-2 text-xs font-bold"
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
          className="fixed right-4 bottom-20 md:bottom-8 z-40 grid h-11 w-11 sm:h-12 sm:w-12 cursor-pointer place-items-center rounded-full border border-white/90 bg-white/80 text-slate-900 shadow-2xl backdrop-blur-2xl transition-all duration-200 hover:scale-110 hover:border-[#5B4EFF] hover:text-[#5B4EFF]"
          onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
        >
          <ArrowUp size={19} />
        </button>
      ) : null}
    </div>
  )
}

function LibrarySkeleton() {
  return (
    <div className="grid grid-cols-2 gap-3 sm:gap-6 lg:grid-cols-4 xl:grid-cols-5" aria-label="正在加载内容库">
      {Array.from({ length: 10 }, (_, index) => (
        <div key={index} className="animate-pulse space-y-3 rounded-2xl sm:rounded-3xl border border-white/80 bg-white/60 p-2.5 sm:p-3.5">
          <div className="aspect-[4/3] rounded-xl sm:rounded-2xl bg-white/80" />
          <div className="h-4 w-4/5 rounded-full bg-white/80" />
          <div className="h-3 w-2/5 rounded-full bg-white/60" />
        </div>
      ))}
    </div>
  )
}
