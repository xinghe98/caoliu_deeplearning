import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useInfiniteQuery, useQuery } from '@tanstack/react-query'
import { ArrowUp, Search, X, Layers, Image as ImageIcon } from 'lucide-react'
import { contentApi, jobsApi } from '../api/endpoints'
import { AuthImage } from '../components/AuthImage'
import type { ContentRead } from '../api/types'

const PAGE_SIZE = 24

function labelText(item: ContentRead) {
  if (item.current_label === 1) return item.is_watched ? '喜欢 · 已看过' : '喜欢'
  if (item.current_label === 0) return item.is_watched ? '不喜欢 · 已看过' : '不喜欢'
  if (item.is_watched) return '已看过'
  return '未标注'
}

function scoreText(item: ContentRead) {
  if (item.probability == null) return '待预测'
  return `${(item.probability * 100).toFixed(0)}%`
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

function useDebouncedValue<T>(value: T, delayMs: number): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const timer = window.setTimeout(() => setDebounced(value), delayMs)
    return () => window.clearTimeout(timer)
  }, [value, delayMs])
  return debounced
}

export function LibraryPage() {
  const [label, setLabel] = useState<'all' | '1' | '0' | 'unlabeled' | 'watched'>('1')
  const [searchInput, setSearchInput] = useState('')
  const debouncedSearch = useDebouncedValue(searchInput.trim(), 300)
  const [showTop, setShowTop] = useState(false)
  const sentinelRef = useRef<HTMLDivElement | null>(null)

  const query = useInfiniteQuery({
    queryKey: ['contents', label, debouncedSearch],
    initialPageParam: null as string | null,
    queryFn: ({ pageParam }) => {
      const q = debouncedSearch || undefined
      if (label === '1') return contentApi.list({ label: 1, limit: PAGE_SIZE, cursor: pageParam, q })
      if (label === '0') return contentApi.list({ label: 0, limit: PAGE_SIZE, cursor: pageParam, q })
      if (label === 'unlabeled') return contentApi.list({ unlabeled: true, limit: PAGE_SIZE, cursor: pageParam, q })
      if (label === 'watched') return contentApi.list({ watched: true, limit: PAGE_SIZE, cursor: pageParam, q })
      return contentApi.list({ limit: PAGE_SIZE, cursor: pageParam, q })
    },
    getNextPageParam: (lastPage) => lastPage.next_cursor ?? undefined,
    refetchInterval: 15_000,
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
        if (query.hasNextPage && !query.isFetchingNextPage) {
          void query.fetchNextPage()
        }
      },
      { rootMargin: '400px' },
    )
    observer.observe(node)
    return () => observer.disconnect()
  }, [query.hasNextPage, query.isFetchingNextPage, query.fetchNextPage, label, debouncedSearch, items.length])

  return (
    <div className="space-y-7 pb-16">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-line/80 pb-5">
        <div>
          <div className="eyebrow flex items-center gap-1.5">
            <Layers size={12} className="text-teal" />
            RESOURCE ARCHIVE
          </div>
          <h1 className="page-heading mt-1 text-3xl font-extrabold text-ink">内容库</h1>
          <p className="mt-1.5 text-sm text-muted">全量归档资源检索 · 人工标签与预测分筛选</p>
        </div>

        <div className="flex flex-wrap gap-1 rounded-2xl border border-line/80 bg-canvas/80 p-1.5 shadow-xs">
          {[
            ['all', '全部'],
            ['1', '喜欢'],
            ['0', '不喜欢'],
            ['watched', '已看过'],
            ['unlabeled', '未标注'],
          ].map(([value, text]) => (
            <button
              key={value}
              type="button"
              onClick={() => setLabel(value as typeof label)}
              className={[
                'min-h-9 rounded-xl px-4 py-1.5 text-xs font-semibold transition-all duration-150 cursor-pointer',
                label === value ? 'bg-panel text-ink shadow-sm font-bold' : 'text-muted hover:text-ink hover:bg-canvas',
              ].join(' ')}
            >
              {text}
            </button>
          ))}
        </div>
      </div>

      <div className="relative">
        <span className="sr-only">搜索标题</span>
        <Search size={18} className="pointer-events-none absolute top-1/2 left-4 -translate-y-1/2 text-muted/70" />
        <input
          type="search"
          value={searchInput}
          onChange={(event) => setSearchInput(event.target.value)}
          placeholder="搜索标题资源 (按回车或输入关键词检索)..."
          className="min-h-12 w-full rounded-2xl border border-line/80 bg-panel py-3 pr-10 pl-11 text-sm text-ink outline-none shadow-subtle transition-all placeholder:text-muted/60 focus:border-teal focus:ring-2 focus:ring-teal/20"
        />
        {searchInput && (
          <button
            type="button"
            onClick={() => setSearchInput('')}
            className="absolute top-1/2 right-3.5 -translate-y-1/2 text-muted hover:text-ink p-1 rounded-full hover:bg-canvas"
          >
            <X size={16} />
          </button>
        )}
      </div>

      {remaining > 0 || (total > 0 && scored < total) ? (
        <div className="rounded-2xl border border-line/80 bg-panel p-4 shadow-subtle">
          <div className="flex items-center justify-between gap-3 text-xs font-medium text-muted">
            <span>模型批量预测打分进度 ({scored}/{total}{remaining > 0 ? `，剩余 ${remaining} 条` : ''})</span>
            <span className="tabular-nums font-bold text-teal">{pct}%</span>
          </div>
          <div className="mt-2.5 h-2 overflow-hidden rounded-full bg-canvas border border-line/40">
            <div className="h-full rounded-full bg-teal transition-all duration-300" style={{ width: `${pct}%` }} />
          </div>
        </div>
      ) : null}

      {query.isLoading ? <LibrarySkeleton /> : null}
      {query.isError ? (
        <p role="alert" className="rounded-2xl border border-like/20 bg-like-soft p-5 text-sm font-semibold text-like">
          内容库无法加载，请重试。
        </p>
      ) : null}

      {!query.isLoading ? (
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 sm:gap-5 lg:grid-cols-4 xl:grid-cols-5">
          {items.map((item) => {
            const cover = item.media[0]
            return (
              <Link
                key={item.id}
                to={`/library/${item.id}`}
                target="_blank"
                rel="noreferrer"
                className="content-card group block cursor-pointer overflow-hidden rounded-2xl"
              >
                <div className="aspect-[4/3] overflow-hidden bg-slate-950/90 relative">
                  {cover ? (
                    <AuthImage 
                      contentId={item.id} 
                      mediaId={cover.id} 
                      lazy 
                      className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105" 
                    />
                  ) : (
                    <div className="grid h-full place-items-center text-xs text-muted/50">
                      <ImageIcon size={24} />
                    </div>
                  )}

                  <div className="absolute top-2.5 right-2.5 rounded-full bg-slate-900/80 backdrop-blur-md px-2.5 py-0.5 text-[0.7rem] font-bold text-white shadow-xs border border-white/10">
                    {scoreText(item)}
                  </div>
                </div>

                <div className="space-y-1.5 p-3.5">
                  <h2 className="line-clamp-2 text-xs font-semibold leading-relaxed text-ink group-hover:text-teal transition-colors">
                    {item.title_clean || '无标题'}
                  </h2>
                  <div className="flex items-center justify-between gap-1 text-[0.72rem]">
                    <span className={`font-semibold truncate ${
                      item.current_label === 1 
                        ? 'text-like' 
                        : item.current_label === 0 
                        ? 'text-dislike' 
                        : item.is_watched 
                        ? 'text-teal' 
                        : 'text-muted'
                    }`}>
                      {labelText(item)}
                    </span>
                  </div>
                  {labeledAtText(item.labeled_at) ? (
                    <p className="truncate text-[0.68rem] text-muted/80">
                      {labeledAtText(item.labeled_at)}
                    </p>
                  ) : null}
                  <p className="truncate text-[0.68rem] text-muted/70">
                    {crawledAtText(item.created_at)}
                  </p>
                </div>
              </Link>
            )
          })}
        </div>
      ) : null}

      <div ref={sentinelRef} className="flex h-12 items-center justify-center">
        {query.isFetchingNextPage ? (
          <span className="inline-block h-6 w-6 animate-spin rounded-full border-2 border-line border-t-teal" />
        ) : null}
      </div>

      {!query.isLoading && items.length === 0 ? (
        <div className="mx-auto max-w-md py-20 text-center text-muted">
          <p className="text-base font-bold text-ink">
            {debouncedSearch ? '无相符的结果' : '暂无符合条件的记录'}
          </p>
          <p className="mt-2 text-xs">
            {debouncedSearch
              ? '尝试减少检索关键词，或清除筛选框。'
              : '建议切换上方标签视图查看全部或标注记录。'}
          </p>
        </div>
      ) : null}

      {showTop ? (
        <button
          type="button"
          aria-label="回到顶部"
          className="fixed right-6 bottom-8 z-40 grid h-11 w-11 cursor-pointer place-items-center rounded-full border border-line/80 glass-panel text-ink shadow-elevated transition-all duration-200 hover:scale-110 hover:border-teal hover:text-teal"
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
    <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 sm:gap-5 lg:grid-cols-4 xl:grid-cols-5" aria-label="正在加载内容库">
      {Array.from({ length: 10 }, (_, index) => (
        <div key={index} className="animate-pulse space-y-3 rounded-2xl border border-line/60 bg-panel p-3">
          <div className="aspect-[4/3] rounded-xl bg-line/60" />
          <div className="h-4 w-4/5 rounded bg-line/60" />
          <div className="h-3 w-2/5 rounded bg-line/40" />
        </div>
      ))}
    </div>
  )
}

