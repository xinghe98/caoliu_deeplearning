import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Sparkles, RefreshCw, CheckCircle2, Layers } from 'lucide-react'
import { contentApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import type { ContentRead } from '../api/types'
import { ContentArticle } from '../components/content/ContentArticle'
import { useContentLabeling } from '../hooks/useContentLabeling'

const FEED_MODES = [
  { value: 'mixed', label: '智能混合', hint: '兼顾高分推荐、边界探索与最新内容' },
  { value: 'score', label: '高分优先', hint: '按当前模型预测偏好度由高到低排序' },
  { value: 'uncertain', label: '边界探索', hint: '优先展示接近判定阈值的不确定样本' },
  { value: 'newest', label: '最新入库', hint: '按采集入库时间由新到旧浏览' },
  { value: 'random', label: '随机漫游', hint: '随机抽取未标注样本进行探索' },
] as const

type FeedMode = (typeof FEED_MODES)[number]['value']

function scoreText(item: ContentRead) {
  if (item.probability == null) return '待预测'
  return `${(item.probability * 100).toFixed(1)}%`
}

function isPositivePrediction(item: ContentRead) {
  const threshold = item.decision_threshold ?? 0.5
  if (item.prediction != null) return item.prediction === 1
  return item.probability != null && item.probability >= threshold
}

export function ReviewPage() {
  const queryClient = useQueryClient()
  const [searchParams, setSearchParams] = useSearchParams()
  const [imageIndex, setImageIndex] = useState(0)

  const rawMode = searchParams.get('mode')
  const mode: FeedMode = FEED_MODES.some((option) => option.value === rawMode)
    ? (rawMode as FeedMode)
    : 'mixed'

  const handleModeChange = useCallback((nextMode: FeedMode) => {
    setImageIndex(0)
    setSearchParams(
      (prev) => {
        const next = new URLSearchParams(prev)
        if (nextMode === 'mixed') next.delete('mode')
        else next.set('mode', nextMode)
        return next
      },
      { replace: true },
    )
  }, [setSearchParams])

  const feedQuery = useQuery({
    queryKey: ['feed', mode],
    queryFn: () => contentApi.feed(mode, 20),
  })

  const items = feedQuery.data ?? []
  const current = items[0] ?? null
  const prevContentIdRef = useRef<string | null>(null)

  useEffect(() => {
    setImageIndex(0)
    const nextId = current?.id ?? null
    if (nextId && prevContentIdRef.current && prevContentIdRef.current !== nextId) {
      if (window.scrollY > 0) {
        window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior })
      }
    }
    if (nextId) {
      prevContentIdRef.current = nextId
    }
  }, [current?.id])

  useEffect(() => {
    if (!current) return
    void contentApi.event(current.id, 'view').catch(() => undefined)
  }, [current?.id])

  const invalidateSideData = useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: ['labels'] })
    void queryClient.invalidateQueries({ queryKey: ['contents'] })
    void queryClient.invalidateQueries({ queryKey: ['training-status'] })
  }, [queryClient])

  const reloadFeed = useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: ['feed'] })
    invalidateSideData()
  }, [invalidateSideData, queryClient])

  const consumeFeedItem = useCallback(async (contentId: ContentRead['id']) => {
    await queryClient.cancelQueries({ queryKey: ['feed'] })
    queryClient.setQueriesData<ContentRead[]>(
      { queryKey: ['feed'] },
      (cached) => cached?.filter((item) => item.id !== contentId),
    )
    invalidateSideData()
  }, [invalidateSideData, queryClient])

  const onWatchedToggle = useCallback(async (updated: ContentRead) => {
    if (updated.is_watched) {
      await consumeFeedItem(updated.id)
      return
    }
    invalidateSideData()
  }, [consumeFeedItem, invalidateSideData])

  const {
    busy,
    error,
    like,
    dislike,
    skip,
    toggleWatched,
    copyMagnet,
    openMagnet,
    openSource,
    xunleiOpen,
    toggleXunlei,
    closeXunlei,
  } = useContentLabeling({
    current,
    setImageIndex,
    onLabeled: consumeFeedItem,
    onSkipped: consumeFeedItem,
    onWatchedToggle,
    onUndo: reloadFeed,
  })

  const remaining = items.length

  return (
    <div className="mx-auto max-w-6xl pb-[calc(4.75rem+env(safe-area-inset-bottom,0px))] md:pb-12">
      <div className="mb-3 sm:mb-6 flex flex-col gap-2.5 sm:gap-3.5 border-b border-white/60 pb-3 sm:pb-5">
        <div className="flex items-center sm:items-end justify-between gap-2 sm:gap-4">
          <div className="min-w-0">
            <div className="eyebrow hidden sm:flex items-center gap-1.5 text-[#5B4EFF]">
              <Sparkles size={13} className="text-[#5B4EFF]" />
              DISCOVERY QUEUE
            </div>
            <div className="flex items-baseline gap-2 sm:block">
              <h1 className="page-heading sm:mt-1 text-lg sm:text-3xl md:text-4xl font-extrabold tracking-tight text-slate-900">
                <span className="sm:hidden">待筛选</span>
                <span className="hidden sm:inline">待筛选推荐</span>
              </h1>
              <p className="sm:mt-1 text-xs sm:text-sm text-slate-500 sm:text-slate-600 font-medium truncate">
                {feedQuery.isLoading ? (
                  <>
                    <span className="sm:hidden">同步中…</span>
                    <span className="hidden sm:inline">正在同步推荐队列…</span>
                  </>
                ) : (
                  <>
                    <span className="hidden sm:inline">本批次</span>剩余{' '}
                    <strong className="text-[#5B4EFF] font-extrabold tabular-nums">{remaining}</strong> 条
                    <span className="hidden sm:inline"> · 匹配度仅供优先排序参考</span>
                  </>
                )}
              </p>
            </div>
          </div>

          {current ? (
            <div className="shrink-0 flex items-center">
              {(() => {
                const threshold = current.decision_threshold ?? 0.5
                const positive = isPositivePrediction(current)
                const mobileScore =
                  current.probability == null ? '待预测' : `${(current.probability * 100).toFixed(0)}%`
                return (
                  <div
                    className={`inline-flex items-center gap-1.5 sm:gap-2 rounded-full border backdrop-blur-2xl px-2.5 sm:px-5 py-1 sm:py-2.5 text-xs font-bold shadow-xs ${
                      positive
                        ? 'border-[#5B4EFF]/35 bg-[#EEECFF]/90 text-slate-900'
                        : 'border-white/90 bg-white/80 text-slate-900'
                    }`}
                  >
                    <span
                      className={`status-dot ${
                        current.probability == null ? 'bg-slate-400' : positive ? 'bg-[#5B4EFF]' : 'bg-amber-500'
                      }`}
                    />
                    <span className={`sm:hidden font-extrabold tabular-nums ${positive ? 'text-[#5B4EFF]' : 'text-slate-700'}`}>
                      {mobileScore}
                    </span>
                    <span className="hidden sm:inline text-slate-500">模型偏好度：</span>
                    <span className={`hidden sm:inline font-extrabold sm:text-sm ${positive ? 'text-[#5B4EFF]' : 'text-slate-900'}`}>
                      {current.probability == null
                        ? '待计算'
                        : `${scoreText(current)}（阈值 ${(threshold * 100).toFixed(1)}%）`}
                    </span>
                  </div>
                )
              })()}
            </div>
          ) : null}
        </div>

        <div
          role="group"
          aria-label="推荐队列排序模式"
          className="flex w-fit max-w-full gap-1 sm:gap-1.5 rounded-full border border-white/90 bg-white/70 backdrop-blur-2xl p-1 sm:p-1.5 shadow-xs overflow-x-auto scrollbar-none"
        >
          {FEED_MODES.map((option) => (
            <button
              key={option.value}
              type="button"
              aria-pressed={mode === option.value}
              title={option.hint}
              onClick={() => handleModeChange(option.value)}
              className={[
                'shrink-0 min-h-8 sm:min-h-9 rounded-full px-2.5 sm:px-3.5 py-1 text-xs font-bold transition-all duration-200 cursor-pointer',
                mode === option.value
                  ? 'bg-[#5B4EFF] text-white shadow-[0_4px_14px_rgba(91,78,255,0.38)]'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-white/85',
              ].join(' ')}
            >
              {option.label}
            </button>
          ))}
        </div>
      </div>

      {feedQuery.isLoading ? (
        <Skeleton />
      ) : feedQuery.isError ? (
        <div role="alert" className="mx-auto max-w-xl rounded-3xl border border-rose-200 bg-rose-500/10 p-6 sm:p-8 text-rose-700 shadow-2xl backdrop-blur-2xl">
          <h2 className="page-heading text-lg sm:text-xl font-bold">无法载入待筛选内容</h2>
          <p className="mt-2 text-xs sm:text-sm opacity-90">{feedQuery.error instanceof HttpError ? feedQuery.error.detail : '请检查网络或后端服务连接后再试。'}</p>
          <button type="button" className="quiet-button mt-5 rounded-full px-5" onClick={() => reloadFeed()}>重新尝试</button>
        </div>
      ) : !current ? (
        <div className="mx-auto max-w-xl py-14 sm:py-20 text-center">
          <div className="mx-auto grid h-16 w-16 sm:h-20 sm:w-20 place-items-center rounded-full bg-[#5B4EFF]/15 text-[#5B4EFF] border border-[#5B4EFF]/30 shadow-xl backdrop-blur-xl">
            <CheckCircle2 size={34} />
          </div>
          <h2 className="page-heading mt-5 sm:mt-6 text-2xl sm:text-3xl font-extrabold text-slate-900">当前队列批次已完成</h2>
          <p className="mx-auto mt-2.5 sm:mt-3 max-w-md text-xs sm:text-sm text-slate-600 font-medium leading-relaxed">
            当前模式下暂无待标注记录。您可以刷新重新抓取新偏好推荐、切换上方探索模式，或前往内容库检索更多历史资源。
          </p>
          <div className="mt-6 sm:mt-8 flex flex-wrap items-center justify-center gap-3">
            <button
              type="button"
              className="primary-button inline-flex items-center gap-2 px-5 sm:px-6 py-2.5 sm:py-3 rounded-full text-xs sm:text-sm font-bold"
              onClick={() => reloadFeed()}
            >
              <RefreshCw size={16} /> 刷新待办队列
            </button>
            <Link
              to="/library"
              className="quiet-button inline-flex items-center gap-2 px-5 sm:px-6 py-2.5 sm:py-3 rounded-full text-xs sm:text-sm font-bold"
            >
              <Layers size={16} /> 前往内容库浏览
            </Link>
          </div>
        </div>
      ) : (
        <ContentArticle
          item={current}
          imageIndex={imageIndex}
          onImageIndexChange={setImageIndex}
          busy={busy}
          error={error}
          onLike={like}
          onDislike={dislike}
          onSkip={skip}
          onWatched={toggleWatched}
          onCopyMagnet={() => void copyMagnet(current)}
          onOpenMagnet={() => void openMagnet(current)}
          onOpenSource={() => void openSource(current)}
          xunleiOpen={xunleiOpen}
          onToggleXunlei={toggleXunlei}
          onCloseXunlei={closeXunlei}
        />
      )}
    </div>
  )
}

function Skeleton() {
  return (
    <div className="animate-pulse space-y-6" aria-label="正在加载推荐队列">
      <div className="h-[52svh] sm:h-[62vh] rounded-2xl sm:rounded-3xl md:rounded-[2.25rem] bg-white/60" />
      <div className="h-28 rounded-3xl bg-white/60" />
    </div>
  )
}



