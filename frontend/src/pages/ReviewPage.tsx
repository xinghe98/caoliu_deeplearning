import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { RefreshCw, CheckCircle2, Layers, Cpu } from 'lucide-react'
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
  const activeModeHint = FEED_MODES.find((option) => option.value === mode)?.hint

  return (
    <div className="mx-auto max-w-5xl pb-[calc(5.5rem+env(safe-area-inset-bottom,0px))] lg:pb-8">
      <div className="mb-3 space-y-2.5 sm:mb-5 sm:space-y-3">
        <div className="flex items-center justify-between gap-3">
          <div className="flex min-w-0 items-baseline gap-2.5">
            <h1 className="shrink-0 text-lg font-semibold tracking-tight text-ink sm:text-2xl">
              待筛选
            </h1>
            <p className="truncate text-xs text-muted">
              {feedQuery.isLoading ? (
                '正在同步推荐队列…'
              ) : (
                <>
                  <span className="hidden sm:inline">本批次</span>剩余{' '}
                  <strong className="font-mono font-semibold tabular-nums text-ink">{remaining}</strong> 条
                </>
              )}
            </p>
          </div>

          {current ? (
            <div className="shrink-0">
              {(() => {
                const threshold = current.decision_threshold ?? 0.5
                const positive = isPositivePrediction(current)
                const shortScore =
                  current.probability == null ? '待预测' : `${(current.probability * 100).toFixed(0)}%`
                return (
                  <div
                    title={
                      current.probability == null
                        ? '等待后台模型打分'
                        : `模型偏好度 ${scoreText(current)}，判定阈值 ${(threshold * 100).toFixed(1)}%，仅供优先排序参考`
                    }
                    className={`ui-badge border ${
                      current.probability == null
                        ? 'border-line bg-surface text-muted'
                        : positive
                          ? 'border-model/35 bg-model/12 text-model'
                          : 'border-line bg-surface text-muted'
                    }`}
                  >
                    <Cpu size={12} className="shrink-0" />
                    <span className="sm:hidden">
                      模型 <span className="font-mono font-semibold tabular-nums">{shortScore}</span>
                    </span>
                    <span className="hidden sm:inline">
                      模型偏好{' '}
                      <span className="font-mono font-semibold tabular-nums">{scoreText(current)}</span>
                      <span className="ml-1 text-subtle">· 阈值 {(threshold * 100).toFixed(1)}%</span>
                    </span>
                  </div>
                )
              })()}
            </div>
          ) : null}
        </div>

        <div>
          <div
            role="group"
            aria-label="推荐队列排序模式"
            className="-mx-3 flex max-w-[calc(100%+1.5rem)] gap-1.5 overflow-x-auto px-3 pb-0.5 scrollbar-none sm:mx-0 sm:max-w-full sm:px-0"
          >
            {FEED_MODES.map((option) => (
              <button
                key={option.value}
                type="button"
                aria-pressed={mode === option.value}
                title={option.hint}
                onClick={() => handleModeChange(option.value)}
                className={[
                  'min-h-11 shrink-0 cursor-pointer rounded-lg border px-3 text-xs font-medium transition-colors duration-150 sm:min-h-10',
                  mode === option.value
                    ? 'border-accent bg-accent font-semibold text-accent-ink'
                    : 'border-line bg-surface text-muted hover:border-line-strong hover:text-ink',
                ].join(' ')}
              >
                {option.label}
              </button>
            ))}
          </div>
          {activeModeHint ? (
            <p className="mt-1.5 text-[11px] leading-relaxed text-subtle">{activeModeHint}</p>
          ) : null}
        </div>
      </div>

      {feedQuery.isLoading ? (
        <Skeleton />
      ) : feedQuery.isError ? (
        <div
          role="alert"
          className="ui-panel mx-auto max-w-xl space-y-3 border-danger/40 p-5 sm:p-6"
        >
          <h2 className="text-base font-semibold text-ink">无法载入待筛选内容</h2>
          <p className="text-xs leading-relaxed text-muted sm:text-sm">
            {feedQuery.error instanceof HttpError ? feedQuery.error.detail : '请检查网络或后端服务连接后再试。'}
          </p>
          <button type="button" className="ui-btn-primary" onClick={() => reloadFeed()}>
            重新尝试
          </button>
        </div>
      ) : !current ? (
        <div className="ui-panel mx-auto max-w-xl p-6 text-center sm:p-10">
          <div className="mx-auto grid h-12 w-12 place-items-center rounded-full bg-jade/15 text-jade">
            <CheckCircle2 size={26} />
          </div>
          <h2 className="mt-4 text-lg font-semibold text-ink sm:text-xl">当前队列批次已完成</h2>
          <p className="mx-auto mt-2 max-w-md text-xs leading-relaxed text-muted sm:text-sm">
            当前模式下暂无待标注记录。您可以刷新重新抓取新偏好推荐、切换上方探索模式，或前往内容库检索更多历史资源。
          </p>
          <div className="mt-6 flex flex-col gap-2.5 sm:flex-row sm:flex-wrap sm:justify-center">
            <button
              type="button"
              className="ui-btn-primary"
              onClick={() => reloadFeed()}
            >
              <RefreshCw size={15} /> 刷新待办队列
            </button>
            <Link to="/library" className="ui-btn-secondary">
              <Layers size={15} /> 前往内容库浏览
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
    <div className="ui-panel animate-pulse overflow-hidden" aria-label="正在加载推荐队列">
      <div className="h-[50svh] max-h-[28rem] bg-elevated/60" />
      <div className="space-y-3 p-4 sm:p-6">
        <div className="h-5 w-3/4 rounded bg-elevated" />
        <div className="h-3.5 w-1/2 rounded bg-elevated" />
        <div className="h-24 w-full rounded-xl bg-elevated" />
      </div>
    </div>
  )
}
