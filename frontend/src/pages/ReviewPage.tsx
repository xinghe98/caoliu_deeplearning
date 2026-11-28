import { useCallback, useEffect, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Sparkles, RefreshCw, CheckCircle2 } from 'lucide-react'
import { contentApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import type { ContentRead } from '../api/types'
import { ContentArticle } from '../components/content/ContentArticle'
import { useContentLabeling } from '../hooks/useContentLabeling'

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
  const [imageIndex, setImageIndex] = useState(0)

  const feedQuery = useQuery({
    queryKey: ['feed', 'mixed'],
    queryFn: () => contentApi.feed('mixed', 20),
  })

  const items = feedQuery.data ?? []
  const current = items[0] ?? null

  useEffect(() => {
    setImageIndex(0)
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

  if (feedQuery.isLoading) {
    return <div className="mx-auto max-w-6xl"><Skeleton /></div>
  }

  if (feedQuery.isError) {
    return (
      <div className="mx-auto max-w-xl rounded-3xl border border-rose-200 bg-rose-500/10 p-6 sm:p-8 text-rose-700 shadow-2xl backdrop-blur-2xl">
        <h1 className="page-heading text-lg sm:text-xl font-bold">无法载入待筛选内容</h1>
        <p className="mt-2 text-xs sm:text-sm opacity-90">{feedQuery.error instanceof HttpError ? feedQuery.error.detail : '请检查网络或后端服务连接后再试。'}</p>
        <button type="button" className="quiet-button mt-5 rounded-full px-5" onClick={() => reloadFeed()}>重新尝试</button>
      </div>
    )
  }

  if (!current) {
    return (
      <div className="mx-auto max-w-xl py-16 sm:py-24 text-center">
        <div className="mx-auto grid h-16 w-16 sm:h-20 sm:w-20 place-items-center rounded-full bg-[#5B4EFF]/15 text-[#5B4EFF] border border-[#5B4EFF]/30 shadow-xl backdrop-blur-xl">
          <CheckCircle2 size={32} className="sm:hidden" />
          <CheckCircle2 size={36} className="hidden sm:block" />
        </div>
        <h1 className="page-heading mt-5 sm:mt-6 text-2xl sm:text-3xl font-extrabold text-slate-900">今日队列批次已完成</h1>
        <p className="mx-auto mt-2.5 sm:mt-3 max-w-md text-xs sm:text-sm text-slate-600 font-medium leading-relaxed">
          当前队列中暂无待标注记录。您可以刷新重新抓取新偏好推荐，或前往内容库检索更多历史资源。
        </p>
        <button
          type="button"
          className="primary-button inline-flex items-center gap-2.5 mt-6 sm:mt-8 px-5 sm:px-6 py-2.5 sm:py-3 rounded-full text-xs sm:text-sm font-bold"
          onClick={() => reloadFeed()}
        >
          <RefreshCw size={16} className="sm:hidden" />
          <RefreshCw size={18} className="hidden sm:block" /> 刷新待办队列
        </button>
      </div>
    )
  }

  return (
    <div className="mx-auto max-w-6xl pb-32 md:pb-12">
      <div className="mb-4 sm:mb-6 flex flex-col sm:flex-row sm:items-end justify-between gap-3 sm:gap-4 border-b border-white/60 pb-4 sm:pb-5">
        <div>
          <div className="eyebrow flex items-center gap-1.5 text-[#5B4EFF]">
            <Sparkles size={13} className="text-[#5B4EFF]" />
            DISCOVERY QUEUE
          </div>
          <h1 className="page-heading mt-1 text-2xl sm:text-3xl md:text-4xl font-extrabold tracking-tight text-slate-900">待筛选推荐</h1>
          <p className="mt-1 text-xs sm:text-sm text-slate-600 font-medium">
            本批次剩余 <strong className="text-[#5B4EFF] font-extrabold">{remaining}</strong> 条 · 匹配度仅供优先排序参考
          </p>
        </div>

        <div className="flex items-center gap-3">
          {(() => {
            const threshold = current.decision_threshold ?? 0.5
            const positive = isPositivePrediction(current)
            return (
              <div
                className={`flex flex-wrap items-center gap-2 rounded-full border backdrop-blur-2xl px-4 sm:px-5 py-2 sm:py-2.5 text-xs font-bold shadow-xs ${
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
                <span className="text-slate-500">模型偏好度：</span>
                <span className={`font-extrabold text-xs sm:text-sm ${positive ? 'text-[#5B4EFF]' : 'text-slate-900'}`}>
                  {current.probability == null
                    ? '待计算'
                    : `${scoreText(current)}（阈值 ${(threshold * 100).toFixed(1)}%）`}
                </span>
              </div>
            )
          })()}
        </div>
      </div>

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
        xunleiOpen={xunleiOpen}
        onToggleXunlei={toggleXunlei}
        onCloseXunlei={closeXunlei}
      />
    </div>
  )
}

function Skeleton() {
  return (
    <div className="animate-pulse space-y-6">
      <div className="flex items-center justify-between border-b border-white/60 pb-4">
        <div className="space-y-2">
          <div className="h-4 w-28 rounded-full bg-white/60" />
          <div className="h-8 w-48 rounded-2xl bg-white/70" />
        </div>
        <div className="h-10 w-36 rounded-full bg-white/70" />
      </div>
      <div className="h-[64vh] rounded-[2.25rem] bg-white/60" />
      <div className="h-28 rounded-3xl bg-white/60" />
    </div>
  )
}



