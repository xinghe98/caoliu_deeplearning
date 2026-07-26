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

  const { busy, error, like, dislike, skip, toggleWatched, copyMagnet, openMagnet } = useContentLabeling({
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
      <div className="mx-auto max-w-xl rounded-2xl border border-like/20 bg-like-soft p-6 text-like shadow-subtle">
        <h1 className="page-heading text-xl">无法载入待筛选内容</h1>
        <p className="mt-2 text-sm opacity-90">{feedQuery.error instanceof HttpError ? feedQuery.error.detail : '请检查网络或后端服务连接后再试。'}</p>
        <button type="button" className="quiet-button mt-4" onClick={() => reloadFeed()}>重新尝试</button>
      </div>
    )
  }

  if (!current) {
    return (
      <div className="mx-auto max-w-xl py-24 text-center">
        <div className="mx-auto grid h-16 w-16 place-items-center rounded-2xl bg-teal-soft text-teal shadow-subtle border border-teal/20">
          <CheckCircle2 size={30} />
        </div>
        <h1 className="page-heading mt-6 text-2xl">今日队列批次已完成</h1>
        <p className="mx-auto mt-3 max-w-md text-sm text-muted leading-relaxed">
          当前队列中暂无待标注记录。您可以刷新重新抓取新偏好推荐，或前往内容库检索更多历史资源。
        </p>
        <button
          type="button"
          className="primary-button inline-flex items-center gap-2 mt-8"
          onClick={() => reloadFeed()}
        >
          <RefreshCw size={16} /> 刷新待办队列
        </button>
      </div>
    )
  }

  return (
    <div className="mx-auto max-w-6xl pb-32 md:pb-12">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4 border-b border-line/80 pb-5">
        <div>
          <div className="eyebrow flex items-center gap-1.5">
            <Sparkles size={12} className="text-teal" />
            DISCOVERY QUEUE
          </div>
          <h1 className="page-heading mt-1 text-3xl font-extrabold tracking-tight text-ink">待筛选推荐</h1>
          <p className="mt-1.5 text-sm text-muted">
            本批次剩余 <strong className="text-ink font-semibold">{remaining}</strong> 条 · 匹配度仅供优先排序参考
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 rounded-full border border-line/80 bg-panel px-4 py-2 text-xs font-medium shadow-xs">
            <span className={`status-dot ${current.probability == null ? 'text-skip' : current.probability >= 0.6 ? 'text-teal' : 'text-amber-500'}`} />
            <span className="text-muted">模型偏好度：</span>
            <span className="font-bold text-ink">
              {current.probability == null ? '待计算' : scoreText(current)}
            </span>
          </div>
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
      />
    </div>
  )
}

function Skeleton() {
  return (
    <div className="animate-pulse space-y-6">
      <div className="flex items-center justify-between border-b border-line pb-4">
        <div className="space-y-2">
          <div className="h-4 w-28 rounded bg-line/60" />
          <div className="h-8 w-48 rounded-lg bg-line" />
        </div>
        <div className="h-9 w-36 rounded-full bg-line/60" />
      </div>
      <div className="h-[64vh] rounded-2xl bg-line/50" />
      <div className="h-28 rounded-2xl bg-line/50" />
    </div>
  )
}

