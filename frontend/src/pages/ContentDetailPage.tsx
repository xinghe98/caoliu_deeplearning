import { useCallback, useEffect, useState } from 'react'
import { useLocation, useNavigate, useParams } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, Tag, Cpu, RefreshCw } from 'lucide-react'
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

function labelText(item: ContentRead) {
  if (item.current_label === 1) return item.is_watched ? '喜欢 · 已看' : '喜欢'
  if (item.current_label === 0) return item.is_watched ? '不喜欢 · 已看' : '不喜欢'
  if (item.is_watched) return '已看过'
  return '未标注'
}

export function ContentDetailPage() {
  const { contentId = '' } = useParams()
  const navigate = useNavigate()
  const location = useLocation()
  const queryClient = useQueryClient()
  const [imageIndex, setImageIndex] = useState(0)

  const handleBack = useCallback(() => {
    const historyIdx = (window.history.state as { idx?: number } | null)?.idx ?? 0
    if (historyIdx > 0 || location.state) {
      navigate(-1)
    } else {
      navigate('/library')
    }
  }, [location.state, navigate])

  const detailQuery = useQuery({
    queryKey: ['content', contentId],
    queryFn: () => contentApi.get(contentId),
    enabled: Boolean(contentId),
  })

  const current = detailQuery.data ?? null

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior })
  }, [contentId])

  useEffect(() => {
    setImageIndex(0)
  }, [current?.id])

  useEffect(() => {
    if (!current) return
    void contentApi.event(current.id, 'view').catch(() => undefined)
  }, [current?.id])

  const invalidateAll = useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: ['content', contentId] })
    void queryClient.invalidateQueries({ queryKey: ['contents'] })
    void queryClient.invalidateQueries({ queryKey: ['feed'] })
    void queryClient.invalidateQueries({ queryKey: ['labels'] })
    void queryClient.invalidateQueries({ queryKey: ['training-status'] })
  }, [contentId, queryClient])

  const consumeLabeledItem = useCallback(async (labeledId: ContentRead['id'], updated?: ContentRead) => {
    await queryClient.cancelQueries({ queryKey: ['feed'] })
    if (updated) {
      await queryClient.cancelQueries({ queryKey: ['content', labeledId] })
      queryClient.setQueryData<ContentRead>(['content', labeledId], updated)
    }
    queryClient.setQueriesData<ContentRead[]>(
      { queryKey: ['feed'] },
      (cached) => cached?.filter((item) => item.id !== labeledId),
    )
    invalidateAll()
  }, [invalidateAll, queryClient])

  const onWatchedToggle = useCallback(async (updated: ContentRead) => {
    await queryClient.cancelQueries({ queryKey: ['feed'] })
    await queryClient.cancelQueries({ queryKey: ['content', updated.id] })
    if (updated.is_watched) {
      queryClient.setQueriesData<ContentRead[]>(
        { queryKey: ['feed'] },
        (cached) => cached?.filter((item) => item.id !== updated.id),
      )
    }
    queryClient.setQueryData<ContentRead>(['content', updated.id], updated)
    invalidateAll()
  }, [invalidateAll, queryClient])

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
    onLabeled: consumeLabeledItem,
    onSkipped: consumeLabeledItem,
    onWatchedToggle,
    onUndo: invalidateAll,
  })

  if (detailQuery.isLoading) {
    return (
      <div className="mx-auto max-w-5xl animate-pulse space-y-4 pb-[calc(5.5rem+env(safe-area-inset-bottom,0px))] lg:pb-8" aria-label="正在加载内容详情">
        <div className="h-11 w-32 rounded-xl bg-elevated" />
        <div className="ui-panel overflow-hidden">
          <div className="h-[52svh] bg-elevated/60" />
          <div className="space-y-3 p-5">
            <div className="h-5 w-2/3 rounded bg-elevated" />
            <div className="h-20 w-full rounded-xl bg-elevated" />
          </div>
        </div>
      </div>
    )
  }

  if (detailQuery.isError || !current) {
    return (
      <div className="mx-auto max-w-xl space-y-4 pt-2 sm:pt-6">
        <button type="button" onClick={handleBack} className="ui-btn-secondary">
          <ArrowLeft size={15} />
          <span className="sm:hidden">返回</span>
          <span className="hidden sm:inline">返回内容库</span>
        </button>
        <div
          role="alert"
          className="ui-panel space-y-4 border-danger/40 p-5 text-sm font-medium text-danger sm:p-6"
        >
          <p className="leading-relaxed break-words">
            {detailQuery.error instanceof HttpError ? detailQuery.error.detail : '资源已被移走或不存在'}
          </p>
          <button
            type="button"
            onClick={() => void detailQuery.refetch()}
            className="ui-btn-secondary"
          >
            <RefreshCw size={14} /> 重新加载
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="mx-auto max-w-5xl pb-[calc(5.5rem+env(safe-area-inset-bottom,0px))] lg:pb-8">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2.5 sm:mb-5">
        <button type="button" onClick={handleBack} className="ui-btn-secondary shrink-0">
          <ArrowLeft size={15} />
          <span className="sm:hidden">返回</span>
          <span className="hidden sm:inline">返回内容库</span>
        </button>

        <div className="flex min-w-0 flex-wrap items-center justify-end gap-2">
          {(() => {
            const hasHumanStatus =
              current.current_label === 0 || current.current_label === 1 || Boolean(current.is_watched)
            return (
              <span
                className={`${
                  hasHumanStatus ? 'inline-flex' : 'hidden sm:inline-flex'
                } ui-badge max-w-full ${
                  current.current_label === 1
                    ? 'bg-like/15 text-like'
                    : current.current_label === 0
                      ? 'bg-elevated text-ink'
                      : 'border border-line bg-surface text-muted'
                }`}
              >
                <Tag size={12} className="shrink-0" />
                <span className="hidden text-subtle sm:inline">人工：</span>
                <span className="max-w-[11rem] truncate sm:max-w-none">{labelText(current)}</span>
              </span>
            )
          })()}
          {(() => {
            const threshold = current.decision_threshold ?? 0.5
            const positive = isPositivePrediction(current)
            const mobileText =
              current.probability == null
                ? '待预测'
                : positive
                  ? `推荐 ${(current.probability * 100).toFixed(0)}%`
                  : `${(current.probability * 100).toFixed(0)}%`
            return (
              <span
                className={`ui-badge max-w-full shrink-0 ${
                  current.probability == null
                    ? 'border border-line bg-surface text-muted'
                    : positive
                      ? 'border border-model/35 bg-model/12 text-model'
                      : 'border border-line bg-surface text-muted'
                }`}
              >
                <Cpu size={12} className="shrink-0" />
                <span className="font-mono tabular-nums sm:hidden">{mobileText}</span>
                <span className="hidden sm:inline">
                  模型建议：{current.probability == null ? '待预测' : scoreText(current)}
                  {current.probability != null ? ` · ${positive ? '好看' : '低匹配'}（阈值 ${(threshold * 100).toFixed(1)}%）` : ''}
                </span>
              </span>
            )
          })()}
        </div>
      </div>

      <ContentArticle
        item={current}
        activeLabel={current.current_label}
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
    </div>
  )
}
