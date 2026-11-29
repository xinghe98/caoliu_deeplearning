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
      <div className="animate-pulse space-y-6 max-w-6xl mx-auto" aria-label="正在加载内容详情">
        <div className="h-10 w-36 rounded-full bg-white/70" />
        <div className="h-[52svh] sm:h-[60vh] rounded-2xl sm:rounded-3xl md:rounded-[2.25rem] bg-white/60" />
      </div>
    )
  }

  if (detailQuery.isError || !current) {
    return (
      <div className="space-y-4 max-w-xl mx-auto pt-8">
        <button
          type="button"
          onClick={handleBack}
          className="quiet-button inline-flex !min-h-9 sm:!min-h-[42px] items-center gap-1.5 sm:gap-2 rounded-full !px-3.5 sm:!px-5 !py-1.5 sm:!py-2 text-xs font-bold"
        >
          <ArrowLeft size={15} />
          <span className="sm:hidden">返回</span>
          <span className="hidden sm:inline">返回内容库</span>
        </button>
        <div role="alert" className="rounded-3xl border border-rose-200 bg-rose-500/10 p-6 text-rose-700 font-bold shadow-2xl backdrop-blur-2xl space-y-4">
          <p>{detailQuery.error instanceof HttpError ? detailQuery.error.detail : '资源已被移走或不存在'}</p>
          <button
            type="button"
            onClick={() => void detailQuery.refetch()}
            className="quiet-button inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 text-xs font-bold"
          >
            <RefreshCw size={14} /> 重新加载
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="mx-auto max-w-6xl pb-[calc(4.75rem+env(safe-area-inset-bottom,0px))] md:pb-12">
      <div className="mb-3 sm:mb-6 flex items-center justify-between gap-2 border-b border-white/60 pb-3 sm:pb-5">
        <button
          type="button"
          onClick={handleBack}
          className="quiet-button shrink-0 inline-flex !min-h-9 sm:!min-h-[42px] items-center gap-1.5 sm:gap-2 rounded-full !px-3.5 sm:!px-5 !py-1.5 sm:!py-2 text-xs font-bold"
        >
          <ArrowLeft size={15} />
          <span className="sm:hidden">返回</span>
          <span className="hidden sm:inline">返回内容库</span>
        </button>
        <div className="flex min-w-0 items-center justify-end gap-1.5 sm:gap-2.5 text-xs font-bold">
          {(() => {
            const hasHumanStatus =
              current.current_label === 0 || current.current_label === 1 || Boolean(current.is_watched)
            return (
              <span
                className={`${hasHumanStatus ? 'inline-flex' : 'hidden sm:inline-flex'} items-center gap-1 sm:gap-1.5 rounded-full border backdrop-blur-2xl px-2.5 sm:px-4 py-1 sm:py-1.5 shadow-xs truncate ${
                  current.current_label === 1
                    ? 'border-rose-200 bg-rose-500/12 text-rose-700'
                    : current.current_label === 0
                      ? 'border-slate-300 bg-slate-800/10 text-slate-800'
                      : 'border-white/90 bg-white/80 text-slate-800'
                }`}
              >
                <Tag size={13} className={`hidden sm:block shrink-0 ${current.current_label === 1 ? 'text-rose-500' : 'text-[#5B4EFF]'}`} />
                <span className="hidden sm:inline">人工：</span>
                <span>{labelText(current)}</span>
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
                className={`shrink-0 inline-flex items-center gap-1 sm:gap-1.5 rounded-full px-2.5 sm:px-4 py-1 sm:py-1.5 ${
                  current.probability == null
                    ? 'border border-white/90 bg-white/80 backdrop-blur-2xl text-slate-600 shadow-xs'
                    : positive
                      ? 'bg-[#5B4EFF] text-white shadow-[0_4px_14px_rgba(91,78,255,0.38)]'
                      : 'border border-slate-300/80 bg-white/85 backdrop-blur-2xl text-slate-700 shadow-xs'
                }`}
              >
                <Cpu size={13} className={`hidden sm:block shrink-0 ${positive ? 'text-white' : 'text-[#5B4EFF]'}`} />
                <span className="sm:hidden tabular-nums">{mobileText}</span>
                <span className="hidden sm:inline">
                  {current.probability == null
                    ? '模型建议：待预测'
                    : `模型建议：${scoreText(current)} · ${positive ? '好看' : '低匹配'}（阈值 ${(threshold * 100).toFixed(1)}%）`}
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


