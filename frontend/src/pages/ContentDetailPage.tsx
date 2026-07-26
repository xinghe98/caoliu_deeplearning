import { useCallback, useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, Tag, Cpu } from 'lucide-react'
import { contentApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import type { ContentRead } from '../api/types'
import { ContentArticle } from '../components/content/ContentArticle'
import { useContentLabeling } from '../hooks/useContentLabeling'

function scoreText(item: ContentRead) {
  if (item.probability == null) return '待预测'
  return `${(item.probability * 100).toFixed(1)}%`
}

function labelText(item: ContentRead) {
  if (item.current_label === 1) return item.is_watched ? '喜欢 · 已看过' : '喜欢'
  if (item.current_label === 0) return item.is_watched ? '不喜欢 · 已看过' : '不喜欢'
  if (item.is_watched) return '已看过'
  return '未标注'
}

export function ContentDetailPage() {
  const { contentId = '' } = useParams()
  const queryClient = useQueryClient()
  const [imageIndex, setImageIndex] = useState(0)

  const detailQuery = useQuery({
    queryKey: ['content', contentId],
    queryFn: () => contentApi.get(contentId),
    enabled: Boolean(contentId),
  })

  const current = detailQuery.data ?? null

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

  const consumeLabeledItem = useCallback(async (labeledId: ContentRead['id']) => {
    await queryClient.cancelQueries({ queryKey: ['feed'] })
    queryClient.setQueriesData<ContentRead[]>(
      { queryKey: ['feed'] },
      (cached) => cached?.filter((item) => item.id !== labeledId),
    )
    invalidateAll()
  }, [invalidateAll, queryClient])

  const onWatchedToggle = useCallback(async (updated: ContentRead) => {
    await queryClient.cancelQueries({ queryKey: ['feed'] })
    if (updated.is_watched) {
      queryClient.setQueriesData<ContentRead[]>(
        { queryKey: ['feed'] },
        (cached) => cached?.filter((item) => item.id !== updated.id),
      )
    }
    queryClient.setQueryData<ContentRead>(['content', updated.id], updated)
    invalidateAll()
  }, [invalidateAll, queryClient])

  const { busy, error, like, dislike, skip, toggleWatched, copyMagnet, openMagnet } = useContentLabeling({
    current,
    setImageIndex,
    onLabeled: consumeLabeledItem,
    onSkipped: consumeLabeledItem,
    onWatchedToggle,
    onUndo: invalidateAll,
  })

  if (detailQuery.isLoading) {
    return (
      <div className="animate-pulse space-y-6 max-w-6xl mx-auto">
        <div className="h-6 w-32 rounded bg-line/60" />
        <div className="h-[60vh] rounded-2xl bg-line/50" />
      </div>
    )
  }

  if (detailQuery.isError || !current) {
    return (
      <div className="space-y-4 max-w-xl mx-auto pt-8">
        <Link to="/library" className="inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-teal transition-colors">
          <ArrowLeft size={16} /> 返回内容库
        </Link>
        <div role="alert" className="rounded-2xl border border-like/20 bg-like-soft p-6 text-like font-medium shadow-subtle">
          {detailQuery.error instanceof HttpError ? detailQuery.error.detail : '资源已被移走或不存在'}
        </div>
      </div>
    )
  }

  return (
    <div className="mx-auto max-w-6xl pb-32 md:pb-12">
      <div className="mb-6 flex flex-wrap items-center justify-between gap-3 border-b border-line/80 pb-5">
        <Link to="/library" className="quiet-button inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold">
          <ArrowLeft size={15} /> 返回内容库
        </Link>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1 rounded-full border border-line/80 bg-panel px-3 py-1 font-semibold text-ink shadow-xs">
            <Tag size={13} className="text-teal" /> 人工：{labelText(current)}
          </span>
          <span className="inline-flex items-center gap-1 rounded-full bg-teal-soft px-3 py-1 font-bold text-teal shadow-xs">
            <Cpu size={13} /> 模型建议：{scoreText(current)}
          </span>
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

