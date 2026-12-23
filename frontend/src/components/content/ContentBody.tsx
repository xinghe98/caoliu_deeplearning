import { CheckCheck, CircleDashed, Heart, SkipForward, ThumbsDown, Cpu, Keyboard, Tag } from 'lucide-react'
import { createPortal } from 'react-dom'
import type { ContentRead } from '../../api/types'
import { ActionButton } from './ActionButton'
import { MagnetActions } from './MagnetActions'

type ContentBodyProps = {
  item: ContentRead
  activeLabel?: number | null
  busy: boolean
  error: string
  onLike: () => void
  onDislike: () => void
  onSkip: () => void
  onWatched: () => void
  onCopyMagnet: () => void
  onOpenMagnet: () => void
  onOpenSource?: () => void
  xunleiOpen?: boolean
  onToggleXunlei?: () => void
  onCloseXunlei?: () => void
}

export function ContentBody({
  item,
  activeLabel,
  busy,
  error,
  onLike,
  onDislike,
  onSkip,
  onWatched,
  onCopyMagnet,
  onOpenMagnet,
  onOpenSource,
  xunleiOpen,
  onToggleXunlei,
  onCloseXunlei,
}: ContentBodyProps) {
  const watched = Boolean(item.is_watched)
  const currentLabel = activeLabel !== undefined ? activeLabel : item.current_label
  const threshold = item.decision_threshold ?? 0.5
  const positivePrediction =
    item.prediction != null ? item.prediction === 1 : item.probability != null && item.probability >= threshold
  const createdDate = (() => {
    const time = new Date(item.created_at)
    return Number.isNaN(time.getTime()) ? null : time.toLocaleDateString('zh-CN')
  })()
  const labeledDate = (() => {
    if (!item.labeled_at) return null
    const time = new Date(item.labeled_at)
    if (Number.isNaN(time.getTime())) return null
    const y = time.getFullYear()
    const m = String(time.getMonth() + 1).padStart(2, '0')
    const d = String(time.getDate()).padStart(2, '0')
    return `${y}/${m}/${d}`
  })()

  return (
    <>
      <div className="grid gap-5 p-4 sm:p-6 lg:grid-cols-[minmax(0,1fr)_280px] lg:gap-8 lg:p-7">
        <div className="min-w-0">
          <h2 className="break-words text-lg leading-snug font-semibold tracking-tight text-ink sm:text-xl lg:text-2xl">
            {item.title_clean || '无标题'}
          </h2>

          <div className="mt-3 flex flex-wrap items-center gap-x-3.5 gap-y-2 text-xs">
            {item.model_version ? (
              <span className="inline-flex max-w-full items-center gap-1.5 text-subtle">
                <Cpu size={13} className="shrink-0 text-model" />
                <span className="truncate font-mono">{item.model_version}</span>
              </span>
            ) : null}

            {item.probability != null ? (
              <span className="inline-flex flex-wrap items-center gap-x-1.5 text-model">
                <span
                  className={`inline-block h-1.5 w-1.5 rounded-full ${positivePrediction ? 'bg-model' : 'bg-subtle'}`}
                  aria-hidden="true"
                />
                <span>
                  模型预测{' '}
                  <strong className="font-mono font-semibold tabular-nums">
                    {(item.probability * 100).toFixed(1)}%
                  </strong>
                </span>
                <span className="tabular-nums text-subtle">· 阈值 {(threshold * 100).toFixed(1)}%</span>
              </span>
            ) : null}

            {currentLabel === 0 || currentLabel === 1 ? (
              <span className={`ui-badge ${currentLabel === 1 ? 'bg-like/15 text-like' : 'bg-elevated text-ink'}`}>
                <Tag size={12} className="shrink-0" />
                <span>{currentLabel === 1 ? '人工喜欢' : '人工不喜欢'}</span>
                {labeledDate ? <span className="font-normal text-muted">· {labeledDate}</span> : null}
              </span>
            ) : null}

            <span className={`inline-flex items-center gap-1.5 ${watched ? 'text-jade' : 'text-subtle'}`}>
              <span className={`h-1.5 w-1.5 rounded-full ${watched ? 'bg-jade' : 'bg-subtle'}`} aria-hidden="true" />
              {watched ? '已看过' : '未看过'}
            </span>

            {createdDate ? <span className="tabular-nums text-subtle">{createdDate}</span> : null}
          </div>

          <MagnetActions
            item={item}
            onCopy={onCopyMagnet}
            onOpen={onOpenMagnet}
            onOpenSource={onOpenSource}
            xunleiOpen={xunleiOpen}
            onToggleXunlei={onToggleXunlei}
            onCloseXunlei={onCloseXunlei}
          />

          {error ? (
            <p
              role="alert"
              className="mt-4 rounded-xl border border-danger/40 bg-danger/10 p-3.5 text-xs font-medium break-words text-danger"
            >
              {error}
            </p>
          ) : null}
        </div>

        <aside
          aria-label="标注操作与快捷键"
          className="hidden flex-col justify-between border-t border-line pt-5 lg:flex lg:border-t-0 lg:border-l lg:pt-0 lg:pl-7"
        >
          <div className="flex flex-col gap-2.5">
            <ActionButton
              tone="like"
              active={currentLabel === 1}
              disabled={busy}
              onClick={onLike}
              icon={<Heart size={17} />}
              label="喜欢 (1)"
            />
            <ActionButton
              tone="dislike"
              active={currentLabel === 0}
              disabled={busy}
              onClick={onDislike}
              icon={<ThumbsDown size={17} />}
              label="不喜欢 (2)"
            />
            <ActionButton
              tone="skip"
              disabled={busy}
              onClick={onSkip}
              icon={<SkipForward size={17} />}
              label="跳过 (3)"
            />
            <ActionButton
              tone={watched ? 'watched' : 'unwatched'}
              active={watched}
              disabled={busy}
              onClick={onWatched}
              icon={watched ? <CheckCheck size={17} /> : <CircleDashed size={17} />}
              label={watched ? '已看过 (4)' : '未看过 (4)'}
            />
          </div>

          <div className="mt-6 border-t border-line pt-4">
            <div className="mb-2.5 flex items-center gap-1.5 text-xs font-medium text-muted">
              <Keyboard size={14} className="text-subtle" />
              快捷键
            </div>
            <div className="grid grid-cols-2 gap-x-2 gap-y-2 text-xs text-muted">
              <span className="flex items-center gap-1.5"><kbd className="ui-kbd">1</kbd>喜欢</span>
              <span className="flex items-center gap-1.5"><kbd className="ui-kbd">2</kbd>不喜欢</span>
              <span className="flex items-center gap-1.5"><kbd className="ui-kbd">3</kbd>跳过</span>
              <span className="flex items-center gap-1.5"><kbd className="ui-kbd">4</kbd>切换已看</span>
              <span className="flex items-center gap-1.5"><kbd className="ui-kbd">D</kbd>推送迅雷</span>
              <span className="flex items-center gap-1.5"><kbd className="ui-kbd">M</kbd>复制链接</span>
              <span className="flex items-center gap-1.5"><kbd className="ui-kbd">Z</kbd>撤销标注</span>
              <span className="flex items-center gap-1.5 whitespace-nowrap"><kbd className="ui-kbd">←/→</kbd>切图</span>
            </div>
          </div>
        </aside>
      </div>

      <MobileLabelBar
        busy={busy}
        currentLabel={currentLabel}
        watched={watched}
        onLike={onLike}
        onDislike={onDislike}
        onSkip={onSkip}
        onWatched={onWatched}
      />
    </>
  )
}

function MobileLabelBar({
  busy,
  currentLabel,
  watched,
  onLike,
  onDislike,
  onSkip,
  onWatched,
}: {
  busy: boolean
  currentLabel: number | null
  watched: boolean
  onLike: () => void
  onDislike: () => void
  onSkip: () => void
  onWatched: () => void
}) {
  if (typeof document === 'undefined') return null

  return createPortal(
    <div className="fixed inset-x-0 bottom-0 z-40 border-t border-line bg-surface pb-[env(safe-area-inset-bottom,0px)] shadow-[0_-8px_24px_rgba(0,0,0,0.28)] lg:hidden">
      <div className="mx-auto grid max-w-xl grid-cols-4 gap-1.5 px-2.5 py-2 sm:gap-2 sm:px-4">
        <ActionButton stacked tone="like" active={currentLabel === 1} disabled={busy} onClick={onLike} icon={<Heart size={18} />} label="喜欢" />
        <ActionButton stacked tone="dislike" active={currentLabel === 0} disabled={busy} onClick={onDislike} icon={<ThumbsDown size={18} />} label="不喜欢" />
        <ActionButton stacked tone="skip" disabled={busy} onClick={onSkip} icon={<SkipForward size={18} />} label="跳过" />
        <ActionButton
          stacked
          tone={watched ? 'watched' : 'unwatched'}
          active={watched}
          disabled={busy}
          onClick={onWatched}
          icon={watched ? <CheckCheck size={18} /> : <CircleDashed size={18} />}
          label={watched ? '已看' : '未看'}
        />
      </div>
    </div>,
    document.body,
  )
}
