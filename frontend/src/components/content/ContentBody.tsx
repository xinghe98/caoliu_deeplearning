import { CheckCheck, CircleDashed, Heart, SkipForward, ThumbsDown, Clock, Tag, Cpu, Keyboard } from 'lucide-react'
import type { ContentRead } from '../../api/types'
import { ActionButton } from './ActionButton'
import { MagnetActions } from './MagnetActions'

type ContentBodyProps = {
  item: ContentRead
  busy: boolean
  error: string
  onLike: () => void
  onDislike: () => void
  onSkip: () => void
  onWatched: () => void
  onCopyMagnet: () => void
  onOpenMagnet: () => void
}

export function ContentBody({
  item,
  busy,
  error,
  onLike,
  onDislike,
  onSkip,
  onWatched,
  onCopyMagnet,
  onOpenMagnet,
}: ContentBodyProps) {
  const watched = Boolean(item.is_watched)

  return (
    <>
      <div className="grid gap-8 p-6 md:grid-cols-[minmax(0,1fr)_auto] md:p-8">
        <div>
          <h2 className="page-heading max-w-3xl text-2xl font-bold leading-snug break-words text-ink">
            {item.title_clean || '无标题'}
          </h2>

          <div className="mt-4 flex flex-wrap items-center gap-2 text-xs">
            <span className="inline-flex items-center gap-1 rounded-md bg-canvas px-2.5 py-1 text-muted font-medium border border-line/60">
              <Cpu size={13} className="text-teal" />
              模型 {item.model_version || '尚未指定'}
            </span>

            {item.labeled_at && (item.current_label === 0 || item.current_label === 1) ? (
              <span className="inline-flex items-center gap-1 rounded-md bg-canvas px-2.5 py-1 text-muted font-medium border border-line/60">
                <Tag size={13} className="text-like" />
                标注于{' '}
                {(() => {
                  const time = new Date(item.labeled_at)
                  if (Number.isNaN(time.getTime())) return '未知'
                  const y = time.getFullYear()
                  const m = String(time.getMonth() + 1).padStart(2, '0')
                  const d = String(time.getDate()).padStart(2, '0')
                  return `${y}/${m}/${d}`
                })()}
              </span>
            ) : null}

            <span className="inline-flex items-center gap-1 rounded-md bg-canvas px-2.5 py-1 text-muted font-medium border border-line/60">
              <Clock size={13} />
              {new Date(item.created_at).toLocaleDateString('zh-CN')}
            </span>

            <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 font-semibold ${
              watched ? 'bg-teal-soft text-teal border border-teal/20' : 'bg-canvas text-muted border border-line/60'
            }`}>
              <span className={`status-dot ${watched ? 'text-teal' : 'text-muted'}`} />
              {watched ? '已看过' : '未看过'}
            </span>
          </div>

          <MagnetActions item={item} onCopy={onCopyMagnet} onOpen={onOpenMagnet} />

          {error ? <p role="alert" className="mt-4 rounded-lg bg-like-soft p-3 text-xs font-semibold text-like">{error}</p> : null}
        </div>

        <div className="hidden flex-col justify-between border-l border-line/80 pl-8 md:flex md:w-[280px]">
          <div className="flex flex-col gap-2.5">
            <ActionButton
              tone="like"
              disabled={busy}
              onClick={onLike}
              icon={<Heart size={18} />}
              label="喜欢 (1)"
            />
            <ActionButton
              tone="dislike"
              disabled={busy}
              onClick={onDislike}
              icon={<ThumbsDown size={18} />}
              label="不喜欢 (2)"
            />
            <ActionButton
              tone="skip"
              disabled={busy}
              onClick={onSkip}
              icon={<SkipForward size={18} />}
              label="跳过 (3)"
            />
            <ActionButton
              tone={watched ? 'watched' : 'unwatched'}
              disabled={busy}
              onClick={onWatched}
              icon={watched ? <CheckCheck size={18} /> : <CircleDashed size={18} />}
              label={watched ? '已看过 (4)' : '未看过 (4)'}
            />
          </div>

          <div className="mt-6 rounded-xl border border-line/60 bg-canvas/60 p-3 text-[0.72rem] text-muted leading-relaxed">
            <div className="flex items-center gap-1.5 font-semibold text-ink mb-1.5">
              <Keyboard size={13} className="text-teal" /> 快捷键支持
            </div>
            <div className="grid grid-cols-2 gap-x-2 gap-y-1">
              <span><kbd className="font-mono bg-panel px-1 py-0.5 rounded border border-line">1</kbd> 喜欢</span>
              <span><kbd className="font-mono bg-panel px-1 py-0.5 rounded border border-line">2</kbd> 不喜欢</span>
              <span><kbd className="font-mono bg-panel px-1 py-0.5 rounded border border-line">3</kbd> 跳过</span>
              <span><kbd className="font-mono bg-panel px-1 py-0.5 rounded border border-line">4</kbd> 切换已看</span>
              <span><kbd className="font-mono bg-panel px-1 py-0.5 rounded border border-line">M</kbd> 复制链接</span>
              <span><kbd className="font-mono bg-panel px-1 py-0.5 rounded border border-line">Z</kbd> 撤销标注</span>
              <span className="col-span-2"><kbd className="font-mono bg-panel px-1 py-0.5 rounded border border-line">← / →</kbd> 切换图片</span>
            </div>
          </div>
        </div>
      </div>

      <MobileLabelBar
        busy={busy}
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
  watched,
  onLike,
  onDislike,
  onSkip,
  onWatched,
}: {
  busy: boolean
  watched: boolean
  onLike: () => void
  onDislike: () => void
  onSkip: () => void
  onWatched: () => void
}) {
  return (
    <div className="fixed inset-x-0 bottom-0 z-40 border-t border-line/80 glass-panel p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] shadow-elevated md:hidden">
      <div className="mx-auto grid max-w-lg grid-cols-4 gap-2">
        <ActionButton tone="like" disabled={busy} onClick={onLike} icon={<Heart size={16} />} label="喜欢" />
        <ActionButton tone="dislike" disabled={busy} onClick={onDislike} icon={<ThumbsDown size={16} />} label="不喜欢" />
        <ActionButton tone="skip" disabled={busy} onClick={onSkip} icon={<SkipForward size={16} />} label="跳过" />
        <ActionButton
          tone={watched ? 'watched' : 'unwatched'}
          disabled={busy}
          onClick={onWatched}
          icon={watched ? <CheckCheck size={16} /> : <CircleDashed size={16} />}
          label={watched ? '已看' : '未看'}
        />
      </div>
    </div>
  )
}

