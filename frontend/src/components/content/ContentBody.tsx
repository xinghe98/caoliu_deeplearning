import { CheckCheck, CircleDashed, Heart, SkipForward, ThumbsDown, Clock, Tag, Cpu, Keyboard } from 'lucide-react'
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
      <div className="grid gap-4 sm:gap-8 p-3.5 sm:p-6 md:grid-cols-[minmax(0,1fr)_auto] md:p-8">
        <div>
          <h2 className="page-heading max-w-3xl text-base sm:text-2xl md:text-3xl font-extrabold leading-snug break-words text-slate-900 tracking-tight">
            {item.title_clean || '无标题'}
          </h2>

          <div className="mt-2 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-slate-500 sm:hidden">
            {item.probability != null ? (
              <span className={`tabular-nums ${positivePrediction ? 'font-bold text-[#5B4EFF]' : 'font-medium text-slate-600'}`}>
                偏好 {(item.probability * 100).toFixed(0)}%
              </span>
            ) : null}
            {currentLabel === 1 ? (
              <span className="font-bold text-rose-600">喜欢</span>
            ) : currentLabel === 0 ? (
              <span className="font-semibold text-slate-700">不喜欢</span>
            ) : null}
            {watched ? (
              <span className="font-semibold text-[#5B4EFF]">已看过</span>
            ) : null}
            {createdDate ? (
              <span className="tabular-nums text-slate-400">{createdDate}</span>
            ) : null}
          </div>

          <div className="mt-4 hidden sm:flex flex-wrap items-center gap-2.5 text-xs">
            {item.model_version ? (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-white/80 backdrop-blur-md px-3.5 py-1.5 text-slate-700 font-semibold border border-white/90 shadow-xs">
                <Cpu size={13} className="text-[#5B4EFF]" />
                模型 {item.model_version}
              </span>
            ) : null}

            {item.probability != null ? (
              <span
                className={`inline-flex items-center gap-1.5 rounded-full backdrop-blur-md px-3.5 py-1.5 border shadow-xs ${
                  positivePrediction
                    ? 'bg-[#5B4EFF]/15 text-[#5B4EFF] border-[#5B4EFF]/35 font-bold'
                    : 'bg-white/80 text-slate-600 border-white/90 font-semibold'
                }`}
              >
                <span className={`status-dot ${positivePrediction ? 'bg-[#5B4EFF]' : 'bg-amber-500'}`} />
                模型预测 {(item.probability * 100).toFixed(1)}% · 阈值 {(threshold * 100).toFixed(1)}%
              </span>
            ) : null}

            {currentLabel === 0 || currentLabel === 1 ? (
              <span
                className={`inline-flex items-center gap-1.5 rounded-full backdrop-blur-md px-3.5 py-1.5 font-semibold border ${
                  currentLabel === 1
                    ? 'bg-rose-500/10 text-rose-700 border-rose-200'
                    : 'bg-slate-800/10 text-slate-800 border-slate-300'
                }`}
              >
                <Tag size={13} className={currentLabel === 1 ? 'text-rose-500' : 'text-slate-700'} />
                {currentLabel === 1 ? '人工喜欢' : '人工不喜欢'}
                {labeledDate ? ` · 标注于 ${labeledDate}` : ''}
              </span>
            ) : null}

            {createdDate ? (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-white/80 backdrop-blur-md px-3.5 py-1.5 text-slate-600 font-semibold border border-white/90 shadow-xs">
                <Clock size={13} />
                {createdDate}
              </span>
            ) : null}

            <span className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 font-bold ${
              watched
                ? 'bg-[#5B4EFF]/15 text-[#5B4EFF] border border-[#5B4EFF]/30'
                : 'bg-slate-200/60 text-slate-600 border border-slate-300/60'
            }`}>
              <span className={`status-dot ${watched ? 'bg-[#5B4EFF]' : 'bg-slate-400'}`} />
              {watched ? '已看过' : '未看过'}
            </span>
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

          {error ? <p role="alert" className="mt-4 rounded-2xl bg-rose-500/10 border border-rose-200 p-3.5 text-xs font-bold text-rose-600">{error}</p> : null}
        </div>

        <div className="hidden flex-col justify-between border-l border-slate-200/80 pl-8 md:flex md:w-[290px]">
          <div className="flex flex-col gap-3">
            <ActionButton
              tone="like"
              active={currentLabel === 1}
              disabled={busy}
              onClick={onLike}
              icon={<Heart size={18} />}
              label="喜欢 (1)"
            />
            <ActionButton
              tone="dislike"
              active={currentLabel === 0}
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
              active={watched}
              disabled={busy}
              onClick={onWatched}
              icon={watched ? <CheckCheck size={18} /> : <CircleDashed size={18} />}
              label={watched ? '已看过 (4)' : '未看过 (4)'}
            />
          </div>

          <div className="mt-6 rounded-2xl border border-white/90 bg-white/60 backdrop-blur-md p-4 text-[0.75rem] text-slate-600 leading-relaxed shadow-xs">
            <div className="flex items-center gap-1.5 font-bold text-slate-900 mb-2">
              <Keyboard size={14} className="text-[#5B4EFF]" /> 快捷键支持
            </div>
            <div className="grid grid-cols-2 gap-x-2 gap-y-1.5 font-medium">
              <span><kbd className="font-mono bg-white px-1.5 py-0.5 rounded-md border border-slate-200 shadow-xs">1</kbd> 喜欢</span>
              <span><kbd className="font-mono bg-white px-1.5 py-0.5 rounded-md border border-slate-200 shadow-xs">2</kbd> 不喜欢</span>
              <span><kbd className="font-mono bg-white px-1.5 py-0.5 rounded-md border border-slate-200 shadow-xs">3</kbd> 跳过</span>
              <span><kbd className="font-mono bg-white px-1.5 py-0.5 rounded-md border border-slate-200 shadow-xs">4</kbd> 切换已看</span>
              <span><kbd className="font-mono bg-white px-1.5 py-0.5 rounded-md border border-slate-200 shadow-xs">D</kbd> 推送迅雷</span>
              <span><kbd className="font-mono bg-white px-1.5 py-0.5 rounded-md border border-slate-200 shadow-xs">M</kbd> 复制链接</span>
              <span><kbd className="font-mono bg-white px-1.5 py-0.5 rounded-md border border-slate-200 shadow-xs">Z</kbd> 撤销标注</span>
              <span className="whitespace-nowrap"><kbd className="font-mono bg-white px-1.5 py-0.5 rounded-md border border-slate-200 shadow-xs">←/→</kbd> 切换图片</span>
            </div>
          </div>
        </div>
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
    <div className="fixed inset-x-0 bottom-0 z-40 border-t border-white/80 bg-white/85 backdrop-blur-2xl p-2.5 sm:p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] shadow-2xl md:hidden">
      <div className="mx-auto grid max-w-lg grid-cols-4 gap-1.5 sm:gap-2">
        <ActionButton tone="like" active={currentLabel === 1} disabled={busy} onClick={onLike} icon={<Heart size={15} />} label="喜欢" />
        <ActionButton tone="dislike" active={currentLabel === 0} disabled={busy} onClick={onDislike} icon={<ThumbsDown size={15} />} label="不喜欢" />
        <ActionButton tone="skip" disabled={busy} onClick={onSkip} icon={<SkipForward size={15} />} label="跳过" />
        <ActionButton
          tone={watched ? 'watched' : 'unwatched'}
          active={watched}
          disabled={busy}
          onClick={onWatched}
          icon={watched ? <CheckCheck size={15} /> : <CircleDashed size={15} />}
          label={watched ? '已看' : '未看'}
        />
      </div>
    </div>,
    document.body,
  )
}



