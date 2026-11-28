import { useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Copy,
  Download,
  ExternalLink,
  Globe,
  Magnet,
  PauseCircle,
} from 'lucide-react'
import type { ContentRead, DownloadSummaryRead } from '../../api/types'
import { clampProgress, XunleiPushPanel } from './XunleiPushPanel'

type MagnetActionsProps = {
  item: ContentRead
  onCopy: () => void
  onOpen: () => void
  onOpenSource?: () => void
  xunleiOpen?: boolean
  onToggleXunlei?: () => void
  onCloseXunlei?: () => void
}

function downloadStatusMeta(download: DownloadSummaryRead) {
  const pct = clampProgress(download.progress)
  if (download.phase === 'complete') {
    return {
      badgeText: '已完成',
      badgeClass: 'bg-emerald-500/20 text-emerald-300 border-emerald-400/40',
      buttonLabel: '已下载',
      isComplete: true,
    }
  }
  if (download.phase === 'running') {
    return {
      badgeText: `下载中 ${pct}%`,
      badgeClass: 'bg-[#5B4EFF]/25 text-indigo-200 border-[#5B4EFF]/50',
      buttonLabel: `下载中 ${pct}%`,
      isComplete: false,
    }
  }
  if (download.phase === 'pending') {
    return {
      badgeText: '排队中',
      badgeClass: 'bg-amber-500/20 text-amber-200 border-amber-400/35',
      buttonLabel: '排队中',
      isComplete: false,
    }
  }
  if (download.phase === 'paused') {
    return {
      badgeText: pct > 0 ? `已暂停 ${pct}%` : '已暂停',
      badgeClass: 'bg-slate-500/25 text-slate-200 border-slate-400/35',
      buttonLabel: '已暂停',
      isComplete: false,
    }
  }
  if (download.phase === 'error') {
    return {
      badgeText: '下载异常',
      badgeClass: 'bg-rose-500/20 text-rose-300 border-rose-400/40',
      buttonLabel: '重推迅雷',
      isComplete: false,
    }
  }
  return {
    badgeText: '任务缺失',
    badgeClass: 'bg-slate-500/25 text-slate-300 border-slate-400/35',
    buttonLabel: '重推迅雷',
    isComplete: false,
  }
}

export function MagnetActions({
  item,
  onCopy,
  onOpen,
  onOpenSource,
  xunleiOpen,
  onToggleXunlei,
  onCloseXunlei,
}: MagnetActionsProps) {
  const [localOpenId, setLocalOpenId] = useState<string | null>(null)

  const hasMagnet = Boolean(item.magnet_uri?.trim())
  const sourceUrl = item.source_url?.trim() ?? ''
  const hasSourceUrl = sourceUrl.startsWith('http://') || sourceUrl.startsWith('https://')
  const isOpen =
    xunleiOpen !== undefined ? xunleiOpen : hasMagnet && localOpenId === item.id

  const handleToggle = () => {
    if (!hasMagnet) return
    if (onToggleXunlei) {
      onToggleXunlei()
      return
    }
    setLocalOpenId((prev) => (prev === item.id ? null : item.id))
  }

  const handleOpenModal = () => {
    if (!hasMagnet) return
    if (!isOpen) {
      handleToggle()
    }
  }

  const handleClose = () => {
    if (onCloseXunlei) {
      onCloseXunlei()
      return
    }
    setLocalOpenId(null)
  }

  const download = item.download ?? null
  const statusMeta = download ? downloadStatusMeta(download) : null
  const pct = download ? clampProgress(download.progress) : 0
  const renamedFiles = download?.renamed_files ?? []
  const isRenamed = download?.rename_status === 'renamed' && renamedFiles.length > 0
  const displayTitle = isRenamed
    ? renamedFiles[0].new_name
    : download?.archive_name || item.title_clean || '默认归档'

  return (
    <div className="mt-3.5 sm:mt-5 dark-card p-3 sm:p-4 transition-all duration-200">
      <div className="hidden sm:flex items-center gap-2.5 rounded-xl border border-white/10 bg-black/35 px-3 py-2 mb-3">
        <Magnet size={13} className="shrink-0 text-[#7C6CF7]" />
        <code
          className={`min-w-0 flex-1 truncate font-mono text-xs font-medium ${
            hasMagnet ? 'select-all text-indigo-200/90' : 'text-slate-500'
          }`}
        >
          {hasMagnet ? item.magnet_uri : '当前内容暂无磁力链接'}
        </code>
      </div>

      {download && statusMeta ? (
        <button
          type="button"
          disabled={!hasMagnet}
          onClick={handleOpenModal}
          className="mb-2.5 w-full rounded-xl border border-white/10 bg-white/[0.06] px-2.5 py-2 text-left transition-colors hover:bg-white/[0.11] cursor-pointer disabled:cursor-default"
        >
          <div className="flex items-center gap-2 min-w-0">
            <span
              className={`shrink-0 inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[0.68rem] font-bold tabular-nums ${statusMeta.badgeClass}`}
            >
              {download.phase === 'complete' ? (
                <CheckCircle2 size={11} className="shrink-0" />
              ) : download.phase === 'error' ? (
                <AlertTriangle size={11} className="shrink-0" />
              ) : download.phase === 'paused' ? (
                <PauseCircle size={11} className="shrink-0" />
              ) : (
                <Clock size={11} className="shrink-0" />
              )}
              {statusMeta.badgeText}
            </span>

            <span className="min-w-0 flex-1 truncate text-xs font-semibold text-slate-200">
              {displayTitle}
            </span>

            {download.phase === 'complete' && !isRenamed ? (
              <span className="shrink-0 text-[0.68rem] font-bold text-emerald-300">
                点此改名
              </span>
            ) : null}
          </div>

          {download.phase === 'running' ? (
            <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full bg-[#5B4EFF] transition-all duration-300"
                style={{ width: `${pct}%` }}
              />
            </div>
          ) : null}
        </button>
      ) : null}

      <div
        className={`grid ${
          hasSourceUrl ? 'grid-cols-2' : 'grid-cols-3'
        } sm:flex sm:flex-nowrap items-center gap-1.5 sm:gap-2`}
      >
        <button
          type="button"
          disabled={!hasMagnet}
          aria-haspopup="dialog"
          aria-expanded={isOpen}
          onClick={handleToggle}
          className={`min-h-10 sm:min-h-11 inline-flex sm:flex-[1.25] items-center justify-center gap-1.5 px-3 sm:px-3.5 py-2 text-[0.72rem] sm:text-xs font-bold rounded-full whitespace-nowrap transition-all duration-200 cursor-pointer disabled:cursor-not-allowed disabled:opacity-40 tabular-nums ${
            statusMeta?.isComplete
              ? 'border border-emerald-400/45 bg-emerald-600/85 text-white hover:bg-emerald-500'
              : 'primary-button !min-h-10 sm:!min-h-11 !px-3 sm:!px-3.5 !py-2'
          }`}
        >
          <Download size={13} className="shrink-0" />
          <span>
            {statusMeta ? statusMeta.buttonLabel : '推送迅雷'}
            <span className="hidden md:inline"> (D)</span>
          </span>
        </button>

        <button
          type="button"
          disabled={!hasMagnet}
          className="inline-flex min-h-10 sm:min-h-11 sm:flex-1 items-center justify-center gap-1.5 px-2.5 sm:px-3 py-2 text-[0.72rem] sm:text-xs font-bold border border-white/20 bg-white/10 text-white hover:bg-white hover:text-slate-900 rounded-full whitespace-nowrap transition-all duration-200 cursor-pointer disabled:cursor-not-allowed disabled:opacity-40"
          onClick={onCopy}
        >
          <Copy size={13} className="shrink-0" />
          <span>
            复制磁力<span className="hidden md:inline"> (M)</span>
          </span>
        </button>

        <button
          type="button"
          disabled={!hasMagnet}
          className="inline-flex min-h-10 sm:min-h-11 sm:flex-1 items-center justify-center gap-1.5 px-2.5 sm:px-3 py-2 text-[0.72rem] sm:text-xs font-bold border border-[#5B4EFF]/50 bg-[#5B4EFF]/20 text-indigo-200 hover:bg-[#5B4EFF] hover:text-white rounded-full whitespace-nowrap transition-all duration-200 cursor-pointer disabled:cursor-not-allowed disabled:opacity-40"
          onClick={onOpen}
        >
          <ExternalLink size={13} className="shrink-0" />
          <span className="sm:hidden">打开</span>
          <span className="hidden sm:inline">本机打开</span>
        </button>

        {hasSourceUrl ? (
          <a
            href={sourceUrl}
            target="_blank"
            rel="noopener noreferrer"
            onClick={(event) => {
              if (onOpenSource) {
                event.preventDefault()
                onOpenSource()
              }
            }}
            className="inline-flex min-h-10 sm:min-h-11 sm:flex-1 items-center justify-center gap-1.5 px-2.5 sm:px-3 py-2 text-[0.72rem] sm:text-xs font-bold border border-white/20 bg-white/10 text-slate-200 hover:bg-white hover:text-slate-900 rounded-full whitespace-nowrap transition-all duration-200 cursor-pointer"
          >
            <Globe size={13} className="shrink-0" />
            <span className="sm:hidden">源站</span>
            <span className="hidden sm:inline">打开源站</span>
          </a>
        ) : null}
      </div>

      {isOpen ? <XunleiPushPanel key={item.id} item={item} onClose={handleClose} /> : null}
    </div>
  )
}
