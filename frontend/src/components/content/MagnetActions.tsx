import { useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  Clock,
  Copy,
  Download,
  ExternalLink,
  Globe,
  Loader2,
  Magnet,
  PauseCircle,
} from 'lucide-react'
import type { ContentRead, DownloadPhase, DownloadSummaryRead } from '../../api/types'
import { clampProgress, formatBytes, XunleiPushPanel } from './XunleiPushPanel'

type MagnetActionsProps = {
  item: ContentRead
  onCopy: () => void
  onOpen: () => void
  onOpenSource?: () => void
  xunleiOpen?: boolean
  onToggleXunlei?: () => void
  onCloseXunlei?: () => void
}

type DownloadStatusMeta = {
  /** Short fixed label for the status badge (never contains percentages). */
  badgeText: string
  /** Fixed-width action button label (always 3-4 CJK chars, never digits). */
  actionLabel: string
  badgeClass: string
  barClass: string
  icon: typeof Clock
  spinIcon?: boolean
  isComplete: boolean
  showProgress: boolean
}

function downloadStatusMeta(download: DownloadSummaryRead): DownloadStatusMeta {
  switch (download.phase) {
    case 'complete':
      return {
        badgeText: '已完成',
        actionLabel: '已下载',
        badgeClass: 'bg-jade/15 text-jade',
        barClass: 'bg-jade',
        icon: CheckCircle2,
        isComplete: true,
        showProgress: false,
      }
    case 'running':
      return {
        badgeText: '下载中',
        actionLabel: '查看进度',
        badgeClass: 'bg-accent/15 text-accent',
        barClass: 'bg-accent',
        icon: Loader2,
        spinIcon: true,
        isComplete: false,
        showProgress: true,
      }
    case 'pending':
      return {
        badgeText: '排队中',
        actionLabel: '查看进度',
        badgeClass: 'bg-warn/15 text-warn',
        barClass: 'bg-warn',
        icon: Clock,
        isComplete: false,
        showProgress: true,
      }
    case 'paused':
      return {
        badgeText: '已暂停',
        actionLabel: '查看进度',
        badgeClass: 'bg-elevated text-muted',
        barClass: 'bg-warn',
        icon: PauseCircle,
        isComplete: false,
        showProgress: true,
      }
    case 'error':
      return {
        badgeText: '下载异常',
        actionLabel: '重新推送',
        badgeClass: 'bg-danger/15 text-danger',
        barClass: 'bg-danger',
        icon: AlertTriangle,
        isComplete: false,
        showProgress: false,
      }
    default:
      return {
        badgeText: '任务缺失',
        actionLabel: '重新推送',
        badgeClass: 'bg-elevated text-muted',
        barClass: 'bg-elevated',
        icon: AlertCircle,
        isComplete: false,
        showProgress: false,
      }
  }
}

function downloadMetaLine(download: DownloadSummaryRead, isRenamed: boolean, firstRenamedName?: string): string {
  const phase: DownloadPhase = download.phase
  if (phase === 'running') {
    return download.speed_bytes > 0 ? `${formatBytes(download.speed_bytes)}/s` : '迅雷后台下载中'
  }
  if (phase === 'pending') return '排队等待迅雷调度'
  if (phase === 'paused') return '任务已暂停，点击可查看或重新推送'
  if (phase === 'error') return download.error_message || '上次下载异常，点击可重新推送'
  if (phase === 'missing') return '未找到关联的迅雷任务，可重新推送'
  if (isRenamed && firstRenamedName) return `视频文件：${firstRenamedName}`
  return '已保存到 NAS，点击可管理视频文件名'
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
  const StatusIcon = statusMeta?.icon
  const showPct = Boolean(download && (download.phase === 'running' || download.phase === 'paused'))

  return (
    <section aria-label="磁力与下载" className="mt-5 border-t border-line pt-4 sm:mt-6 sm:pt-5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-muted">磁力与下载</span>
        {!hasMagnet ? <span className="text-[11px] text-subtle">无磁力链接</span> : null}
      </div>

      <div className="mt-2 flex min-w-0 items-center gap-2 rounded-lg border border-line bg-canvas px-2.5 py-2">
        <Magnet size={13} className="shrink-0 text-subtle" />
        <code
          className={`min-w-0 flex-1 truncate font-mono text-[11px] ${
            hasMagnet ? 'text-muted select-all' : 'text-subtle'
          }`}
          title={hasMagnet ? item.magnet_uri : undefined}
        >
          {hasMagnet ? item.magnet_uri : '当前内容暂无磁力链接'}
        </code>
      </div>

      {download && statusMeta && StatusIcon ? (
        <button
          type="button"
          disabled={!hasMagnet}
          onClick={handleOpenModal}
          aria-haspopup="dialog"
          aria-label={`迅雷下载状态：${statusMeta.badgeText}，查看详情与管理`}
          className="mt-2.5 block min-h-11 w-full min-w-0 cursor-pointer overflow-hidden rounded-xl border border-line bg-canvas p-3 text-left transition-colors duration-150 hover:border-line-strong disabled:cursor-default"
        >
          <div className="flex min-w-0 items-center gap-2">
            <span className={`ui-badge shrink-0 ${statusMeta.badgeClass}`}>
              <StatusIcon
                size={11}
                className={`shrink-0 ${statusMeta.spinIcon ? 'animate-spin' : ''}`}
              />
              {statusMeta.badgeText}
            </span>

            <span className="min-w-0 flex-1 truncate text-xs text-muted" title={displayTitle}>
              {displayTitle}
            </span>

            {showPct ? (
              <span
                className="shrink-0 font-mono text-xs font-semibold tabular-nums text-ink"
                aria-label={`进度 ${pct}%`}
              >
                <span className="inline-block w-[3ch] text-right">{pct}</span>%
              </span>
            ) : (
              <ChevronRight size={15} className="shrink-0 text-subtle" aria-hidden="true" />
            )}
          </div>

          {statusMeta.showProgress ? (
            <div className="ui-progress mt-2.5">
              <div
                className={`ui-progress-fill ${statusMeta.barClass}`}
                style={{ transform: `scaleX(${pct / 100})` }}
              />
            </div>
          ) : null}

          <div className="mt-2 flex min-w-0 items-center text-[11px] text-subtle">
            <span className="min-w-0 truncate" title={downloadMetaLine(download, isRenamed, renamedFiles[0]?.new_name)}>
              {downloadMetaLine(download, isRenamed, renamedFiles[0]?.new_name)}
            </span>
          </div>
        </button>
      ) : null}

      <div
        className={`mt-2.5 grid grid-cols-2 gap-2 ${
          hasSourceUrl ? 'sm:grid-cols-4' : 'sm:grid-cols-3'
        }`}
      >
        <button
          type="button"
          disabled={!hasMagnet}
          aria-haspopup="dialog"
          aria-expanded={isOpen}
          onClick={handleToggle}
          className={`ui-btn-primary w-full min-w-0 overflow-hidden px-3 text-xs ${
            statusMeta?.isComplete ? 'border-jade bg-jade hover:border-jade hover:bg-jade' : ''
          }`}
        >
          <Download size={15} className="shrink-0" />
          <span className="truncate">
            {statusMeta ? statusMeta.actionLabel : '推送迅雷'}
            <span className="hidden xl:inline"> (D)</span>
          </span>
        </button>

        <button
          type="button"
          disabled={!hasMagnet}
          className="ui-btn-secondary w-full min-w-0 overflow-hidden px-3 text-xs"
          onClick={onCopy}
        >
          <Copy size={15} className="shrink-0" />
          <span className="truncate">
            复制磁力<span className="hidden xl:inline"> (M)</span>
          </span>
        </button>

        <button
          type="button"
          disabled={!hasMagnet}
          className="ui-btn-secondary w-full min-w-0 overflow-hidden px-3 text-xs"
          onClick={onOpen}
        >
          <ExternalLink size={15} className="shrink-0" />
          <span className="truncate">本机打开</span>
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
            className="ui-btn-secondary w-full min-w-0 overflow-hidden px-3 text-xs"
          >
            <Globe size={15} className="shrink-0" />
            <span className="truncate">打开源站</span>
          </a>
        ) : null}
      </div>

      {isOpen ? <XunleiPushPanel key={item.id} item={item} onClose={handleClose} /> : null}
    </section>
  )
}
