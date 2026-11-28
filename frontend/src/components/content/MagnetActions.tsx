import { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Copy,
  Download,
  ExternalLink,
  FileVideo,
  Folder,
  Globe,
  Magnet,
  PauseCircle,
  Pencil,
  RefreshCw,
} from 'lucide-react'
import { xunleiApi } from '../../api/endpoints'
import { HttpError } from '../../api/client'
import type { ContentRead, DownloadSummaryRead } from '../../api/types'
import { useToast } from '../Toast'
import {
  clampProgress,
  formatBytes,
  resolveFileExt,
  sanitizeVideoStem,
  XunleiPushPanel,
} from './XunleiPushPanel'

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
      buttonLabel: '已下载 · 查看/重推 (D)',
      isComplete: true,
    }
  }
  if (download.phase === 'running') {
    const speedPart = download.speed_bytes > 0 ? ` · ${formatBytes(download.speed_bytes)}/s` : ''
    return {
      badgeText: `下载中 ${pct}%${speedPart}`,
      badgeClass: 'bg-[#5B4EFF]/25 text-indigo-200 border-[#5B4EFF]/50',
      buttonLabel: `下载中 ${pct}% (D)`,
      isComplete: false,
    }
  }
  if (download.phase === 'pending') {
    return {
      badgeText: '排队中',
      badgeClass: 'bg-amber-500/20 text-amber-200 border-amber-400/35',
      buttonLabel: '排队中 · 查看 (D)',
      isComplete: false,
    }
  }
  if (download.phase === 'paused') {
    return {
      badgeText: pct > 0 ? `已暂停 ${pct}%` : '已暂停',
      badgeClass: 'bg-slate-500/25 text-slate-200 border-slate-400/35',
      buttonLabel: '已暂停 · 查看 (D)',
      isComplete: false,
    }
  }
  if (download.phase === 'error') {
    return {
      badgeText: '下载异常',
      badgeClass: 'bg-rose-500/20 text-rose-300 border-rose-400/40',
      buttonLabel: '下载异常 · 重推 (D)',
      isComplete: false,
    }
  }
  return {
    badgeText: '任务缺失',
    badgeClass: 'bg-slate-500/25 text-slate-300 border-slate-400/35',
    buttonLabel: '任务缺失 · 重推 (D)',
    isComplete: false,
  }
}

function selectedFilesSummary(download: DownloadSummaryRead): string {
  const files = download.selected_files ?? []
  if (files.length === 0) {
    return '整包寻源任务（未单独筛选子文件）'
  }
  const previewNames = files.slice(0, 3).map((file) => file.name).join(', ')
  const suffix = files.length > 3 ? ` 等共 ${files.length} 个` : ''
  return `包含 ${files.length} 个视频：${previewNames}${suffix}`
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
  const queryClient = useQueryClient()
  const { push } = useToast()
  const [localOpenId, setLocalOpenId] = useState<string | null>(null)
  const [editingRenameForId, setEditingRenameForId] = useState<string | null>(null)
  const [customRenameTitle, setCustomRenameTitle] = useState('')
  const [renameLocalError, setRenameLocalError] = useState('')

  const hasMagnet = Boolean(item.magnet_uri?.trim())
  const sourceUrl = item.source_url?.trim() ?? ''
  const hasSourceUrl = sourceUrl.startsWith('http://') || sourceUrl.startsWith('https://')
  const isOpen =
    xunleiOpen !== undefined ? xunleiOpen : hasMagnet && localOpenId === item.id
  const isEditingRename = editingRenameForId === item.id

  const handleToggle = () => {
    if (!hasMagnet) return
    if (onToggleXunlei) {
      onToggleXunlei()
      return
    }
    setLocalOpenId((prev) => (prev === item.id ? null : item.id))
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

  const renameMutation = useMutation({
    mutationFn: (targetArchiveName: string) =>
      xunleiApi.rename(item.id, {
        archive_name: (
          targetArchiveName.trim() ||
          item.title_clean ||
          download?.archive_name ||
          ''
        ).slice(0, 180),
      }),
    onSuccess: (res) => {
      setRenameLocalError('')
      setEditingRenameForId(null)
      // 原地更新详情与当前浏览队列缓存，切勿调用 invalidateQueries(['feed']) 以防卡片跳变
      queryClient.setQueryData<ContentRead>(['content', item.id], res.content)
      queryClient.setQueriesData<ContentRead[]>(
        { queryKey: ['feed'] },
        (cached) => cached?.map((entry) => (entry.id === item.id ? res.content : entry)),
      )
      void queryClient.invalidateQueries({ queryKey: ['contents'] })
      void queryClient.invalidateQueries({ queryKey: ['xunlei-preview', item.id] })

      if (res.renamed && res.renamed_files.length > 0) {
        const firstNew = res.renamed_files[0].new_name
        const moreSuffix =
          res.renamed_files.length > 1 ? ` 等 ${res.renamed_files.length} 个视频` : ''
        push({ message: `已将视频重命名为：${firstNew}${moreSuffix}` })
      } else {
        push({ message: res.detail || '已更新视频重命名状态' })
      }
    },
    onError: (err) => {
      const msg = err instanceof HttpError ? err.detail : '重命名视频文件失败'
      setRenameLocalError(msg)
      push({ message: msg })
    },
  })

  const renamedFiles = download?.renamed_files ?? []
  const isRenamed = download?.rename_status === 'renamed' && renamedFiles.length > 0
  const canQuickRename = Boolean(download && download.phase === 'complete' && !isRenamed)

  const waitingRenameHint = (() => {
    if (!download) return null
    const selected = download.selected_files ?? []
    const stem = sanitizeVideoStem(download.archive_name || item.title_clean || '未命名归档')
    if (selected.length === 0) {
      return { kind: 'whole' as const, stem }
    }
    const first = selected[0]
    if (first.target_name) {
      return {
        kind: 'known' as const,
        target: first.target_name,
        hasMore: selected.length > 1,
      }
    }
    const ext = resolveFileExt(first)
    if (ext) {
      const target = selected.length > 1 ? `${stem} - 01.${ext}` : `${stem}.${ext}`
      return {
        kind: 'known' as const,
        target,
        hasMore: selected.length > 1,
      }
    }
    return { kind: 'whole' as const, stem }
  })()

  const startCustomRename = () => {
    setRenameLocalError('')
    setCustomRenameTitle((item.title_clean || download?.archive_name || '').slice(0, 180))
    setEditingRenameForId(item.id)
  }

  return (
    <div className="mt-4 sm:mt-6 dark-card p-3.5 sm:p-5 transition-all duration-200">
      <div className="flex items-center justify-between gap-2 mb-2.5 sm:mb-3">
        <div className="flex items-center gap-2">
          <div className="flex h-6 w-6 sm:h-7 sm:w-7 items-center justify-center rounded-full bg-[#5B4EFF]/20 text-[#5B4EFF] border border-[#5B4EFF]/40">
            <Magnet size={13} className="text-[#5B4EFF]" />
          </div>
          <span className="text-[0.7rem] sm:text-xs font-bold text-slate-300 tracking-wider uppercase">磁力与来源</span>
        </div>
        <span className="text-[0.65rem] sm:text-[0.68rem] font-semibold text-slate-400 bg-white/10 px-2 py-0.5 rounded-full border border-white/10">
          {hasMagnet ? 'Magnet URI' : '无磁力链接'}
        </span>
      </div>

      <div className="rounded-xl sm:rounded-2xl border border-white/10 bg-black/40 p-2.5 sm:p-3.5 backdrop-blur-md">
        <code
          className={`block break-all font-mono text-[0.68rem] sm:text-xs leading-relaxed font-medium max-h-24 overflow-y-auto ${
            hasMagnet ? 'select-all text-indigo-200' : 'text-slate-500'
          }`}
        >
          {hasMagnet ? item.magnet_uri : '当前内容暂无磁力链接'}
        </code>
      </div>

      {download && statusMeta ? (
        <div className="mt-3 rounded-xl sm:rounded-2xl border border-white/12 bg-white/[0.06] p-3 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[0.68rem] sm:text-xs font-bold tabular-nums ${statusMeta.badgeClass}`}
              >
                {download.phase === 'complete' ? (
                  <CheckCircle2 size={12} className="shrink-0" />
                ) : download.phase === 'error' ? (
                  <AlertTriangle size={12} className="shrink-0" />
                ) : download.phase === 'paused' ? (
                  <PauseCircle size={12} className="shrink-0" />
                ) : (
                  <Clock size={12} className="shrink-0" />
                )}
                {statusMeta.badgeText}
              </span>

              {isRenamed ? (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/40 bg-emerald-500/20 px-2.5 py-0.5 text-[0.68rem] sm:text-xs font-bold text-emerald-300">
                  <FileVideo size={12} className="shrink-0" />
                  视频已重命名
                </span>
              ) : download.rename_status === 'failed' ? (
                <span className="inline-flex items-center gap-1 rounded-full border border-rose-400/40 bg-rose-500/20 px-2.5 py-0.5 text-[0.68rem] sm:text-xs font-bold text-rose-300">
                  <AlertTriangle size={12} className="shrink-0" />
                  改名待重试
                </span>
              ) : null}
            </div>

            {download.total_bytes > 0 ? (
              <span className="text-[0.68rem] font-mono font-semibold text-slate-300 tabular-nums">
                {formatBytes(download.total_bytes)}
              </span>
            ) : null}
          </div>

          {download.phase === 'running' || download.phase === 'paused' ? (
            <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full rounded-full bg-[#5B4EFF] transition-all duration-300"
                style={{ width: `${pct}%` }}
              />
            </div>
          ) : null}

          <div className="space-y-1 text-[0.68rem] sm:text-xs text-slate-200 leading-relaxed">
            <p className="flex items-start gap-1.5 break-all">
              <Folder size={13} className="mt-0.5 shrink-0 text-indigo-300" />
              <span>
                <span className="text-slate-400">归档目录/名称：</span>
                <strong className="font-bold text-white">
                  {download.archive_name || item.title_clean || '默认归档'}
                </strong>
              </span>
            </p>
            {download.target_path ? (
              <p className="text-slate-300 break-all">
                <span className="text-slate-400">落盘路径：</span>
                <code className="font-mono text-indigo-200">{download.target_path}</code>
              </p>
            ) : null}
            <p className="text-slate-300 break-all tabular-nums">
              {selectedFilesSummary(download)}
            </p>

            {/* 已完成视频重命名文件列表 */}
            {isRenamed ? (
              <div className="mt-1.5 rounded-xl border border-emerald-400/30 bg-emerald-500/12 px-2.5 py-2 space-y-1">
                {renamedFiles.length === 1 ? (
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="text-emerald-200 font-semibold break-all">
                      <span className="text-emerald-300/90">播放器文件名：</span>
                      <code className="font-mono font-bold text-white">
                        {renamedFiles[0].new_name}
                      </code>
                    </p>
                    {download.phase === 'complete' && !isEditingRename ? (
                      <button
                        type="button"
                        onClick={startCustomRename}
                        className="inline-flex items-center gap-1 rounded-full border border-white/20 bg-white/10 px-2.5 py-0.5 text-[0.65rem] font-bold text-slate-200 hover:bg-white/20 transition-colors cursor-pointer"
                      >
                        <Pencil size={10} /> 改名
                      </button>
                    ) : null}
                  </div>
                ) : (
                  <div className="space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-emerald-300 font-bold tabular-nums">
                        播放器文件名（已改名 {renamedFiles.length} 个视频）：
                      </span>
                      {download.phase === 'complete' && !isEditingRename ? (
                        <button
                          type="button"
                          onClick={startCustomRename}
                          className="inline-flex items-center gap-1 rounded-full border border-white/20 bg-white/10 px-2.5 py-0.5 text-[0.65rem] font-bold text-slate-200 hover:bg-white/20 transition-colors cursor-pointer"
                        >
                          <Pencil size={10} /> 重新命名
                        </button>
                      ) : null}
                    </div>
                    <ul className="max-h-28 overflow-y-auto space-y-0.5 font-mono text-[0.68rem] text-white">
                      {renamedFiles.map((rf) => (
                        <li key={rf.file_id || rf.new_name} className="break-all">
                          {rf.new_name}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            ) : null}

            {/* 下载中等待自动改名提示 */}
            {download.phase !== 'complete' &&
            download.rename_status === 'waiting' &&
            waitingRenameHint ? (
              waitingRenameHint.kind === 'known' ? (
                <p className="text-emerald-300 font-semibold break-all">
                  完成后自动改名为：
                  <code className="font-mono text-emerald-200">{waitingRenameHint.target}</code>
                  {waitingRenameHint.hasMore ? ' 等…' : '…'}
                </p>
              ) : (
                <p className="text-emerald-300 font-semibold break-all">
                  完成后自动将视频重命名为：
                  <code className="font-mono text-emerald-200">{waitingRenameHint.stem}</code>
                  （保留原格式后缀）
                </p>
              )
            ) : null}

            {download.rename_status === 'failed' && download.rename_error ? (
              <p className="text-rose-300 font-semibold break-all">
                改名失败原因：{download.rename_error}
              </p>
            ) : null}

            {download.phase === 'error' && download.error_message ? (
              <p className="text-rose-300 font-semibold break-all">
                异常详情：{download.error_message}
              </p>
            ) : null}
          </div>

          {/* 历史已完成或改名待重试任务：一键重命名为资源标题 + 可选微调 */}
          {canQuickRename && !isEditingRename ? (
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <button
                type="button"
                disabled={renameMutation.isPending}
                onClick={() =>
                  renameMutation.mutate(item.title_clean || download.archive_name || '')
                }
                className="min-h-9 inline-flex items-center gap-1.5 rounded-full border border-emerald-400/45 bg-emerald-600/85 px-3.5 py-1.5 text-[0.7rem] sm:text-xs font-bold text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50 transition-colors cursor-pointer"
              >
                <RefreshCw
                  size={12}
                  className={renameMutation.isPending ? 'animate-spin' : ''}
                />
                <span>
                  {renameMutation.isPending
                    ? '正在重命名视频…'
                    : download.rename_status === 'failed'
                      ? '重试重命名为资源标题'
                      : '一键重命名为资源标题'}
                </span>
              </button>

              <button
                type="button"
                disabled={renameMutation.isPending}
                onClick={startCustomRename}
                className="min-h-9 inline-flex items-center gap-1 rounded-full border border-white/20 bg-white/10 px-3 py-1.5 text-[0.7rem] sm:text-xs font-semibold text-slate-200 hover:bg-white/20 transition-colors cursor-pointer disabled:opacity-50"
              >
                <Pencil size={11} /> 自定义视频名
              </button>
            </div>
          ) : null}

          {/* 内联微调视频标题重命名输入框 */}
          {isEditingRename ? (
            <div className="pt-1 flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
              <input
                type="text"
                maxLength={180}
                value={customRenameTitle}
                onChange={(event) => setCustomRenameTitle(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && customRenameTitle.trim()) {
                    event.preventDefault()
                    renameMutation.mutate(customRenameTitle)
                  } else if (event.key === 'Escape') {
                    event.preventDefault()
                    setEditingRenameForId(null)
                  }
                }}
                placeholder="输入新的视频文件名标题（无需填后缀，自动保留原视频格式）"
                className="min-h-9 flex-1 rounded-xl border border-[#7C6CF7]/60 bg-black/55 px-3 py-1.5 text-xs font-semibold text-white placeholder:text-slate-500 outline-none focus:border-[#7C6CF7]"
              />
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={renameMutation.isPending || !customRenameTitle.trim()}
                  onClick={() => renameMutation.mutate(customRenameTitle)}
                  className="min-h-9 inline-flex items-center gap-1 rounded-full border border-emerald-400/45 bg-emerald-600/85 px-3.5 py-1.5 text-xs font-bold text-white hover:bg-emerald-500 disabled:opacity-50 transition-colors cursor-pointer"
                >
                  <Check size={12} />
                  <span>{renameMutation.isPending ? '改名中…' : '确认改名'}</span>
                </button>
                <button
                  type="button"
                  disabled={renameMutation.isPending}
                  onClick={() => setEditingRenameForId(null)}
                  className="min-h-9 rounded-full border border-white/15 bg-white/10 px-3 py-1.5 text-xs font-semibold text-slate-300 hover:bg-white/20 transition-colors cursor-pointer"
                >
                  取消
                </button>
              </div>
            </div>
          ) : null}

          {renameLocalError ? (
            <p role="alert" className="text-[0.7rem] font-semibold text-rose-300 break-all">
              {renameLocalError}
            </p>
          ) : null}
        </div>
      ) : null}

      <div className="mt-3 flex flex-wrap sm:flex-nowrap items-center gap-2">
        <button
          type="button"
          disabled={!hasMagnet}
          aria-expanded={isOpen}
          onClick={handleToggle}
          className={`min-h-[42px] inline-flex flex-[1.35] items-center justify-center gap-1.5 px-3.5 py-2 text-[0.72rem] sm:text-xs font-bold rounded-full whitespace-nowrap transition-all duration-200 cursor-pointer disabled:cursor-not-allowed disabled:opacity-40 tabular-nums ${
            statusMeta?.isComplete
              ? 'border border-emerald-400/45 bg-emerald-600/85 text-white hover:bg-emerald-500'
              : 'primary-button px-3.5 py-2'
          }`}
        >
          <Download size={13} className="shrink-0" />
          <span>{statusMeta ? statusMeta.buttonLabel : '推送迅雷 (D)'}</span>
          {hasMagnet ? (
            isOpen ? (
              <ChevronUp size={13} className="shrink-0 opacity-85" />
            ) : (
              <ChevronDown size={13} className="shrink-0 opacity-85" />
            )
          ) : null}
        </button>

        <button
          type="button"
          disabled={!hasMagnet}
          className="quiet-button inline-flex min-h-10 sm:min-h-11 flex-1 items-center justify-center gap-1.5 px-3 py-2 text-[0.72rem] sm:text-xs font-bold border border-white/20 bg-white/10 text-white hover:bg-white hover:text-slate-900 shadow-none rounded-full whitespace-nowrap disabled:cursor-not-allowed disabled:opacity-40"
          onClick={onCopy}
        >
          <Copy size={13} className="shrink-0" /> 复制磁力 (M)
        </button>

        <button
          type="button"
          disabled={!hasMagnet}
          className="quiet-button inline-flex min-h-10 sm:min-h-11 flex-1 items-center justify-center gap-1.5 px-3 py-2 text-[0.72rem] sm:text-xs font-bold border border-[#5B4EFF]/50 bg-[#5B4EFF]/20 text-indigo-200 hover:bg-[#5B4EFF] hover:text-white shadow-none rounded-full whitespace-nowrap disabled:cursor-not-allowed disabled:opacity-40"
          onClick={onOpen}
        >
          <ExternalLink size={13} className="shrink-0" /> 本机打开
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
            className="quiet-button inline-flex min-h-10 sm:min-h-11 flex-1 items-center justify-center gap-1.5 px-3 py-2 text-[0.72rem] sm:text-xs font-bold border border-white/20 bg-white/10 text-slate-200 hover:bg-white hover:text-slate-900 shadow-none rounded-full whitespace-nowrap"
          >
            <Globe size={13} className="shrink-0" /> 打开源站原帖
          </a>
        ) : null}
      </div>

      {isOpen ? (
        <XunleiPushPanel key={item.id} item={item} onClose={handleClose} />
      ) : null}
    </div>
  )
}
