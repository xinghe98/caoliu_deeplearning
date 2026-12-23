import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  Loader2,
  Pencil,
  RefreshCw,
  RotateCcw,
  X,
} from 'lucide-react'
import { xunleiApi } from '../../api/endpoints'
import { HttpError } from '../../api/client'
import type {
  ContentRead,
  DownloadSummaryRead,
  XunleiPreviewRead,
  XunleiResourceFileRead,
} from '../../api/types'
import { useToast } from '../Toast'

export const VIDEO_EXT_PATTERN =
  /\.(mp4|mkv|avi|mov|wmv|ts|m2ts|mts|tp|trp|flv|f4v|webm|rmvb|rm|m4v|mpg|mpeg|m2v|vob|asf|3gp|3g2|ogv|divx|mxf|iso)$/i

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return '0 B'
  if (bytes < 1024) return `${Math.round(bytes)} B`
  const kb = bytes / 1024
  if (kb < 1024) return `${kb.toFixed(1)} KB`
  const mb = kb / 1024
  if (mb < 1024) return `${mb.toFixed(1)} MB`
  const gb = mb / 1024
  if (gb < 1024) return `${gb.toFixed(1)} GB`
  const tb = gb / 1024
  return `${tb.toFixed(2)} TB`
}

export function clampProgress(progress: number | null | undefined): number {
  if (progress == null || !Number.isFinite(progress)) return 0
  return Math.max(0, Math.min(100, Math.round(progress)))
}

export function sanitizeVideoStem(raw: string): string {
  const cleaned = raw
    .replace(/[\\/:*?"<>|\u0000-\u001f]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .replace(VIDEO_EXT_PATTERN, '')
    .trim()
    .replace(/\.+$/, '')
    .trim()
  return cleaned || '未命名归档'
}

export function resolveFileExt(
  file: Pick<XunleiResourceFileRead, 'name'> & { ext?: string; relative_path?: string },
): string {
  const fromExt = (file.ext || '').replace(/^\.+/, '').trim().toLowerCase()
  if (fromExt) return fromExt
  const candidate = file.name || file.relative_path || ''
  const slashIdx = Math.max(candidate.lastIndexOf('/'), candidate.lastIndexOf('\\'))
  const baseName = slashIdx >= 0 ? candidate.slice(slashIdx + 1) : candidate
  const dotIdx = baseName.lastIndexOf('.')
  if (dotIdx > 0 && dotIdx < baseName.length - 1) {
    return baseName.slice(dotIdx + 1).trim().toLowerCase()
  }
  return ''
}

function formatStemWithExt(stem: string, ext: string): string {
  return ext ? `${stem}.${ext}` : stem
}

function normalizeCustomFileName(rawCustom: string, ext: string): string {
  const cleaned = rawCustom
    .replace(/[\\/:*?"<>|\u0000-\u001f]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/\.+$/, '')
    .trim()
  if (!cleaned) return ''
  if (!ext) return cleaned
  const lowerExt = `.${ext.toLowerCase()}`
  if (cleaned.toLowerCase().endsWith(lowerExt)) {
    return `${cleaned.slice(0, cleaned.length - lowerExt.length).trim()}.${ext}`
  }
  const strippedOtherVideoExt = cleaned.replace(VIDEO_EXT_PATTERN, '').trim()
  return `${strippedOtherVideoExt || cleaned}.${ext}`
}

function createIdempotencyKey() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  return `xunlei-${Date.now()}-${Math.random().toString(36).slice(2, 12)}`
}

type XunleiPushPanelProps = {
  item: ContentRead
  onClose: () => void
}

function XunleiModalShell({
  titleId,
  freeBytes,
  isBusy,
  onClose,
  children,
}: {
  titleId: string
  freeBytes?: number | null
  isBusy: boolean
  onClose: () => void
  children: ReactNode
}) {
  useEffect(() => {
    const prevOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      document.body.style.overflow = prevOverflow
    }
  }, [])

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key !== 'Escape') return
      if (isBusy) return
      const activeEl = document.activeElement as HTMLElement | null
      if (activeEl?.dataset.xunleiSubinput === 'true') {
        return
      }
      event.preventDefault()
      onClose()
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [isBusy, onClose])

  if (typeof document === 'undefined') return null

  return createPortal(
    <div
      data-xunlei-modal="true"
      onClick={() => {
        if (!isBusy) onClose()
      }}
      className="fixed inset-0 z-[60] flex items-end justify-center bg-canvas/80 p-0 animate-in sm:items-center sm:p-4"
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        onClick={(event) => event.stopPropagation()}
        className="flex max-h-[88dvh] w-full flex-col overflow-hidden rounded-t-2xl border border-line-strong bg-surface text-ink shadow-[0_24px_64px_rgba(0,0,0,0.5)] animate-in slide-in-from-bottom-4 sm:max-h-[84dvh] sm:max-w-xl sm:rounded-2xl"
      >
        <div aria-hidden="true" className="mx-auto mt-2 h-1 w-10 shrink-0 rounded-full bg-line-strong sm:hidden" />

        <div className="flex shrink-0 items-center justify-between gap-3 border-b border-line px-4 py-3 sm:px-5">
          <div className="min-w-0">
            <h3 id={titleId} className="truncate text-base font-semibold text-ink">
              推送到迅雷
            </h3>
            {freeBytes != null ? (
              <p className="mt-0.5 truncate font-mono text-[11px] tabular-nums text-subtle">
                NAS 剩余 {formatBytes(freeBytes)}
              </p>
            ) : null}
          </div>

          <button
            type="button"
            aria-label="关闭弹窗"
            disabled={isBusy}
            onClick={onClose}
            className="ui-btn-ghost h-11 w-11 shrink-0 px-0"
          >
            <X size={18} />
          </button>
        </div>

        {children}
      </div>
    </div>,
    document.body,
  )
}

export function XunleiPushPanel({ item, onClose }: XunleiPushPanelProps) {
  const [isBusy, setIsBusy] = useState(false)
  const titleId = `xunlei-modal-title-${item.id}`

  const previewQuery = useQuery({
    queryKey: ['xunlei-preview', item.id],
    queryFn: () => xunleiApi.preview(item.id),
    staleTime: 30_000,
    retry: false,
  })

  if (previewQuery.isLoading) {
    return (
      <XunleiModalShell titleId={titleId} isBusy={false} onClose={onClose}>
        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-4 py-5 sm:px-5" aria-live="polite">
          <div className="flex items-center gap-2 text-xs font-medium text-muted">
            <Loader2 size={15} className="animate-spin text-accent" />
            <span>正在连接 NAS 迅雷解析磁力资源…</span>
          </div>
          <div className="animate-pulse space-y-2.5">
            <div className="h-11 w-full rounded-xl bg-elevated" />
            <div className="h-16 w-full rounded-xl bg-elevated" />
            <div className="h-16 w-4/5 rounded-xl bg-elevated" />
          </div>
        </div>
      </XunleiModalShell>
    )
  }

  if (previewQuery.isError || !previewQuery.data) {
    const errMsg =
      previewQuery.error instanceof HttpError
        ? previewQuery.error.detail
        : '连接 NAS 迅雷预解析失败，请检查设置页迅雷服务状态'
    return (
      <XunleiModalShell titleId={titleId} isBusy={false} onClose={onClose}>
        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-4 py-5 sm:px-5">
          <div
            role="alert"
            className="space-y-1.5 rounded-xl border border-danger/40 bg-danger/10 p-3.5 text-xs text-danger"
          >
            <div className="flex items-center gap-1.5 font-semibold">
              <AlertTriangle size={14} className="shrink-0" />
              <span>无法解析磁力资源</span>
            </div>
            <p className="leading-relaxed break-words">{errMsg}</p>
          </div>
          <div className="flex flex-col gap-2 sm:flex-row">
            <button
              type="button"
              onClick={() => void previewQuery.refetch()}
              className="ui-btn-primary flex-1 px-4 text-xs"
            >
              <RefreshCw size={14} />
              <span>重试解析</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              className="ui-btn-secondary px-4 text-xs"
            >
              关闭
            </button>
          </div>
        </div>
      </XunleiModalShell>
    )
  }

  return (
    <XunleiModalShell
      titleId={titleId}
      freeBytes={previewQuery.data.free_bytes}
      isBusy={isBusy}
      onClose={onClose}
    >
      <XunleiPreviewForm
        key={previewQuery.data.content_id}
        item={item}
        preview={previewQuery.data}
        onBusyChange={setIsBusy}
        onClose={onClose}
      />
    </XunleiModalShell>
  )
}

function XunleiPreviewForm({
  item,
  preview,
  onBusyChange,
  onClose,
}: {
  item: ContentRead
  preview: XunleiPreviewRead
  onBusyChange: (busy: boolean) => void
  onClose: () => void
}) {
  const queryClient = useQueryClient()
  const { push } = useToast()

  const defaultArchiveName =
    preview.suggested_archive_name || item.title_clean || preview.root_name || ''

  const [archiveName, setArchiveName] = useState(defaultArchiveName)
  const [createSubfolder, setCreateSubfolder] = useState(preview.default_create_subfolder)
  const [renameVideos, setRenameVideos] = useState(true)
  const [customFileNames, setCustomFileNames] = useState<Record<number, string>>({})
  const [editingIndexes, setEditingIndexes] = useState<Set<number>>(() => new Set())
  const [selectedIndexes, setSelectedIndexes] = useState<Set<number>>(
    () => new Set(preview.files.filter((file) => file.recommended).map((file) => file.file_index)),
  )
  const [showFiltered, setShowFiltered] = useState(
    () => preview.stats.main_video_count === 0 && preview.files.length > 0,
  )
  const [moreOpen, setMoreOpen] = useState(false)
  const [allowDuplicate, setAllowDuplicate] = useState(false)
  const [submitError, setSubmitError] = useState('')

  const [localDownloadOverride, setLocalDownloadOverride] = useState<DownloadSummaryRead | null>(
    null,
  )
  const [isEditingPostRename, setIsEditingPostRename] = useState(false)
  const [postRenameTitle, setPostRenameTitle] = useState('')
  const [postRenameError, setPostRenameError] = useState('')

  const rawBasePath = preview.default_download_path || '/downloads'
  const normalizedBasePath = rawBasePath.endsWith('/') ? rawBasePath : `${rawBasePath}/`
  const effectiveArchiveName = archiveName.trim() || defaultArchiveName || '未命名归档'
  const cleanStem = useMemo(() => sanitizeVideoStem(effectiveArchiveName), [effectiveArchiveName])

  const activeDownload = localDownloadOverride ?? item.download ?? preview.existing_download
  const existingDownload = preview.existing_download ?? item.download ?? null
  const needsDuplicateConfirm =
    existingDownload != null &&
    existingDownload.phase !== 'error' &&
    existingDownload.phase !== 'missing'

  const recommendedSet = useMemo(
    () => new Set(preview.files.filter((file) => file.recommended).map((file) => file.file_index)),
    [preview.files],
  )

  const largestVideoFile = useMemo(() => {
    const videoPool = preview.files.filter(
      (file) => file.category === 'main_video' || file.category === 'promo_or_small_video',
    )
    const pool = videoPool.length > 0 ? videoPool : preview.files
    if (pool.length === 0) return null
    return pool.reduce((best, cur) => (cur.file_size > best.file_size ? cur : best), pool[0])
  }, [preview.files])

  const visibleFiles = useMemo(
    () => preview.files.filter((file) => file.category === 'main_video' || showFiltered),
    [preview.files, showFiltered],
  )

  const selectedFiles = useMemo(
    () =>
      preview.files
        .filter((file) => selectedIndexes.has(file.file_index))
        .sort((a, b) => a.file_index - b.file_index),
    [preview.files, selectedIndexes],
  )
  const selectedCount = selectedFiles.length
  const selectedBytes = useMemo(
    () => selectedFiles.reduce((sum, file) => sum + file.file_size, 0),
    [selectedFiles],
  )

  const selectedRenameTargets = useMemo(() => {
    const renameCandidates = selectedFiles.filter((file) => file.category !== 'junk')
    const pool = renameCandidates.length > 0 ? renameCandidates : selectedFiles
    const padWidth = Math.max(2, String(pool.length).length)
    const autoMap = new Map<number, string>()
    const finalMap = new Map<number, string>()

    pool.forEach((file, idx) => {
      const ext = resolveFileExt(file)
      const numberedStem =
        pool.length === 1
          ? cleanStem
          : `${cleanStem} - ${String(idx + 1).padStart(padWidth, '0')}`
      const autoName = formatStemWithExt(numberedStem, ext)
      autoMap.set(file.file_index, autoName)

      const rawCustom = customFileNames[file.file_index]?.trim() ?? ''
      const normalizedCustom = rawCustom ? normalizeCustomFileName(rawCustom, ext) : ''
      finalMap.set(file.file_index, normalizedCustom || autoName)
    })

    return { pool, autoMap, finalMap }
  }, [cleanStem, customFileNames, selectedFiles])

  const isRecommendedPreset =
    recommendedSet.size > 0 &&
    selectedIndexes.size === recommendedSet.size &&
    Array.from(recommendedSet).every((idx) => selectedIndexes.has(idx))

  const toggleFile = (fileIndex: number) => {
    setSelectedIndexes((prev) => {
      const next = new Set(prev)
      if (next.has(fileIndex)) next.delete(fileIndex)
      else next.add(fileIndex)
      return next
    })
  }

  const openCustomEditor = (fileIndex: number) => {
    setEditingIndexes((prev) => {
      const next = new Set(prev)
      next.add(fileIndex)
      return next
    })
  }

  const closeCustomEditor = (fileIndex: number) => {
    setEditingIndexes((prev) => {
      const next = new Set(prev)
      next.delete(fileIndex)
      return next
    })
  }

  const resetCustomFileName = (fileIndex: number) => {
    setCustomFileNames((prev) => {
      const next = { ...prev }
      delete next[fileIndex]
      return next
    })
    closeCustomEditor(fileIndex)
  }

  const selectRecommended = () => {
    setSelectedIndexes(new Set(recommendedSet))
  }

  const selectLargestSingle = () => {
    if (!largestVideoFile) return
    setSelectedIndexes(new Set([largestVideoFile.file_index]))
    if (largestVideoFile.category !== 'main_video') {
      setShowFiltered(true)
    }
  }

  const renameMutation = useMutation({
    mutationFn: (targetArchiveName: string) =>
      xunleiApi.rename(item.id, {
        archive_name: (
          targetArchiveName.trim() ||
          archiveName.trim() ||
          item.title_clean ||
          activeDownload?.archive_name ||
          ''
        ).slice(0, 180),
      }),
    onSuccess: (res) => {
      setPostRenameError('')
      setIsEditingPostRename(false)
      setLocalDownloadOverride(res.download)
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
      setPostRenameError(msg)
      push({ message: msg })
    },
  })

  const downloadMutation = useMutation({
    mutationFn: async () => {
      const cleanArchive = archiveName.trim() || defaultArchiveName
      let customPayload: Record<number, string> | null = null
      if (renameVideos && preview.resolved) {
        const built: Record<number, string> = {}
        for (const file of selectedRenameTargets.pool) {
          const rawCustom = customFileNames[file.file_index]?.trim() ?? ''
          if (!rawCustom) continue
          const ext = resolveFileExt(file)
          const normalized = normalizeCustomFileName(rawCustom, ext)
          if (normalized) {
            built[file.file_index] = normalized
          }
        }
        if (Object.keys(built).length > 0) {
          customPayload = built
        }
      }

      return xunleiApi.download(
        item.id,
        {
          archive_name: cleanArchive,
          create_subfolder: createSubfolder,
          selected_file_indexes: preview.resolved
            ? Array.from(selectedIndexes).sort((a, b) => a - b)
            : null,
          rename_videos: renameVideos,
          custom_file_names: customPayload,
          ...(existingDownload != null
            ? { allow_duplicate: needsDuplicateConfirm ? allowDuplicate : true }
            : {}),
        },
        createIdempotencyKey(),
      )
    },
    onSuccess: (result) => {
      setSubmitError('')
      queryClient.setQueryData<ContentRead>(['content', item.id], result.content)
      queryClient.setQueriesData<ContentRead[]>(
        { queryKey: ['feed'] },
        (cached) => cached?.map((entry) => (entry.id === item.id ? result.content : entry)),
      )
      void queryClient.invalidateQueries({ queryKey: ['contents'] })
      void queryClient.invalidateQueries({ queryKey: ['content', item.id] })
      void queryClient.invalidateQueries({ queryKey: ['xunlei-status'] })
      void queryClient.invalidateQueries({ queryKey: ['xunlei-preview', item.id] })

      const finalName = result.download.archive_name || archiveName.trim() || item.title_clean
      push({
        message: result.deduplicated
          ? `已关联既有 NAS 迅雷任务：${finalName}`
          : `已推送至 NAS 迅雷：${finalName}`,
      })
      onClose()
    },
    onError: (err) => {
      setSubmitError(err instanceof HttpError ? err.detail : '推送至 NAS 迅雷失败，请重试')
    },
  })

  const busy = downloadMutation.isPending || renameMutation.isPending
  useEffect(() => {
    onBusyChange(busy)
  }, [busy, onBusyChange])

  const filteredOutCount = preview.stats.junk_count + preview.stats.promo_video_count
  const canSubmit =
    !downloadMutation.isPending &&
    Boolean(archiveName.trim()) &&
    (!preview.resolved || selectedCount > 0) &&
    (!needsDuplicateConfirm || allowDuplicate)

  const renamedFiles = activeDownload?.renamed_files ?? []
  const isRenamed = activeDownload?.rename_status === 'renamed' && renamedFiles.length > 0
  const moreSummary = `${renameVideos ? '自动改名' : '原文件名'} · ${
    createSubfolder ? '独立文件夹' : '默认目录'
  }`

  const startPostRenameEdit = () => {
    setPostRenameError('')
    setPostRenameTitle(
      (archiveName.trim() || item.title_clean || activeDownload?.archive_name || '').slice(0, 180),
    )
    setIsEditingPostRename(true)
  }

  return (
    <>
      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-4 py-4 sm:px-5 sm:py-5">
        {activeDownload?.phase === 'complete' ? (
          <div className="space-y-2.5 rounded-xl border border-jade/35 bg-jade/10 p-3.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex min-w-0 flex-1 items-center gap-1.5">
                <CheckCircle2 size={14} className="shrink-0 text-jade" />
                <span className="shrink-0 font-semibold text-jade">已下载完成</span>
                {isRenamed ? (
                  <span className="min-w-0 truncate font-mono text-[11px] text-muted" title={renamedFiles[0].new_name}>
                    · {renamedFiles[0].new_name}
                    {renamedFiles.length > 1 ? ` 等${renamedFiles.length}个` : ''}
                  </span>
                ) : activeDownload.rename_status === 'failed' ? (
                  <span className="text-[11px] font-medium text-danger">· 改名未成功</span>
                ) : null}
              </div>

              {!isEditingPostRename ? (
                <div className="flex flex-wrap items-center gap-2">
                  {!isRenamed ? (
                    <button
                      type="button"
                      disabled={renameMutation.isPending}
                      onClick={() =>
                        renameMutation.mutate(
                          archiveName.trim() ||
                            item.title_clean ||
                            activeDownload.archive_name ||
                            '',
                        )
                      }
                      className="ui-btn-secondary px-3 text-xs"
                    >
                      <RefreshCw
                        size={12}
                        className={renameMutation.isPending ? 'animate-spin' : ''}
                      />
                      <span>{renameMutation.isPending ? '改名中…' : '按标题重命名视频'}</span>
                    </button>
                  ) : null}

                  <button
                    type="button"
                    disabled={renameMutation.isPending}
                    onClick={startPostRenameEdit}
                    className="ui-btn-secondary px-3 text-xs"
                  >
                    <Pencil size={11} />
                    <span>改名</span>
                  </button>
                </div>
              ) : null}
            </div>

            {isEditingPostRename ? (
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
                <input
                  type="text"
                  data-xunlei-subinput="true"
                  maxLength={180}
                  value={postRenameTitle}
                  onChange={(event) => setPostRenameTitle(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' && postRenameTitle.trim()) {
                      event.preventDefault()
                      renameMutation.mutate(postRenameTitle)
                    } else if (event.key === 'Escape') {
                      event.preventDefault()
                      event.stopPropagation()
                      setIsEditingPostRename(false)
                    }
                  }}
                  placeholder="输入新的视频文件名标题（自动保留原后缀）"
                  className="ui-input min-w-0 flex-1"
                />
                <div className="flex shrink-0 items-center gap-2">
                  <button
                    type="button"
                    disabled={renameMutation.isPending || !postRenameTitle.trim()}
                    onClick={() => renameMutation.mutate(postRenameTitle)}
                    className="ui-btn-primary flex-1 px-3 text-xs sm:flex-none"
                  >
                    <Check size={13} />
                    <span>{renameMutation.isPending ? '改名中…' : '确认'}</span>
                  </button>
                  <button
                    type="button"
                    disabled={renameMutation.isPending}
                    onClick={() => setIsEditingPostRename(false)}
                    className="ui-btn-secondary flex-1 px-3 text-xs sm:flex-none"
                  >
                    取消
                  </button>
                </div>
              </div>
            ) : null}

            {postRenameError ? (
              <p role="alert" className="text-xs font-medium break-words text-danger">
                {postRenameError}
              </p>
            ) : null}
          </div>
        ) : activeDownload?.phase === 'error' && activeDownload.error_message ? (
          <div className="rounded-xl border border-danger/40 bg-danger/10 px-3.5 py-2.5 text-xs leading-relaxed break-words text-danger">
            上次下载异常：{activeDownload.error_message}
          </div>
        ) : null}

        <div className="space-y-1.5">
          <label htmlFor={`archive-name-${item.id}`} className="block text-xs font-medium text-muted">
            保存名称
          </label>
          <div className="relative flex items-center">
            <input
              id={`archive-name-${item.id}`}
              type="text"
              maxLength={180}
              value={archiveName}
              onChange={(event) => setArchiveName(event.target.value)}
              placeholder="输入归档与视频标题名称"
              className="ui-input pr-10"
            />
            {archiveName !== defaultArchiveName ? (
              <button
                type="button"
                title="恢复默认标题"
                aria-label="恢复默认标题"
                onClick={() => setArchiveName(defaultArchiveName)}
                className="absolute right-1.5 grid h-9 w-9 place-items-center rounded-lg text-subtle transition-colors hover:bg-elevated hover:text-ink cursor-pointer"
              >
                <RotateCcw size={14} />
              </button>
            ) : null}
          </div>
        </div>

        {preview.resolved ? (
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 text-xs">
              <span className="min-w-0 font-medium tabular-nums text-ink">
                已选 {selectedCount} 个文件 · {formatBytes(selectedBytes)}
              </span>

              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                {preview.stats.main_video_count > 1 && largestVideoFile ? (
                  <button
                    type="button"
                    onClick={() =>
                      isRecommendedPreset ? selectLargestSingle() : selectRecommended()
                    }
                    className="inline-flex min-h-9 items-center font-medium text-accent transition-colors hover:text-accent-hover cursor-pointer"
                  >
                    {isRecommendedPreset ? '仅最大文件' : '全选主视频'}
                  </button>
                ) : null}

                {filteredOutCount > 0 ? (
                  <button
                    type="button"
                    onClick={() => setShowFiltered((prev) => !prev)}
                    className={`inline-flex min-h-9 items-center tabular-nums transition-colors cursor-pointer ${
                      showFiltered
                        ? 'font-medium text-accent'
                        : 'text-muted hover:text-ink'
                    }`}
                  >
                    {showFiltered
                      ? `收起已过滤 (${filteredOutCount})`
                      : `显示已过滤 (${filteredOutCount})`}
                  </button>
                ) : null}
              </div>
            </div>

            {visibleFiles.length > 0 ? (
              <div className="max-h-56 divide-y divide-line overflow-y-auto rounded-xl border border-line bg-canvas sm:max-h-64">
                {visibleFiles.map((file) => {
                  const checked = selectedIndexes.has(file.file_index)
                  return (
                    <label
                      key={file.file_index}
                      className={`flex cursor-pointer items-start gap-3 px-3.5 py-3 transition-colors select-none ${
                        checked ? 'bg-accent/10' : 'hover:bg-surface'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleFile(file.file_index)}
                        className="mt-0.5 h-4 w-4 shrink-0 cursor-pointer rounded"
                      />

                      <div className="min-w-0 flex-1 space-y-1">
                        <span className="line-clamp-2 block text-xs leading-snug font-medium break-all text-ink sm:text-sm">
                          {file.name}
                        </span>
                        <div className="flex flex-wrap items-center gap-2 text-[11px]">
                          <span className="font-mono font-medium tabular-nums text-subtle">
                            {formatBytes(file.file_size)}
                          </span>
                          {file.category === 'promo_or_small_video' ? (
                            <span className="rounded bg-warn/15 px-1.5 py-0.5 text-[10px] font-medium text-warn">
                              小片段
                            </span>
                          ) : file.category === 'junk' ? (
                            <span className="rounded bg-elevated px-1.5 py-0.5 text-[10px] font-medium text-muted">
                              杂项
                            </span>
                          ) : null}
                        </div>
                      </div>
                    </label>
                  )
                })}
              </div>
            ) : (
              <div className="rounded-xl border border-line bg-canvas px-3.5 py-3 text-xs leading-relaxed text-muted">
                未匹配到默认主视频，可点击右上角显示已过滤文件手动勾选。
              </div>
            )}
          </div>
        ) : (
          <div className="flex items-start gap-2 rounded-xl border border-warn/35 bg-warn/10 px-3.5 py-3 text-xs text-warn">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            <span className="leading-relaxed">
              暂未命中磁力元数据缓存，将直接推送整条磁力至迅雷后台寻源下载。
            </span>
          </div>
        )}

        <div className="space-y-2">
          <button
            type="button"
            aria-expanded={moreOpen}
            onClick={() => setMoreOpen((prev) => !prev)}
            className="flex min-h-11 w-full items-center justify-between gap-3 rounded-xl border border-line bg-canvas px-3.5 text-xs font-medium text-ink transition-colors hover:bg-elevated cursor-pointer"
          >
            <span className="shrink-0">更多设置</span>
            <span className="flex min-w-0 items-center gap-1.5 font-normal text-subtle">
              <span className="truncate">{moreSummary}</span>
              {moreOpen ? (
                <ChevronUp size={14} className="shrink-0" />
              ) : (
                <ChevronDown size={14} className="shrink-0" />
              )}
            </span>
          </button>

          {moreOpen ? (
            <div className="space-y-3 rounded-xl border border-line bg-canvas p-3.5 text-xs">
              <label className="flex min-h-9 cursor-pointer items-center gap-2.5 font-medium text-ink select-none">
                <input
                  type="checkbox"
                  checked={renameVideos}
                  onChange={(event) => setRenameVideos(event.target.checked)}
                  className="h-4 w-4 shrink-0 cursor-pointer rounded"
                />
                <span>下载后自动重命名视频</span>
              </label>

              <label className="flex min-h-9 cursor-pointer items-center gap-2.5 font-medium text-ink select-none">
                <input
                  type="checkbox"
                  checked={createSubfolder}
                  onChange={(event) => setCreateSubfolder(event.target.checked)}
                  className="h-4 w-4 shrink-0 cursor-pointer rounded"
                />
                <span>新建同名归档文件夹</span>
              </label>

              <p className="font-mono text-[11px] leading-relaxed break-all text-subtle">
                路径：{normalizedBasePath}
                {createSubfolder ? `${effectiveArchiveName}/` : ''}
              </p>

              {renameVideos && preview.resolved && selectedRenameTargets.pool.length > 0 ? (
                <div className="space-y-2 border-t border-line pt-3">
                  <p className="text-[11px] font-medium text-subtle">单集文件名微调</p>
                  {selectedRenameTargets.pool.map((file) => {
                    const computedTarget =
                      selectedRenameTargets.finalMap.get(file.file_index) ?? ''
                    const autoTarget = selectedRenameTargets.autoMap.get(file.file_index) ?? ''
                    const isEditingCustom = editingIndexes.has(file.file_index)
                    const hasCustomValue = Boolean(customFileNames[file.file_index]?.trim())

                    return isEditingCustom ? (
                      <div key={file.file_index} className="flex flex-col gap-2 sm:flex-row sm:items-center">
                        <input
                          type="text"
                          data-xunlei-subinput="true"
                          maxLength={180}
                          value={customFileNames[file.file_index] ?? ''}
                          onChange={(event) =>
                            setCustomFileNames((prev) => ({
                              ...prev,
                              [file.file_index]: event.target.value,
                            }))
                          }
                          onKeyDown={(event) => {
                            if (event.key === 'Enter') {
                              event.preventDefault()
                              closeCustomEditor(file.file_index)
                            } else if (event.key === 'Escape') {
                              event.preventDefault()
                              event.stopPropagation()
                              closeCustomEditor(file.file_index)
                            }
                          }}
                          placeholder={autoTarget}
                          aria-label={`自定义 ${file.name} 的目标文件名`}
                          className="ui-input min-w-0 flex-1"
                        />
                        <div className="flex shrink-0 items-center gap-2">
                          <button
                            type="button"
                            onClick={() => closeCustomEditor(file.file_index)}
                            className="ui-btn-primary flex-1 px-3 text-xs sm:flex-none"
                          >
                            <Check size={12} />
                            <span>确定</span>
                          </button>
                          {hasCustomValue ? (
                            <button
                              type="button"
                              onClick={() => resetCustomFileName(file.file_index)}
                              className="ui-btn-secondary flex-1 px-3 text-xs sm:flex-none"
                            >
                              恢复
                            </button>
                          ) : null}
                        </div>
                      </div>
                    ) : (
                      <div
                        key={file.file_index}
                        className="flex items-center justify-between gap-2 py-0.5 text-xs"
                      >
                        <code
                          className="min-w-0 flex-1 truncate font-mono text-muted"
                          title={computedTarget}
                        >
                          {computedTarget}
                        </code>
                        <div className="flex shrink-0 items-center gap-3">
                          <button
                            type="button"
                            onClick={() => openCustomEditor(file.file_index)}
                            className="inline-flex min-h-9 items-center gap-1 font-medium text-accent hover:text-accent-hover cursor-pointer"
                          >
                            <Pencil size={11} />
                            <span>微调</span>
                          </button>
                          {hasCustomValue ? (
                            <button
                              type="button"
                              onClick={() => resetCustomFileName(file.file_index)}
                              className="inline-flex min-h-9 items-center text-subtle hover:text-ink cursor-pointer"
                            >
                              恢复
                            </button>
                          ) : null}
                        </div>
                      </div>
                    )
                  })}
                </div>
              ) : null}
            </div>
          ) : null}
        </div>

        {needsDuplicateConfirm ? (
          <label className="flex cursor-pointer items-center gap-2.5 rounded-xl border border-warn/35 bg-warn/10 px-3.5 py-3 text-xs font-medium text-warn select-none">
            <input
              type="checkbox"
              checked={allowDuplicate}
              onChange={(event) => setAllowDuplicate(event.target.checked)}
              className="h-4 w-4 shrink-0 cursor-pointer rounded"
            />
            <span className="leading-snug">已有下载记录，仍重新推送</span>
          </label>
        ) : null}

        {submitError ? (
          <p
            role="alert"
            className="rounded-xl border border-danger/40 bg-danger/10 px-3.5 py-2.5 text-xs font-medium break-words text-danger"
          >
            {submitError}
          </p>
        ) : null}
      </div>

      <div className="shrink-0 border-t border-line bg-surface px-4 py-3 pb-[max(0.75rem,env(safe-area-inset-bottom,0px))] sm:px-5 sm:py-4">
        <button
          type="button"
          disabled={!canSubmit}
          onClick={() => downloadMutation.mutate()}
          className="ui-btn-primary w-full px-5 text-sm font-semibold tabular-nums"
        >
          <Download size={16} className="shrink-0" />
          <span>
            {downloadMutation.isPending
              ? '推送中…'
              : preview.resolved
                ? `确认推送 (${formatBytes(selectedBytes)})`
                : '确认推送磁力'}
          </span>
        </button>
      </div>
    </>
  )
}
