import { useMemo, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  FileText,
  FileVideo,
  Folder,
  HardDrive,
  Pencil,
  RefreshCw,
  RotateCcw,
} from 'lucide-react'
import { xunleiApi } from '../../api/endpoints'
import { HttpError } from '../../api/client'
import type {
  ContentRead,
  XunleiFileCategory,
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

function categoryMeta(category: XunleiFileCategory): { label: string; className: string } {
  if (category === 'main_video') {
    return {
      label: '主视频',
      className: 'bg-[#5B4EFF]/25 text-indigo-200 border-[#5B4EFF]/45',
    }
  }
  if (category === 'promo_or_small_video') {
    return {
      label: '小片段',
      className: 'bg-amber-500/20 text-amber-200 border-amber-400/35',
    }
  }
  return {
    label: '杂项',
    className: 'bg-slate-500/25 text-slate-300 border-slate-400/30',
  }
}

function parentSubdir(file: XunleiResourceFileRead): string {
  const rel = file.relative_path || ''
  const slashIdx = Math.max(rel.lastIndexOf('/'), rel.lastIndexOf('\\'))
  if (slashIdx <= 0) return ''
  return rel.slice(0, slashIdx)
}

type XunleiPushPanelProps = {
  item: ContentRead
  onClose: () => void
}

export function XunleiPushPanel({ item, onClose }: XunleiPushPanelProps) {
  const previewQuery = useQuery({
    queryKey: ['xunlei-preview', item.id],
    queryFn: () => xunleiApi.preview(item.id),
    staleTime: 30_000,
    retry: false,
  })

  if (previewQuery.isLoading) {
    return (
      <div
        className="mt-4 rounded-2xl border border-white/12 bg-white/[0.04] p-3.5 sm:p-4 space-y-3"
        aria-live="polite"
      >
        <div className="flex items-center justify-between gap-2">
          <p className="text-xs font-bold text-indigo-200">
            正在连接 NAS 迅雷解析磁力文件结构…
          </p>
          <button
            type="button"
            onClick={onClose}
            className="min-h-8 rounded-full border border-white/15 bg-white/10 px-3 py-1 text-[0.7rem] font-bold text-slate-200 hover:bg-white/20 transition-colors cursor-pointer"
          >
            收起
          </button>
        </div>
        <div className="animate-pulse space-y-2.5">
          <div className="h-10 w-full rounded-xl bg-white/10" />
          <div className="h-11 w-full rounded-xl bg-white/12" />
          <div className="h-11 w-4/5 rounded-xl bg-white/10" />
        </div>
      </div>
    )
  }

  if (previewQuery.isError || !previewQuery.data) {
    const errMsg =
      previewQuery.error instanceof HttpError
        ? previewQuery.error.detail
        : '连接 NAS 迅雷预解析失败，请检查设置页迅雷服务状态'
    return (
      <div
        role="alert"
        className="mt-4 rounded-2xl border border-rose-400/35 bg-rose-500/15 p-3.5 sm:p-4 space-y-3"
      >
        <div className="flex items-start gap-2.5 text-xs font-bold text-rose-200">
          <AlertTriangle size={15} className="mt-0.5 shrink-0 text-rose-300" />
          <div className="space-y-1">
            <p>无法预解析磁力资源</p>
            <p className="font-medium text-rose-200/85 leading-relaxed">{errMsg}</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void previewQuery.refetch()}
            className="min-h-9 inline-flex items-center gap-1.5 rounded-full border border-white/20 bg-white/15 px-3.5 py-1.5 text-xs font-bold text-white hover:bg-white hover:text-slate-900 transition-colors cursor-pointer"
          >
            <RefreshCw size={13} /> 重试解析
          </button>
          <button
            type="button"
            onClick={onClose}
            className="min-h-9 rounded-full border border-white/15 bg-transparent px-3.5 py-1.5 text-xs font-bold text-slate-300 hover:bg-white/10 transition-colors cursor-pointer"
          >
            收起
          </button>
        </div>
      </div>
    )
  }

  return <XunleiPreviewForm key={previewQuery.data.content_id} item={item} preview={previewQuery.data} onClose={onClose} />
}

function XunleiPreviewForm({
  item,
  preview,
  onClose,
}: {
  item: ContentRead
  preview: XunleiPreviewRead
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
  const [showPromo, setShowPromo] = useState(false)
  const [showJunk, setShowJunk] = useState(false)
  const [allowDuplicate, setAllowDuplicate] = useState(false)
  const [submitError, setSubmitError] = useState('')

  const rawBasePath = preview.default_download_path || '/downloads'
  const normalizedBasePath = rawBasePath.endsWith('/') ? rawBasePath : `${rawBasePath}/`
  const effectiveArchiveName = archiveName.trim() || defaultArchiveName || '未命名归档'
  const cleanStem = useMemo(() => sanitizeVideoStem(effectiveArchiveName), [effectiveArchiveName])

  const existingDownload = preview.existing_download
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

  const allVideoIndexes = useMemo(
    () =>
      preview.files
        .filter((file) => file.category === 'main_video' || file.category === 'promo_or_small_video')
        .map((file) => file.file_index),
    [preview.files],
  )

  const visibleFiles = useMemo(
    () =>
      preview.files.filter(
        (file) =>
          file.category === 'main_video' ||
          (showPromo && file.category === 'promo_or_small_video') ||
          (showJunk && file.category === 'junk'),
      ),
    [preview.files, showJunk, showPromo],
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

  // 计算已选视频文件的自动目标名与最终目标名（含用户单集微调）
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

  const isLargestSinglePreset =
    largestVideoFile != null &&
    selectedIndexes.size === 1 &&
    selectedIndexes.has(largestVideoFile.file_index)

  const isAllVideosPreset =
    allVideoIndexes.length > 0 &&
    selectedIndexes.size === allVideoIndexes.length &&
    allVideoIndexes.every((idx) => selectedIndexes.has(idx))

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
    if (largestVideoFile.category === 'promo_or_small_video') setShowPromo(true)
    if (largestVideoFile.category === 'junk') setShowJunk(true)
  }

  const selectAllVideos = () => {
    setSelectedIndexes(new Set(allVideoIndexes))
    if (preview.stats.promo_video_count > 0) setShowPromo(true)
  }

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

  const filteredOutCount = preview.stats.junk_count + preview.stats.promo_video_count
  const canSubmit =
    !downloadMutation.isPending &&
    Boolean(archiveName.trim()) &&
    (!preview.resolved || selectedCount > 0) &&
    (!needsDuplicateConfirm || allowDuplicate)

  const singleRenameFile =
    selectedRenameTargets.pool.length === 1 ? selectedRenameTargets.pool[0] : null
  const singleTargetName = singleRenameFile
    ? selectedRenameTargets.finalMap.get(singleRenameFile.file_index) ?? ''
    : ''

  return (
    <div className="mt-4 space-y-4 rounded-2xl border border-white/12 bg-white/[0.05] p-3.5 sm:p-4.5">
      {/* 区域 A · 归档命名对齐 */}
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-bold text-slate-200">
            <Folder size={14} className="text-[#7C6CF7]" />
            <span>归档名称与视频文件名对齐</span>
          </div>
          {preview.free_bytes != null ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/30 bg-emerald-500/15 px-2.5 py-0.5 text-[0.68rem] font-bold text-emerald-300 tabular-nums">
              <HardDrive size={11} />
              NAS 剩余 {formatBytes(preview.free_bytes)}
            </span>
          ) : null}
        </div>

        <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
          <label className="sr-only" htmlFor={`archive-name-${item.id}`}>
            归档名称
          </label>
          <input
            id={`archive-name-${item.id}`}
            type="text"
            maxLength={180}
            value={archiveName}
            onChange={(event) => setArchiveName(event.target.value)}
            placeholder="输入归档文件夹及视频标题名称"
            className="min-h-10 flex-1 rounded-xl border border-white/20 bg-black/45 px-3.5 py-2 text-xs sm:text-sm font-semibold text-white placeholder:text-slate-500 outline-none transition-colors focus:border-[#7C6CF7] focus:bg-black/65"
          />
          <button
            type="button"
            disabled={archiveName === defaultArchiveName}
            onClick={() => setArchiveName(defaultArchiveName)}
            className="min-h-10 shrink-0 inline-flex items-center justify-center gap-1.5 rounded-xl border border-white/15 bg-white/10 px-3 py-2 text-[0.72rem] font-bold text-slate-200 hover:bg-white/20 disabled:cursor-not-allowed disabled:opacity-40 transition-colors cursor-pointer"
          >
            <RotateCcw size={12} /> 恢复默认标题
          </button>
        </div>

        {preview.root_name && preview.root_name !== defaultArchiveName ? (
          <p className="text-[0.68rem] text-slate-400 break-all">
            原种子标识：<span className="font-mono text-slate-300">{preview.root_name}</span>
          </p>
        ) : null}

        <div className="space-y-2 pt-0.5">
          <label className="flex items-start sm:items-center gap-2.5 text-xs font-semibold text-slate-200 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={renameVideos}
              onChange={(event) => setRenameVideos(event.target.checked)}
              className="mt-0.5 sm:mt-0 h-4 w-4 shrink-0 rounded accent-[#5B4EFF] cursor-pointer"
            />
            <span>
              下载完成后自动重命名视频文件（保留 .mp4 / .mkv / .avi / .ts 等原格式后缀，适配按文件名识别的播放器）
            </span>
          </label>

          <label className="flex items-start sm:items-center gap-2.5 text-xs font-semibold text-slate-200 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={createSubfolder}
              onChange={(event) => setCreateSubfolder(event.target.checked)}
              className="mt-0.5 sm:mt-0 h-4 w-4 shrink-0 rounded accent-[#5B4EFF] cursor-pointer"
            />
            <span>在迅雷下载目录新建同名文件夹归档</span>
          </label>
        </div>

        <div className="rounded-xl border border-white/10 bg-black/35 px-3 py-2.5 space-y-1.5 text-[0.68rem] sm:text-[0.72rem] text-slate-300 break-all leading-relaxed">
          <p>
            {createSubfolder ? (
              <>
                落盘路径预览：
                <code className="font-mono text-indigo-200 font-semibold">
                  {normalizedBasePath}
                  {effectiveArchiveName}/
                </code>
              </>
            ) : (
              <>
                直接存入默认目录{' '}
                <code className="font-mono text-indigo-200 font-semibold">{normalizedBasePath}</code>
                ，并将迅雷任务命名为「{effectiveArchiveName}」
              </>
            )}
          </p>

          {renameVideos ? (
            preview.resolved ? (
              singleRenameFile ? (
                <p className="text-emerald-300 font-semibold">
                  播放器显示文件名：
                  <code className="font-mono text-emerald-200 font-bold">{singleTargetName}</code>
                  <span className="ml-1.5 text-slate-400 font-normal">
                    （原文件：{singleRenameFile.name}）
                  </span>
                </p>
              ) : selectedRenameTargets.pool.length >= 2 ? (
                <p className="text-emerald-300 font-semibold tabular-nums">
                  播放器显示文件名：
                  <code className="font-mono text-emerald-200 font-bold">
                    {selectedRenameTargets.finalMap.get(selectedRenameTargets.pool[0].file_index)}
                  </code>
                  {'、'}
                  <code className="font-mono text-emerald-200 font-bold">
                    {selectedRenameTargets.finalMap.get(selectedRenameTargets.pool[1].file_index)}
                  </code>
                  {selectedRenameTargets.pool.length > 2
                    ? ` 等共 ${selectedRenameTargets.pool.length} 个视频（可在下方列表逐集微调）`
                    : '（可在下方列表逐集微调）'}
                </p>
              ) : null
            ) : (
              <p className="text-emerald-300 font-semibold">
                下载完成后将自动把包内视频重命名为「
                <code className="font-mono text-emerald-200 font-bold">{cleanStem}</code>
                」（自动保留原视频格式后缀，多视频追加序号）
              </p>
            )
          ) : null}
        </div>
      </div>

      {/* 区域 B · 文件解析列表 或 冷门磁力兜底 */}
      {preview.resolved ? (
        <div className="space-y-3 border-t border-white/10 pt-3.5">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[0.72rem] text-slate-300 font-semibold">
              <span className="tabular-nums">
                共识别 <strong className="text-white">{preview.stats.main_video_count}</strong> 个主视频，已自动剔除{' '}
                <strong className="text-amber-300">{filteredOutCount}</strong> 个杂项与疑似广告片段
              </span>
              <span className="text-[0.68rem] text-slate-400 tabular-nums">
                种子总计 {formatBytes(preview.stats.total_bytes)}
              </span>
            </div>

            {preview.stats.main_video_count > 1 ? (
              <div className="flex items-center gap-2 rounded-xl border border-amber-400/35 bg-amber-500/15 px-3 py-2 text-xs font-bold text-amber-200">
                <AlertTriangle size={14} className="shrink-0 text-amber-300" />
                <span>包内含多个视频文件，请确认要下载的剧集或版本</span>
              </div>
            ) : null}
          </div>

          {/* 快捷选择胶囊按钮组 */}
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={selectRecommended}
              className={`min-h-9 rounded-full border px-3 py-1 text-[0.7rem] sm:text-xs font-bold tabular-nums transition-colors cursor-pointer ${
                isRecommendedPreset
                  ? 'border-[#7C6CF7] bg-[#5B4EFF] text-white'
                  : 'border-white/15 bg-white/10 text-slate-200 hover:bg-white/20'
              }`}
            >
              推荐主视频 ({preview.stats.main_video_count})
            </button>

            <button
              type="button"
              onClick={selectLargestSingle}
              disabled={!largestVideoFile}
              className={`min-h-9 rounded-full border px-3 py-1 text-[0.7rem] sm:text-xs font-bold transition-colors cursor-pointer disabled:cursor-not-allowed disabled:opacity-40 ${
                isLargestSinglePreset
                  ? 'border-[#7C6CF7] bg-[#5B4EFF] text-white'
                  : 'border-white/15 bg-white/10 text-slate-200 hover:bg-white/20'
              }`}
            >
              仅最大单文件
            </button>

            <button
              type="button"
              onClick={selectAllVideos}
              disabled={allVideoIndexes.length === 0}
              className={`min-h-9 rounded-full border px-3 py-1 text-[0.7rem] sm:text-xs font-bold tabular-nums transition-colors cursor-pointer disabled:cursor-not-allowed disabled:opacity-40 ${
                isAllVideosPreset
                  ? 'border-[#7C6CF7] bg-[#5B4EFF] text-white'
                  : 'border-white/15 bg-white/10 text-slate-200 hover:bg-white/20'
              }`}
            >
              全部视频 ({preview.stats.main_video_count + preview.stats.promo_video_count})
            </button>

            {preview.stats.promo_video_count > 0 ? (
              <button
                type="button"
                onClick={() => setShowPromo((prev) => !prev)}
                className={`min-h-9 inline-flex items-center gap-1 rounded-full border px-3 py-1 text-[0.7rem] sm:text-xs font-semibold tabular-nums transition-colors cursor-pointer ${
                  showPromo
                    ? 'border-amber-400/50 bg-amber-500/20 text-amber-200'
                    : 'border-white/12 bg-black/30 text-slate-300 hover:bg-white/10'
                }`}
              >
                <span>显示小片段/疑似广告 ({preview.stats.promo_video_count})</span>
                {showPromo ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
              </button>
            ) : null}

            {preview.stats.junk_count > 0 ? (
              <button
                type="button"
                onClick={() => setShowJunk((prev) => !prev)}
                className={`min-h-9 inline-flex items-center gap-1 rounded-full border px-3 py-1 text-[0.7rem] sm:text-xs font-semibold tabular-nums transition-colors cursor-pointer ${
                  showJunk
                    ? 'border-slate-300/50 bg-white/15 text-white'
                    : 'border-white/12 bg-black/30 text-slate-400 hover:bg-white/10'
                }`}
              >
                <span>显示无用杂项文件 ({preview.stats.junk_count})</span>
                {showJunk ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
              </button>
            ) : null}
          </div>

          {/* 文件列表 */}
          {visibleFiles.length > 0 ? (
            <div className="max-h-64 overflow-y-auto rounded-xl border border-white/10 bg-black/40 divide-y divide-white/8">
              {visibleFiles.map((file) => {
                const checked = selectedIndexes.has(file.file_index)
                const cat = categoryMeta(file.category)
                const subDir = parentSubdir(file)
                const checkboxId = `xunlei-file-${item.id}-${file.file_index}`
                const computedTarget = selectedRenameTargets.finalMap.get(file.file_index)
                const autoTarget = selectedRenameTargets.autoMap.get(file.file_index) ?? ''
                const isEditingCustom = editingIndexes.has(file.file_index)
                const hasCustomValue = Boolean(customFileNames[file.file_index]?.trim())

                return (
                  <div
                    key={file.file_index}
                    className={`flex items-start gap-2.5 px-3 py-2.5 text-xs transition-colors ${
                      checked ? 'bg-[#5B4EFF]/15 hover:bg-[#5B4EFF]/22' : 'hover:bg-white/[0.05]'
                    }`}
                  >
                    <input
                      id={checkboxId}
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleFile(file.file_index)}
                      className="mt-0.5 h-4 w-4 shrink-0 rounded accent-[#5B4EFF] cursor-pointer"
                    />
                    <div className="min-w-0 flex-1 space-y-1">
                      <label
                        htmlFor={checkboxId}
                        className="flex items-center gap-1.5 cursor-pointer select-none"
                      >
                        {file.category === 'junk' ? (
                          <FileText size={13} className="shrink-0 text-slate-400" />
                        ) : (
                          <FileVideo
                            size={13}
                            className={`shrink-0 ${
                              file.category === 'main_video' ? 'text-indigo-300' : 'text-amber-300'
                            }`}
                          />
                        )}
                        <span className="break-all font-semibold text-slate-100 leading-snug">
                          {file.name}
                        </span>
                      </label>

                      {subDir || (file.reason && file.category !== 'main_video') ? (
                        <p className="text-[0.66rem] text-slate-400 break-all">
                          {subDir ? `子目录：${subDir}` : ''}
                          {subDir && file.reason && file.category !== 'main_video' ? ' · ' : ''}
                          {file.reason && file.category !== 'main_video' ? file.reason : ''}
                        </p>
                      ) : null}

                      {checked && renameVideos && computedTarget ? (
                        isEditingCustom ? (
                          <div className="pt-0.5 flex flex-wrap sm:flex-nowrap items-center gap-1.5">
                            <input
                              type="text"
                              maxLength={180}
                              value={customFileNames[file.file_index] ?? ''}
                              onChange={(event) =>
                                setCustomFileNames((prev) => ({
                                  ...prev,
                                  [file.file_index]: event.target.value,
                                }))
                              }
                              onKeyDown={(event) => {
                                if (event.key === 'Enter' || event.key === 'Escape') {
                                  event.preventDefault()
                                  closeCustomEditor(file.file_index)
                                }
                              }}
                              placeholder={autoTarget}
                              aria-label={`自定义 ${file.name} 的目标文件名`}
                              className="min-h-8 flex-1 rounded-lg border border-[#7C6CF7]/60 bg-black/60 px-2.5 py-1 text-[0.7rem] font-semibold text-white placeholder:text-slate-500 outline-none focus:border-[#7C6CF7]"
                            />
                            <button
                              type="button"
                              onClick={() => closeCustomEditor(file.file_index)}
                              className="min-h-8 inline-flex items-center gap-1 rounded-lg border border-emerald-400/40 bg-emerald-500/20 px-2.5 py-1 text-[0.68rem] font-bold text-emerald-200 hover:bg-emerald-500/35 transition-colors cursor-pointer"
                            >
                              <Check size={11} /> 确定
                            </button>
                            {hasCustomValue ? (
                              <button
                                type="button"
                                onClick={() => resetCustomFileName(file.file_index)}
                                className="min-h-8 rounded-lg border border-white/15 bg-white/10 px-2 py-1 text-[0.68rem] font-semibold text-slate-300 hover:bg-white/20 transition-colors cursor-pointer"
                              >
                                自动编号
                              </button>
                            ) : null}
                          </div>
                        ) : (
                          <div className="flex flex-wrap items-center gap-2 text-[0.68rem]">
                            <span className="text-emerald-300 font-semibold break-all">
                              下载后改名为：
                              <code className="font-mono text-emerald-200 font-bold">
                                {computedTarget}
                              </code>
                            </span>
                            <button
                              type="button"
                              onClick={() => openCustomEditor(file.file_index)}
                              className="inline-flex items-center gap-1 rounded-full border border-white/15 bg-white/10 px-2 py-0.5 text-[0.64rem] font-bold text-indigo-200 hover:bg-white/20 transition-colors cursor-pointer"
                            >
                              <Pencil size={10} /> 微调文件名
                            </button>
                            {hasCustomValue ? (
                              <button
                                type="button"
                                onClick={() => resetCustomFileName(file.file_index)}
                                className="text-[0.64rem] font-semibold text-slate-400 hover:text-slate-200 cursor-pointer"
                              >
                                恢复默认
                              </button>
                            ) : null}
                          </div>
                        )
                      ) : null}
                    </div>
                    <div className="flex shrink-0 items-center gap-2 pl-1">
                      <span
                        className={`rounded-full border px-2 py-0.5 text-[0.64rem] font-bold ${cat.className}`}
                      >
                        {cat.label}
                      </span>
                      <span className="w-16 text-right font-mono text-[0.7rem] font-semibold text-slate-200 tabular-nums">
                        {formatBytes(file.file_size)}
                      </span>
                    </div>
                  </div>
                )
              })}
            </div>
          ) : (
            <div className="rounded-xl border border-white/10 bg-black/35 p-3.5 text-xs text-slate-300">
              当前未筛出达标主视频文件，可点击上方展开按钮查看小片段或杂项文件并手动勾选。
            </div>
          )}
        </div>
      ) : (
        <div className="space-y-2 border-t border-white/10 pt-3.5">
          <div className="flex items-start gap-2.5 rounded-xl border border-amber-400/35 bg-amber-500/15 p-3 text-xs text-amber-100">
            <AlertTriangle size={15} className="mt-0.5 shrink-0 text-amber-300" />
            <div className="space-y-1">
              <p className="font-bold">暂未命中磁力元数据缓存</p>
              <p className="text-[0.72rem] text-amber-100/85 leading-relaxed">
                {preview.fallback_reason || '当前磁力暂无元数据缓存，无法预读内部文件列表'}
                。您仍可确认上方归档名称并将整条磁力直接推送至 NAS 迅雷后台寻源下载。
              </p>
            </div>
          </div>
        </div>
      )}

      {/* 已有任务防重提示 */}
      {needsDuplicateConfirm && existingDownload ? (
        <div className="rounded-xl border border-amber-400/35 bg-amber-500/12 p-3 space-y-2 text-xs">
          <div className="flex items-center gap-1.5 font-bold text-amber-200">
            <CheckCircle2 size={14} className="shrink-0 text-amber-300" />
            <span>该资源已存在关联的迅雷任务（归档：{existingDownload.archive_name || '默认名称'}）</span>
          </div>
          <label className="flex items-center gap-2 font-semibold text-slate-200 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={allowDuplicate}
              onChange={(event) => setAllowDuplicate(event.target.checked)}
              className="h-4 w-4 rounded accent-[#5B4EFF] cursor-pointer"
            />
            <span>允许重新创建下载任务</span>
          </label>
        </div>
      ) : null}

      {submitError ? (
        <p
          role="alert"
          className="rounded-xl border border-rose-400/40 bg-rose-500/15 px-3 py-2 text-xs font-bold text-rose-200"
        >
          {submitError}
        </p>
      ) : null}

      {/* 底部操作栏 */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-t border-white/10 pt-3">
        <button
          type="button"
          disabled={!canSubmit}
          onClick={() => downloadMutation.mutate()}
          className="primary-button inline-flex flex-1 sm:flex-initial items-center justify-center gap-2 px-5 py-2.5 text-xs sm:text-sm font-bold tabular-nums disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:transform-none"
        >
          <Download size={15} className="shrink-0" />
          {downloadMutation.isPending
            ? '正在推送至迅雷…'
            : preview.resolved
              ? `确认推送 (${selectedCount} 个文件 · ${formatBytes(selectedBytes)})`
              : '整条磁力直接推送（后台寻源）'}
        </button>

        <button
          type="button"
          onClick={onClose}
          disabled={downloadMutation.isPending}
          className="min-h-[42px] rounded-full border border-white/20 bg-white/10 px-4 py-2 text-xs font-bold text-slate-200 hover:bg-white hover:text-slate-900 transition-colors cursor-pointer disabled:opacity-50"
        >
          收起
        </button>
      </div>
    </div>
  )
}
