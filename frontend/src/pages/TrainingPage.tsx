import { useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Upload,
  Download,
  Package,
  CheckCircle2,
  Terminal,
  ArrowRight,
  Clock,
  Copy,
  Check,
  AlertTriangle,
  RefreshCw,
} from 'lucide-react'
import { trainingApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import type { ModelRead } from '../api/types'
import { useToast } from '../components/Toast'

const SNAPSHOT_STATUS_META: Record<string, { label: string; className: string }> = {
  ready: {
    label: '已就绪',
    className: 'bg-jade/12 text-jade',
  },
  building: {
    label: '打包中',
    className: 'bg-warn/12 text-warn',
  },
  running: {
    label: '打包中',
    className: 'bg-warn/12 text-warn',
  },
  pending: {
    label: '打包中',
    className: 'bg-warn/12 text-warn',
  },
  failed: {
    label: '失败',
    className: 'bg-danger/12 text-danger',
  },
}

const SPLIT_LABELS: Record<string, string> = {
  train: '训练集',
  validation: '验证集',
  production_shadow_test: '影子测试',
  external_test: '外部测试',
}

function parseServerTimestamp(raw: string): Date {
  const trimmed = raw.trim()
  if (/^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?$/.test(trimmed)) {
    return new Date(`${trimmed.replace(' ', 'T')}Z`)
  }
  return new Date(trimmed)
}

async function copyTextToClipboard(text: string): Promise<boolean> {
  if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text)
      return true
    } catch {
      // Fall back to execCommand for non-HTTPS LAN environments.
    }
  }
  try {
    const textarea = document.createElement('textarea')
    textarea.value = text
    textarea.setAttribute('readonly', '')
    textarea.style.position = 'fixed'
    textarea.style.opacity = '0'
    document.body.appendChild(textarea)
    textarea.select()
    const ok = document.execCommand('copy')
    document.body.removeChild(textarea)
    return ok
  } catch {
    return false
  }
}

function readCandidateMetric(model: ModelRead, key: string): string {
  const keys = key === 'brier' ? ['brier', 'brier_score'] : key === 'loss' ? ['loss', 'val_loss'] : [key]
  for (const k of keys) {
    const top = model.metrics?.[k]
    if (typeof top === 'number' && Number.isFinite(top)) return top.toFixed(4)
    const val = model.metrics?.validation?.[k]
    if (typeof val === 'number' && Number.isFinite(val)) return val.toFixed(4)
    const ext = model.metrics?.external_test?.[k]
    if (typeof ext === 'number' && Number.isFinite(ext)) return ext.toFixed(4)
  }
  return '—'
}

function formatSigned(value: number): string {
  const normalized = Object.is(value, -0) ? 0 : value
  return `${normalized >= 0 ? '+' : ''}${normalized.toFixed(3)}`
}

export function TrainingPage() {
  const queryClient = useQueryClient()
  const { push } = useToast()
  const fileRef = useRef<HTMLInputElement>(null)
  const [version, setVersion] = useState('')
  const [includeExternal, setIncludeExternal] = useState(false)
  const [isDraggingZip, setIsDraggingZip] = useState(false)
  const [importedModel, setImportedModel] = useState<ModelRead | null>(null)
  const [copiedSnapId, setCopiedSnapId] = useState<string | null>(null)

  const status = useQuery({ queryKey: ['training-status'], queryFn: trainingApi.status })
  const snapshots = useQuery({ queryKey: ['training-snapshots'], queryFn: trainingApi.snapshots })

  const createSnapshot = useMutation({
    mutationFn: (opts: { include_external: boolean }) => trainingApi.createSnapshot(opts),
    onSuccess: () => {
      push({ message: '训练快照已成功生成' })
      void queryClient.invalidateQueries({ queryKey: ['training-status'] })
      void queryClient.invalidateQueries({ queryKey: ['training-snapshots'] })
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '生成失败' }),
  })

  const importCandidate = useMutation({
    mutationFn: async (file: File) => trainingApi.importCandidate(file, version.trim() || undefined),
    onSuccess: (model) => {
      setImportedModel(model)
      push({ message: `候选已成功导入：${model.version}` })
      void queryClient.invalidateQueries({ queryKey: ['models'] })
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '导入失败' }),
  })

  const handleCandidateFile = (file: File | undefined | null) => {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.zip')) {
      push({ message: '请上传 .zip 格式的候选模型包' })
      return
    }
    importCandidate.mutate(file)
  }

  const handleCopyHash = async (snapId: string, hash: string) => {
    const ok = await copyTextToClipboard(hash)
    if (ok) {
      setCopiedSnapId(snapId)
      push({ message: '已复制快照清单哈希' })
      window.setTimeout(() => {
        setCopiedSnapId((prev) => (prev === snapId ? null : prev))
      }, 2000)
    } else {
      push({ message: '复制失败，请手动选中复制' })
    }
  }

  const s = status.data
  const progress = s
    ? Math.max(0, Math.min(100, Math.round((s.labels_since_last_snapshot / Math.max(s.threshold, 1)) * 100)))
    : 0
  const hasLoadError = status.isError || snapshots.isError
  const errorDetail =
    status.error instanceof HttpError
      ? status.error.detail
      : snapshots.error instanceof HttpError
        ? snapshots.error.detail
        : '训练状态或快照列表加载失败，请检查服务连接后重试。'
  const snapshotList = snapshots.data ?? []

  return (
    <div className="space-y-6 pb-8 sm:space-y-8">
      <div className="border-b border-line pb-5">
        <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-ink">训练生命周期管理</h1>
        <p className="mt-1 text-xs sm:text-sm text-muted">
          v3 快照构建导出（自动过滤损坏图片）、多源数据集离线训练与校准候选包上传导入
        </p>
      </div>

      {hasLoadError ? (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-danger/40 bg-danger/10 p-4 text-xs text-danger"
        >
          <div className="flex min-w-0 items-center gap-2.5">
            <AlertTriangle size={16} className="shrink-0" />
            <span className="min-w-0 break-words">{errorDetail}</span>
          </div>
          <button
            type="button"
            onClick={() => {
              if (status.isError) void status.refetch()
              if (snapshots.isError) void snapshots.refetch()
            }}
            className="ui-btn-secondary w-full shrink-0 sm:w-auto"
          >
            <RefreshCw size={14} className={status.isFetching || snapshots.isFetching ? 'animate-spin' : ''} />
            重试加载
          </button>
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-4 sm:gap-5 lg:grid-cols-3">
        <section className="ui-panel min-w-0 p-4 sm:p-6 lg:col-span-2 flex flex-col justify-between space-y-5">
          <div className="space-y-4">
            <div>
              <div className="text-xs font-medium text-muted">标注增量数据进度</div>
              {status.isLoading ? (
                <div className="mt-2 h-9 w-44 rounded-lg bg-elevated animate-pulse" />
              ) : (
                <div className="mt-2 font-mono text-2xl sm:text-3xl font-semibold tabular-nums text-ink">
                  {s ? `${s.labels_since_last_snapshot}` : '—'}
                  <span className="font-sans text-sm font-normal text-muted"> / {s ? s.threshold : '—'} 样本</span>
                </div>
              )}
            </div>

            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <label className="inline-flex min-h-11 cursor-pointer select-none items-center gap-2 text-xs text-muted transition-colors hover:text-ink">
                <input
                  type="checkbox"
                  checked={includeExternal}
                  onChange={(e) => setIncludeExternal(e.target.checked)}
                  className="h-4 w-4 rounded cursor-pointer"
                />
                包含外部评估集 (external_test)
              </label>
              <button
                type="button"
                className="ui-btn-primary w-full sm:w-auto"
                disabled={createSnapshot.isPending}
                onClick={() => createSnapshot.mutate({ include_external: includeExternal })}
              >
                <Package size={16} />
                {createSnapshot.isPending ? '正在打包快照...' : '立即生成训练快照'}
              </button>
            </div>
          </div>

          <div className="space-y-3">
            <div className="ui-progress">
              <div
                className="ui-progress-fill scale-x-0"
                style={{ transform: `scaleX(${progress / 100})` }}
              />
            </div>

            {s?.ready_for_snapshot ? (
              <div className="flex items-center gap-2 rounded-lg bg-jade/10 p-3 text-xs font-medium text-jade">
                <CheckCircle2 size={15} className="shrink-0" />
                <span>已达到生成阈值，可以手动生成快照或等待定时自动导出。</span>
              </div>
            ) : null}

            <div className="min-w-0 rounded-xl border border-line bg-canvas p-3.5 space-y-2">
              <div className="flex items-center gap-1.5 text-xs font-medium text-ink">
                <Terminal size={14} className="shrink-0 text-subtle" />
                <span>GPU 离线 v3 训练与打包工作流</span>
              </div>
              <div className="min-w-0 space-y-1.5 font-mono text-[11px] leading-relaxed text-muted">
                <div className="overflow-x-auto whitespace-pre pb-1">
                  1. 合并历史包(可选): python merge_datasets.py --extra-dirs ./snapshots --output ./merged_dataset --zip ./merged_dataset.zip --overwrite
                </div>
                <div className="overflow-x-auto whitespace-pre pb-1">
                  2. 冻结主干校准训练: python train.py --package snapshot.zip --output-dir ./outputs/run1 --run-id run1
                </div>
                <div className="overflow-x-auto whitespace-pre pb-1">
                  3. 封装候选回传包: python pack_candidate.py --source-dir ./outputs/run1 --output candidate_run1.zip --run-id run1
                </div>
              </div>
            </div>
          </div>
        </section>

        <section className="ui-panel min-w-0 p-4 sm:p-6 flex flex-col justify-between space-y-4">
          <div>
            <h2 className="text-base font-semibold text-ink">导入 GPU 候选模型包</h2>
            <p className="mt-1.5 text-xs leading-relaxed text-muted">
              支持拖拽或选择 <code className="font-mono text-ink">candidate_*.zip</code>（含{' '}
              <code className="font-mono text-ink">best_model.pth</code> v3 +{' '}
              <code className="font-mono text-ink">evaluation_report.json</code> + 可选筛噪诊断 CSV）
            </p>
          </div>

          <div className="space-y-3 pt-1">
            <input
              aria-label="自定义候选模型版本号（选填）"
              className="ui-input"
              placeholder="自定义版本号 (选填，默认读取包内 manifest)"
              value={version}
              onChange={(e) => setVersion(e.target.value)}
            />
            <input
              ref={fileRef}
              type="file"
              accept=".zip,application/zip"
              className="hidden"
              onChange={(e) => {
                const file = e.currentTarget.files?.[0]
                e.currentTarget.value = ''
                handleCandidateFile(file)
              }}
            />
            <div
              role="button"
              tabIndex={0}
              aria-disabled={importCandidate.isPending}
              aria-label="选择或拖拽上传候选模型 ZIP 包"
              onDragOver={(e) => {
                e.preventDefault()
                if (!importCandidate.isPending) setIsDraggingZip(true)
              }}
              onDragLeave={() => setIsDraggingZip(false)}
              onDrop={(e) => {
                e.preventDefault()
                setIsDraggingZip(false)
                if (!importCandidate.isPending) {
                  handleCandidateFile(e.dataTransfer.files?.[0])
                }
              }}
              onClick={() => {
                if (!importCandidate.isPending) fileRef.current?.click()
              }}
              onKeyDown={(e) => {
                if (importCandidate.isPending) return
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault()
                  fileRef.current?.click()
                }
              }}
              className={`rounded-xl border border-dashed p-5 text-center transition-colors duration-150 ${
                isDraggingZip
                  ? 'border-accent bg-accent/10'
                  : 'border-line-strong bg-canvas hover:border-accent/60'
              } ${importCandidate.isPending ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'}`}
            >
              <div className="mx-auto flex h-9 w-9 items-center justify-center rounded-lg bg-accent/12 text-accent">
                <Upload size={16} />
              </div>
              <p className="mt-2.5 text-xs font-medium text-ink">
                {importCandidate.isPending ? '候选包上传与校验中...' : '拖拽 .zip 到此处，或点击上传'}
              </p>
              <p className="mt-1 text-[11px] text-subtle">支持同名文件重复覆盖重传</p>
            </div>
          </div>
        </section>
      </div>

      {importedModel ? (
        <section className="ui-panel border-accent/40 p-4 sm:p-6 space-y-4">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex min-w-0 items-start gap-3">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent/12 text-accent">
                <CheckCircle2 size={16} />
              </div>
              <div className="min-w-0">
                <div className="text-xs font-medium text-accent">最新导入候选模型</div>
                <div className="mt-0.5 flex flex-wrap items-center gap-2">
                  <h2 className="break-all text-lg font-semibold text-ink">{importedModel.version}</h2>
                  {importedModel.format_version != null ? (
                    <span className="ui-badge bg-accent/12 text-accent">
                      v{importedModel.format_version}
                    </span>
                  ) : null}
                </div>
              </div>
            </div>
            <Link to="/models" className="ui-btn-primary w-full shrink-0 sm:w-auto">
              <span className="truncate">前往模型版本库对比并发布</span>
              <ArrowRight size={14} className="shrink-0" />
            </Link>
          </div>

          <dl className="flex flex-wrap gap-x-5 gap-y-2 border-t border-line pt-3 text-xs">
            <div className="flex items-baseline gap-1.5">
              <dt className="text-muted">PR-AUC</dt>
              <dd className="font-mono font-semibold tabular-nums text-accent">
                {readCandidateMetric(importedModel, 'pr_auc')}
              </dd>
            </div>
            <div className="flex items-baseline gap-1.5">
              <dt className="text-muted">ROC-AUC</dt>
              <dd className="font-mono font-medium tabular-nums text-ink">
                {readCandidateMetric(importedModel, 'roc_auc')}
              </dd>
            </div>
            <div className="flex items-baseline gap-1.5">
              <dt className="text-muted">Val Loss</dt>
              <dd className="font-mono font-medium tabular-nums text-ink">
                {readCandidateMetric(importedModel, 'loss')}
              </dd>
            </div>
            <div className="flex items-baseline gap-1.5">
              <dt className="text-muted">阈值</dt>
              <dd className="font-mono font-medium tabular-nums text-ink">
                {importedModel.decision_threshold.toFixed(3)}
              </dd>
            </div>
            <div className="flex items-baseline gap-1.5">
              <dt className="text-muted">Platt T / b</dt>
              <dd className="font-mono font-medium tabular-nums text-ink">
                T={importedModel.temperature.toFixed(2)} / b=
                {formatSigned(
                  typeof importedModel.calibration_bias === 'number'
                    ? importedModel.calibration_bias
                    : typeof importedModel.metrics?.calibration_bias === 'number'
                      ? importedModel.metrics.calibration_bias
                      : 0,
                )}
              </dd>
            </div>
            {importedModel.metrics?.noise_filter &&
            (typeof importedModel.metrics.noise_filter.removed_count === 'number' ||
              typeof importedModel.metrics.noise_filter.suspected_count === 'number') ? (
              <div className="flex items-baseline gap-1.5">
                <dt className="text-muted">OOF 筛除错标</dt>
                <dd className="font-mono font-medium tabular-nums text-model">
                  {importedModel.metrics.noise_filter.removed_count ??
                    importedModel.metrics.noise_filter.suspected_count}
                </dd>
              </div>
            ) : null}
          </dl>
        </section>
      ) : null}

      <section className="space-y-4">
        <h2 className="text-base sm:text-lg font-semibold text-ink">已保存的训练快照</h2>
        {snapshots.isLoading || snapshotList.length > 0 || !snapshots.isError ? (
          <div className="ui-panel divide-y divide-line overflow-hidden">
            {snapshots.isLoading ? (
              [0, 1].map((idx) => (
                <div
                  key={idx}
                  aria-busy="true"
                  aria-label="正在加载训练快照"
                  className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between sm:p-5 animate-pulse"
                >
                  <div className="min-w-0 flex-1 space-y-2.5">
                    <div className="flex items-center gap-2.5">
                      <div className="h-4 w-4 rounded bg-elevated" />
                      <div className="h-4 w-40 rounded bg-elevated" />
                      <div className="h-5 w-14 rounded bg-elevated" />
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <div className="h-3.5 w-24 rounded bg-elevated" />
                      <div className="h-3.5 w-16 rounded bg-elevated" />
                      <div className="h-3.5 w-16 rounded bg-elevated" />
                    </div>
                    <div className="h-3.5 w-52 max-w-full rounded bg-elevated" />
                  </div>
                  <div className="h-11 w-full rounded-xl bg-elevated sm:w-28" />
                </div>
              ))
            ) : snapshotList.length === 0 ? (
              <div className="py-14 px-4 text-center">
                <p className="text-sm font-medium text-ink">暂无历史训练快照</p>
                <p className="mt-1.5 text-xs text-muted">通过日常浏览积累足够标记数据后即可导出快照。</p>
              </div>
            ) : (
              snapshotList.map((snap) => {
                const isReady = snap.status === 'ready'
                const isFailed = snap.status === 'failed'
                const statusMeta = SNAPSHOT_STATUS_META[snap.status] ?? {
                  label: snap.status,
                  className: 'bg-elevated text-muted',
                }
                const splits = snap.split_summary
                  ? Object.entries(snap.split_summary).filter(([, count]) => typeof count === 'number' && count > 0)
                  : []
                const createdDate = parseServerTimestamp(snap.created_at)
                const createdLabel = Number.isNaN(createdDate.getTime())
                  ? snap.created_at
                  : createdDate.toLocaleString('zh-CN')

                return (
                  <div
                    key={snap.id}
                    className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between sm:gap-5 sm:p-5"
                  >
                    <div className="min-w-0 flex-1 space-y-2">
                      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
                        <span className="inline-flex min-w-0 items-center gap-2 text-sm font-medium text-ink">
                          <Package size={15} className="shrink-0 text-accent" />
                          <span className="break-all">快照 ID: {snap.id.slice(0, 12)}…</span>
                        </span>
                        <span className={`ui-badge ${statusMeta.className}`}>
                          {statusMeta.label}
                        </span>
                        <span className="inline-flex items-center gap-1 text-xs text-subtle">
                          <Clock size={12} className="shrink-0" />
                          {createdLabel}
                        </span>
                      </div>

                      <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-muted">
                        <span className="tabular-nums">共 {snap.sample_count} 样本</span>
                        <span aria-hidden="true">·</span>
                        <span className="tabular-nums text-like">正向 {snap.positive_count}</span>
                        <span aria-hidden="true">·</span>
                        <span className="tabular-nums text-ink">负向 {snap.negative_count}</span>
                        {splits.length > 0 ? (
                          <>
                            <span aria-hidden="true">·</span>
                            {splits.map(([splitName, count]) => (
                              <span key={splitName} className="ui-badge bg-elevated text-muted tabular-nums">
                                {SPLIT_LABELS[splitName] ?? splitName}: {count}
                              </span>
                            ))}
                          </>
                        ) : null}
                      </div>

                      {snap.manifest_hash ? (
                        <div className="flex min-w-0 items-center gap-2">
                          <span
                            className="min-w-0 flex-1 truncate font-mono text-xs text-subtle"
                            title={snap.manifest_hash}
                          >
                            清单哈希: {snap.manifest_hash}
                          </span>
                          <button
                            type="button"
                            onClick={() => void handleCopyHash(snap.id, snap.manifest_hash)}
                            aria-label={`复制快照 ${snap.id.slice(0, 8)} 的清单哈希`}
                            className="ui-btn-secondary h-9 min-h-9 shrink-0 px-2.5 text-xs"
                          >
                            {copiedSnapId === snap.id ? (
                              <Check size={12} className="text-jade" />
                            ) : (
                              <Copy size={12} />
                            )}
                            {copiedSnapId === snap.id ? '已复制' : '复制'}
                          </button>
                        </div>
                      ) : null}
                    </div>

                    {isReady ? (
                      <a
                        className="ui-btn-secondary w-full shrink-0 sm:w-auto"
                        href={trainingApi.downloadUrl(snap.id)}
                      >
                        <Download size={14} /> 下载 ZIP
                      </a>
                    ) : (
                      <button
                        type="button"
                        disabled
                        className="ui-btn-secondary w-full shrink-0 sm:w-auto"
                      >
                        <Download size={14} /> {isFailed ? '快照构建失败' : '快照构建中...'}
                      </button>
                    )}
                  </div>
                )
              })
            )}
          </div>
        ) : null}
      </section>
    </div>
  )
}


