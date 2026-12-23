import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  GitCompare,
  CheckCircle2,
  ShieldAlert,
  RotateCcw,
  Download,
  FileSpreadsheet,
  Sparkles,
  Upload,
  X,
  AlertTriangle,
  FlaskConical,
  RefreshCw,
} from 'lucide-react'
import { modelsApi, trainingApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import type { ModelRead, OnlinePredictResult } from '../api/types'
import { useToast } from '../components/Toast'

type PreviewItem = {
  id: string
  file: File
  url: string
}

type ConfirmAction = 'force' | 'reject' | 'rollback'

type PendingConfirm = {
  modelId: string
  action: ConfirmAction
}

const ARTIFACT_META: Record<string, { label: string; inline?: boolean }> = {
  'evaluation_report.json': { label: '评估报告 JSON', inline: true },
  'training_history.png': { label: '训练曲线图', inline: true },
  'training_history.json': { label: '训练历史 JSON', inline: true },
  'suspected_label_errors.csv': { label: '疑似错标 CSV' },
  'dynamic_high_loss_samples.csv': { label: '动态高损样本 CSV' },
  'validation_error_cases.csv': { label: '验证错分案例 CSV' },
  'external_test_error_cases.csv': { label: '外测错分案例 CSV' },
  'validation_predictions.csv': { label: '验证集预测 CSV' },
  'external_test_predictions.csv': { label: '外测集预测 CSV' },
  'split_manifest.csv': { label: '数据切分清单 CSV' },
  'model_manifest.json': { label: '模型清单 JSON', inline: true },
}

const MODEL_STATUS_META: Record<string, { label: string; badgeClass: string }> = {
  active: {
    label: '线上活跃',
    badgeClass: 'bg-jade/15 text-jade',
  },
  candidate: {
    label: '候选待发',
    badgeClass: 'bg-warn/15 text-warn',
  },
  archived: {
    label: '历史归档',
    badgeClass: 'bg-elevated text-muted',
  },
  rejected: {
    label: '已拒绝',
    badgeClass: 'bg-danger/15 text-danger',
  },
}

function formatModelStatus(status: string): string {
  return MODEL_STATUS_META[status]?.label ?? status
}

export function ModelsPage() {
  const queryClient = useQueryClient()
  const { push } = useToast()
  const [comparisonId, setComparisonId] = useState<string | null>(null)
  const [sandboxVersion, setSandboxVersion] = useState<string>('')
  const [pendingConfirm, setPendingConfirm] = useState<PendingConfirm | null>(null)
  const sandboxRef = useRef<HTMLElement | null>(null)
  const comparisonRef = useRef<HTMLElement | null>(null)

  const models = useQuery({ queryKey: ['models'], queryFn: modelsApi.list })
  const comparison = useQuery({
    queryKey: ['comparison', comparisonId],
    queryFn: () => trainingApi.comparison(comparisonId!),
    enabled: Boolean(comparisonId),
  })

  const invalidate = () => {
    void queryClient.invalidateQueries({ queryKey: ['models'] })
    void queryClient.invalidateQueries({ queryKey: ['job-stats'] })
  }

  const activate = useMutation({
    mutationFn: ({ id, force }: { id: string; force?: boolean }) => modelsApi.activate(id, force),
    onSuccess: (model) => {
      setPendingConfirm(null)
      push({ message: `已发布 ${model.version}` })
      invalidate()
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '发布失败' }),
  })

  const reject = useMutation({
    mutationFn: (id: string) => modelsApi.reject(id),
    onSuccess: () => {
      setPendingConfirm(null)
      push({ message: '已拒绝候选版本' })
      invalidate()
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '操作失败' }),
  })

  const rollback = useMutation({
    mutationFn: (id: string) => modelsApi.rollback(id),
    onSuccess: (model) => {
      setPendingConfirm(null)
      push({ message: `已回滚到 ${model.version}` })
      invalidate()
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '回滚失败' }),
  })

  const list = models.data ?? []

  const selectForSandbox = (version: string) => {
    setSandboxVersion(version)
    sandboxRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const handleCompare = (modelId: string) => {
    setPendingConfirm(null)
    setComparisonId(modelId)
    if (comparisonRef.current) {
      comparisonRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    } else {
      window.requestAnimationFrame(() => {
        comparisonRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
      })
    }
  }

  return (
    <div className="space-y-6 pb-8 sm:space-y-8">
      <div className="border-b border-line pb-4 sm:pb-5">
        <h1 className="text-xl font-semibold tracking-tight text-ink sm:text-2xl">模型版本库</h1>
        <p className="mt-1 text-xs text-muted sm:text-sm">
          v3 架构全量校准参数 (Platt T / b)、评估指标、筛噪诊断产物下载与在线单条推理实测
        </p>
      </div>

      <OnlinePredictSandbox
        sectionRef={sandboxRef}
        models={list}
        selectedVersion={sandboxVersion}
        onSelectVersion={setSandboxVersion}
      />

      {models.isError ? (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-danger/40 bg-danger/10 p-4 text-xs text-danger"
        >
          <div className="flex min-w-0 items-center gap-2.5">
            <AlertTriangle size={18} className="shrink-0" />
            <span className="break-words">
              {models.error instanceof HttpError
                ? `加载模型版本库失败：${models.error.detail}`
                : '加载模型版本库失败，请检查网络连接后重试。'}
            </span>
          </div>
          <button
            type="button"
            onClick={() => void models.refetch()}
            className="ui-btn-secondary shrink-0 text-xs"
          >
            <RefreshCw size={14} className={models.isFetching ? 'animate-spin' : ''} />
            重试加载
          </button>
        </div>
      ) : null}

      {models.isLoading || list.length > 0 ? (
        <div className="ui-panel divide-y divide-line px-4 sm:px-6">
          {models.isLoading ? (
            <>
              {[0, 1].map((idx) => (
                <div key={idx} className="animate-pulse space-y-3 py-5 sm:py-6" aria-busy="true">
                  <div className="flex items-center gap-2.5">
                    <div className="h-5 w-44 max-w-[60%] rounded bg-elevated" />
                    <div className="h-5 w-16 rounded bg-elevated" />
                  </div>
                  <div className="h-4 w-full max-w-lg rounded bg-elevated" />
                  <div className="h-4 w-2/3 rounded bg-elevated" />
                </div>
              ))}
            </>
          ) : null}

          {!models.isLoading
            ? list.map((model) => (
                <ModelCard
                  key={model.id}
                  model={model}
                  isComparing={comparisonId === model.id}
                  pendingAction={pendingConfirm?.modelId === model.id ? pendingConfirm.action : null}
                  onRequestConfirm={(action) =>
                    setPendingConfirm(action ? { modelId: model.id, action } : null)
                  }
                  onCompare={() => handleCompare(model.id)}
                  onTestInSandbox={() => selectForSandbox(model.version)}
                  onActivate={(force) => {
                    if (!force) setPendingConfirm(null)
                    activate.mutate({ id: model.id, force })
                  }}
                  onReject={() => reject.mutate(model.id)}
                  onRollback={() => rollback.mutate(model.id)}
                  busy={activate.isPending || reject.isPending || rollback.isPending}
                />
              ))
            : null}
        </div>
      ) : null}

      {!models.isLoading && !models.isError && list.length === 0 ? (
        <div className="ui-panel py-14 text-center text-sm text-muted">
          <p className="font-semibold text-ink">暂无模型版本记录</p>
          <p className="mt-2 text-xs">请在训练管理页面导出快照训练或上传候选产物包。</p>
        </div>
      ) : null}

      {comparisonId ? (
        <section ref={comparisonRef} className="ui-panel space-y-4 p-4 sm:space-y-5 sm:p-6">
          <div className="flex items-start justify-between gap-3 border-b border-line pb-4">
            <div className="flex min-w-0 flex-wrap items-center gap-2.5">
              <GitCompare size={18} className="shrink-0 text-accent" />
              <h2 className="text-base font-semibold text-ink sm:text-lg">候选模型评估对比</h2>
              {comparison.isFetching ? (
                <span className="ui-badge bg-accent/12 text-accent">
                  <RefreshCw size={11} className="animate-spin" />
                  正在同步指标
                </span>
              ) : null}
            </div>
            <button
              type="button"
              onClick={() => setComparisonId(null)}
              className="ui-btn-ghost h-11 w-11 shrink-0 px-0"
              aria-label="关闭对比面板"
            >
              <X size={18} />
            </button>
          </div>

          {comparison.isError ? (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-danger/40 bg-danger/10 p-4 text-xs text-danger"
            >
              <div className="flex min-w-0 items-center gap-2">
                <AlertTriangle size={16} className="shrink-0" />
                <span className="break-words">
                  {comparison.error instanceof HttpError
                    ? comparison.error.detail
                    : '获取候选模型对比数据失败，请稍后重试。'}
                </span>
              </div>
              <button
                type="button"
                onClick={() => void comparison.refetch()}
                className="ui-btn-secondary shrink-0 text-xs"
              >
                <RefreshCw size={14} /> 重试对比
              </button>
            </div>
          ) : comparison.isLoading || !comparison.data ? (
            <div
              aria-busy="true"
              aria-label="正在加载候选评估对比"
              className="grid animate-pulse divide-y divide-line rounded-xl border border-line md:grid-cols-2 md:divide-x md:divide-y-0"
            >
              {[0, 1].map((col) => (
                <div key={col} className="space-y-3 p-4 sm:p-5">
                  <div className="h-5 w-40 max-w-full rounded bg-elevated" />
                  {[0, 1, 2, 3, 4, 5].map((row) => (
                    <div key={row} className="flex justify-between py-1">
                      <div className="h-4 w-24 rounded bg-elevated" />
                      <div className="h-4 w-20 rounded bg-elevated" />
                    </div>
                  ))}
                </div>
              ))}
            </div>
          ) : (
            <>
              <div
                className={`grid divide-y divide-line rounded-xl border border-line transition-opacity md:grid-cols-2 md:divide-x md:divide-y-0 ${
                  comparison.isFetching ? 'opacity-65' : ''
                }`}
              >
                <MetricBlock
                  title={`候选 ${comparison.data.candidate.version}`}
                  model={comparison.data.candidate}
                  baselineModel={comparison.data.active}
                  isCandidate
                />
                <MetricBlock
                  title={
                    comparison.data.active
                      ? `当前线上 ${comparison.data.active.version}`
                      : '当前线上：无活跃模型'
                  }
                  model={comparison.data.active}
                />
              </div>
              {comparison.data.warnings.length ? (
                <div className="space-y-1.5 rounded-xl border border-warn/35 bg-warn/10 p-3.5 text-xs text-warn">
                  <div className="flex items-center gap-2 text-sm font-semibold">
                    <ShieldAlert size={16} /> 评估警告提示
                  </div>
                  <ul className="list-disc space-y-1 pl-5">
                    {comparison.data.warnings.map((item) => (
                      <li key={item} className="leading-relaxed">
                        {item}
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}
              {comparison.data.hard_blocks.length ? (
                <div className="space-y-1.5 rounded-xl border border-danger/35 bg-danger/10 p-3.5 text-xs text-danger">
                  <div className="flex items-center gap-2 text-sm font-semibold">
                    <ShieldAlert size={16} /> 拦截原因提示
                  </div>
                  <ul className="list-disc space-y-1 pl-5">
                    {comparison.data.hard_blocks.map((item) => (
                      <li key={item} className="leading-relaxed">
                        {item}
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}
            </>
          )}
        </section>
      ) : null}
    </div>
  )
}

function OnlinePredictSandbox({
  sectionRef,
  models,
  selectedVersion,
  onSelectVersion,
}: {
  sectionRef: React.RefObject<HTMLElement | null>
  models: ModelRead[]
  selectedVersion: string
  onSelectVersion: (version: string) => void
}) {
  const { push } = useToast()
  const inputRef = useRef<HTMLInputElement>(null)
  const [previews, setPreviews] = useState<PreviewItem[]>([])
  const previewsRef = useRef<PreviewItem[]>([])
  const [title, setTitle] = useState('')
  const [dragging, setDragging] = useState(false)
  const [result, setResult] = useState<OnlinePredictResult | null>(null)

  useEffect(() => {
    previewsRef.current = previews
  }, [previews])

  useEffect(() => {
    return () => {
      for (const item of previewsRef.current) {
        URL.revokeObjectURL(item.url)
      }
    }
  }, [])

  const activeModel = models.find((m) => m.status === 'active') ?? null

  const predictMutation = useMutation({
    mutationFn: () =>
      modelsApi.predictOnline({
        files: previews.map((p) => p.file),
        title: title || undefined,
        version: selectedVersion || undefined,
      }),
    onSuccess: (res) => {
      setResult(res)
    },
    onError: (err) => {
      push({ message: err instanceof HttpError ? err.detail : '在线推理请求失败' })
    },
  })

  const appendFiles = (incoming: FileList | File[]) => {
    const allowed = Array.from(incoming).filter((file) =>
      /\.(jpe?g|png|gif|webp)$/i.test(file.name) || file.type.startsWith('image/'),
    )
    if (allowed.length === 0) {
      push({ message: '请选择 JPG / PNG / GIF / WEBP 图片文件' })
      return
    }
    setPreviews((current) => {
      const slots = Math.max(0, 8 - current.length)
      if (slots === 0) {
        push({ message: '单次在线推理最多上传 8 张预览图' })
        return current
      }
      const selected = allowed.slice(0, slots)
      if (allowed.length > slots) {
        push({ message: '已自动截取前 8 张图片参与实测' })
      }
      const added: PreviewItem[] = selected.map((file) => ({
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`,
        file,
        url: URL.createObjectURL(file),
      }))
      return [...current, ...added]
    })
  }

  const removePreview = (id: string) => {
    setPreviews((current) => {
      const target = current.find((item) => item.id === id)
      if (target) URL.revokeObjectURL(target.url)
      return current.filter((item) => item.id !== id)
    })
  }

  const clearPreviews = () => {
    for (const item of previews) {
      URL.revokeObjectURL(item.url)
    }
    setPreviews([])
    setResult(null)
  }

  return (
    <section ref={sectionRef} className="ui-panel space-y-5 p-4 sm:p-6">
      <div className="flex flex-col gap-3 border-b border-line pb-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="min-w-0">
          <h2 className="flex items-center gap-2 text-base font-semibold text-ink">
            <FlaskConical size={18} className="shrink-0 text-accent" />
            在线推理实测
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-muted">
            上传 1–8 张预览图与可选标题，直接实测线上或候选 v3 模型的 Platt 校准打分表现
          </p>
        </div>

        <div className="flex min-w-0 flex-wrap items-center gap-2 sm:flex-nowrap">
          <label htmlFor="sandbox-model-select" className="shrink-0 text-xs font-medium text-muted">
            目标模型
          </label>
          <select
            id="sandbox-model-select"
            value={selectedVersion}
            onChange={(e) => onSelectVersion(e.target.value)}
            className="ui-input w-full sm:w-auto sm:max-w-xs"
          >
            <option value="">
              默认活跃模型{activeModel ? ` (${activeModel.version})` : ''}
            </option>
            {models.map((m) => {
              const fv = readFormatVersion(m)
              const statusLabel = formatModelStatus(m.status)
              return (
                <option key={m.id} value={m.version}>
                  {m.version} · {statusLabel}
                  {fv != null ? ` (v${fv})` : ''}
                </option>
              )
            })}
          </select>
        </div>
      </div>

      <div className="grid grid-cols-1 items-start gap-5 lg:grid-cols-12">
        <div className="min-w-0 space-y-3.5 lg:col-span-7">
          <input
            type="text"
            aria-label="资源标题（选填）"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && previews.length > 0 && !predictMutation.isPending) {
                e.preventDefault()
                predictMutation.mutate()
              }
            }}
            placeholder="输入资源标题（选填，将与预览图共同送入多模态特征融合，按 Enter 直接推理）..."
            className="ui-input"
          />

          <input
            ref={inputRef}
            type="file"
            accept=".jpg,.jpeg,.png,.gif,.webp,image/jpeg,image/png,image/gif,image/webp"
            multiple
            className="hidden"
            onChange={(e) => {
              const files = e.currentTarget.files
              if (files && files.length > 0) {
                appendFiles(files)
              }
              e.currentTarget.value = ''
            }}
          />

          <div
            role="button"
            tabIndex={0}
            aria-label="上传预览图片进行在线推理"
            onDragOver={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragging(false)
              if (e.dataTransfer.files?.length) {
                appendFiles(e.dataTransfer.files)
              }
            }}
            onClick={() => inputRef.current?.click()}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                inputRef.current?.click()
              }
            }}
            className={`cursor-pointer rounded-xl border border-dashed p-5 text-center transition-colors ${
              dragging
                ? 'border-accent bg-accent/10'
                : 'border-line-strong bg-canvas hover:border-accent/60'
            }`}
          >
            <Upload size={22} className="mx-auto text-accent" />
            <p className="mt-2 text-xs font-medium text-ink sm:text-sm">
              拖拽预览图到此处，或点击选择图片（已选 {previews.length} / 8 张）
            </p>
            <p className="mt-1 text-[11px] text-subtle">
              支持 JPG / PNG / GIF / WEBP · 单张最大 10MB
            </p>
          </div>

          {previews.length > 0 ? (
            <div className="space-y-3">
              <div className="grid grid-cols-4 gap-2 sm:grid-cols-8">
                {previews.map((item, idx) => (
                  <div
                    key={item.id}
                    className="group relative aspect-square overflow-hidden rounded-lg border border-line bg-matte"
                  >
                    <img src={item.url} alt={`预览 ${idx + 1}`} className="h-full w-full object-cover" />
                    <button
                      type="button"
                      aria-label={`移除图片 ${idx + 1}`}
                      onClick={(e) => {
                        e.stopPropagation()
                        removePreview(item.id)
                      }}
                      className="absolute top-0.5 right-0.5 grid h-7 w-7 place-items-center rounded-md border border-line bg-canvas/90 text-ink transition-colors hover:bg-danger hover:text-accent-ink cursor-pointer"
                    >
                      <X size={13} />
                    </button>
                  </div>
                ))}
              </div>
              <div className="flex flex-wrap items-center gap-2.5">
                <button
                  type="button"
                  disabled={previews.length === 0 || predictMutation.isPending}
                  onClick={() => predictMutation.mutate()}
                  className="ui-btn-primary"
                >
                  <Sparkles size={15} />
                  {predictMutation.isPending ? '模型校准推理中...' : '开始在线推理'}
                </button>
                <button
                  type="button"
                  disabled={predictMutation.isPending}
                  onClick={clearPreviews}
                  className="ui-btn-secondary"
                >
                  <X size={14} /> 清空图片
                </button>
              </div>
            </div>
          ) : null}
        </div>

        <div className="min-w-0 lg:col-span-5">
          {result ? (
            <div className="min-w-0 space-y-4 rounded-xl border border-line bg-canvas p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-medium text-subtle">校准推理结果</span>
                <span
                  className={`ui-badge ${
                    result.prediction === 1
                      ? 'bg-accent text-accent-ink font-semibold'
                      : 'bg-elevated text-muted'
                  }`}
                >
                  判定：{result.label || (result.prediction === 1 ? '好看' : '不好看')}
                </span>
              </div>

              <div className="flex flex-wrap items-baseline justify-between gap-3">
                <div>
                  <div className="text-xs text-muted">校准偏好概率</div>
                  <div className="mt-1 font-mono text-3xl font-semibold tabular-nums text-ink">
                    {(result.probability * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-xs text-muted">预测置信度</div>
                  <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-model">
                    {(result.confidence * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="ui-progress">
                  <div
                    className={`ui-progress-fill ${result.prediction === 1 ? 'bg-accent' : 'bg-warn'}`}
                    style={{ transform: `scaleX(${Math.min(1, Math.max(0, result.probability))})` }}
                  />
                </div>
                <div className="flex justify-between font-mono text-[11px] text-subtle">
                  <span>0%</span>
                  <span>阈值 {(result.decision_threshold * 100).toFixed(1)}%</span>
                  <span>100%</span>
                </div>
              </div>

              <dl className="grid grid-cols-2 gap-x-4 gap-y-3 border-t border-line pt-3 text-xs">
                <div className="min-w-0">
                  <dt className="text-muted">执行模型</dt>
                  <dd className="mt-0.5 truncate font-mono text-ink" title={result.model_version}>
                    {result.model_version}
                  </dd>
                </div>
                <div className="min-w-0">
                  <dt className="text-muted">判定阈值</dt>
                  <dd className="mt-0.5 font-mono tabular-nums text-ink">
                    {result.decision_threshold.toFixed(3)}
                  </dd>
                </div>
                <div className="min-w-0">
                  <dt className="text-muted">Platt 温度 T</dt>
                  <dd className="mt-0.5 font-mono tabular-nums text-ink">
                    {result.temperature.toFixed(2)}
                  </dd>
                </div>
                <div className="min-w-0">
                  <dt className="text-muted">校准偏置 b</dt>
                  <dd className="mt-0.5 font-mono tabular-nums text-ink">
                    {formatSigned(result.calibration_bias)}
                  </dd>
                </div>
              </dl>
            </div>
          ) : (
            <div className="space-y-2 rounded-xl border border-dashed border-line-strong p-5 text-xs text-muted">
              <p className="text-sm font-medium text-ink">等待上传实测样本</p>
              <p className="leading-relaxed">
                可在正式发布候选模型前，挑几组典型预览图对比新旧模型的校准概率、温度缩放 (T) 与偏置修正 (b)。
              </p>
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

function ModelCard({
  model,
  isComparing,
  pendingAction,
  onRequestConfirm,
  onCompare,
  onTestInSandbox,
  onActivate,
  onReject,
  onRollback,
  busy,
}: {
  model: ModelRead
  isComparing: boolean
  pendingAction: ConfirmAction | null
  onRequestConfirm: (action: ConfirmAction | null) => void
  onCompare: () => void
  onTestInSandbox: () => void
  onActivate: (force?: boolean) => void
  onReject: () => void
  onRollback: () => void
  busy: boolean
}) {
  const prAuc = metric(model, 'pr_auc')
  const rocAuc = metric(model, 'roc_auc')
  const valLoss = metric(model, 'loss')
  const calLogLoss = metric(model, 'log_loss')
  const ece = metric(model, 'ece')
  const precision = metric(model, 'precision')
  const recall = metric(model, 'recall')

  const bias = readCalibrationBias(model)
  const formatVersion = readFormatVersion(model)
  const hygienePills = buildHygienePills(model)
  const diagnosticArtifacts = readDiagnosticArtifacts(model)

  return (
    <article className="min-w-0 space-y-4 py-5 sm:py-6">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
        <div className="min-w-0 flex-1 space-y-3">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="break-all text-base font-semibold text-ink sm:text-lg">{model.version}</h2>
            <StatusPill status={model.status} />
            {isComparing ? (
              <span className="ui-badge bg-accent/12 text-accent">
                <GitCompare size={11} /> 正在对比
              </span>
            ) : null}
            {formatVersion != null ? (
              formatVersion < 3 ? (
                <span className="ui-badge bg-warn/15 text-warn">
                  <AlertTriangle size={11} /> v{formatVersion} 旧版需重训
                </span>
              ) : (
                <span className="ui-badge bg-model/12 text-model">v{formatVersion}</span>
              )
            ) : null}
          </div>

          <div className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-muted">
            <span>
              判定阈值 <span className="font-mono tabular-nums text-ink">{model.decision_threshold.toFixed(3)}</span>
            </span>
            <span>
              Platt T <span className="font-mono tabular-nums text-ink">{model.temperature.toFixed(2)}</span>
            </span>
            <span>
              偏置 b <span className="font-mono tabular-nums text-ink">{formatSigned(bias)}</span>
            </span>
          </div>

          <div className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs">
            <span className="inline-flex items-baseline gap-1.5">
              <span className="text-muted">PR-AUC</span>
              <span className="font-mono font-semibold tabular-nums text-accent">{prAuc}</span>
            </span>
            <span className="inline-flex items-baseline gap-1.5">
              <span className="text-muted">ROC-AUC</span>
              <span className="font-mono tabular-nums text-ink">{rocAuc}</span>
            </span>
            <span className="inline-flex items-baseline gap-1.5">
              <span className="text-muted">Val Loss</span>
              <span className="font-mono tabular-nums text-ink">{valLoss}</span>
            </span>
            <span className="inline-flex items-baseline gap-1.5">
              <span className="text-muted">Cal LogLoss</span>
              <span className="font-mono tabular-nums text-ink">{calLogLoss}</span>
            </span>
            <span className="inline-flex items-baseline gap-1.5">
              <span className="text-muted">ECE</span>
              <span className="font-mono tabular-nums text-ink">{ece}</span>
            </span>
            <span className="inline-flex items-baseline gap-1.5">
              <span className="text-muted">Precision</span>
              <span className="font-mono tabular-nums text-ink">{precision}</span>
            </span>
            <span className="inline-flex items-baseline gap-1.5">
              <span className="text-muted">Recall</span>
              <span className="font-mono tabular-nums text-ink">{recall}</span>
            </span>
          </div>

          {hygienePills.length > 0 ? (
            <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-subtle">
              {hygienePills.map((pill) => (
                <span key={pill.label}>
                  {pill.label}: <span className="font-mono text-muted">{pill.value}</span>
                </span>
              ))}
            </div>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-2 lg:max-w-[22rem] lg:justify-end">
          <a
            href={modelsApi.downloadBundleUrl(model.id)}
            className="ui-btn-secondary px-3 text-xs"
          >
            <Download size={14} /> 下载模型包
          </a>
          <button
            type="button"
            onClick={onTestInSandbox}
            className="ui-btn-secondary px-3 text-xs"
          >
            <FlaskConical size={14} /> 在线实测
          </button>

          {model.status === 'candidate' ? (
            <>
              <button
                type="button"
                aria-pressed={isComparing}
                className={`px-3 text-xs ${
                  isComparing
                    ? 'ui-btn-secondary border-accent/50 text-accent'
                    : 'ui-btn-secondary'
                }`}
                onClick={onCompare}
              >
                <GitCompare size={14} /> {isComparing ? '查看对比' : '对比评估'}
              </button>
              <button
                type="button"
                disabled={busy}
                className="ui-btn-primary px-3 text-xs"
                onClick={() => onActivate(false)}
              >
                <CheckCircle2 size={14} /> 正式发布
              </button>

              {pendingAction === 'force' ? (
                <div
                  role="group"
                  aria-label="确认强制上线"
                  className="flex flex-wrap items-center gap-2"
                >
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onActivate(true)}
                    className="ui-btn-primary px-3 text-xs"
                  >
                    确认强制上线
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onRequestConfirm(null)}
                    className="ui-btn-secondary px-3 text-xs"
                  >
                    取消
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  disabled={busy}
                  className="ui-btn-secondary px-3 text-xs"
                  onClick={() => onRequestConfirm('force')}
                >
                  强制上线
                </button>
              )}

              {pendingAction === 'reject' ? (
                <div
                  role="group"
                  aria-label="确认拒绝该候选"
                  className="flex flex-wrap items-center gap-2"
                >
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onReject()}
                    className="ui-btn-danger px-3 text-xs"
                  >
                    确认拒绝
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onRequestConfirm(null)}
                    className="ui-btn-secondary px-3 text-xs"
                  >
                    取消
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  disabled={busy}
                  className="ui-btn-danger px-3 text-xs"
                  onClick={() => onRequestConfirm('reject')}
                >
                  拒绝该候选
                </button>
              )}
            </>
          ) : null}
          {model.status === 'archived' ? (
            pendingAction === 'rollback' ? (
              <div
                role="group"
                aria-label="确认回滚到此版本"
                className="flex flex-wrap items-center gap-2"
              >
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onRollback()}
                  className="ui-btn-primary px-3 text-xs"
                >
                  <RotateCcw size={13} /> 确认回滚
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onRequestConfirm(null)}
                  className="ui-btn-secondary px-3 text-xs"
                >
                  取消
                </button>
              </div>
            ) : (
              <button
                type="button"
                disabled={busy}
                className="ui-btn-secondary px-3 text-xs"
                onClick={() => onRequestConfirm('rollback')}
              >
                <RotateCcw size={14} /> 回滚到此版本
              </button>
            )
          ) : null}
          {model.status === 'active' ? (
            <span className="inline-flex min-h-11 items-center gap-1.5 text-xs font-medium text-jade">
              <CheckCircle2 size={15} /> 正在提供线上预测服务
            </span>
          ) : null}
        </div>
      </div>

      {diagnosticArtifacts.length > 0 ? (
        <div className="flex flex-wrap items-center gap-2 border-t border-line pt-3.5">
          <span className="mr-1 inline-flex items-center gap-1 text-xs text-subtle">
            <FileSpreadsheet size={13} /> 诊断产物
          </span>
          {diagnosticArtifacts.map((name) => {
            const meta = ARTIFACT_META[name]
            const label = meta?.label ?? name
            const openInline = Boolean(meta?.inline)
            return (
              <a
                key={name}
                href={modelsApi.artifactUrl(model.id, name)}
                target={openInline ? '_blank' : undefined}
                rel={openInline ? 'noreferrer' : undefined}
                className="inline-flex min-h-9 items-center gap-1 rounded-lg border border-line bg-canvas px-2.5 text-xs font-medium text-muted transition-colors hover:border-line-strong hover:text-ink"
              >
                <Download size={11} />
                {label}
              </a>
            )
          })}
        </div>
      ) : null}
    </article>
  )
}

const COMPARISON_METRICS: Array<{ label: string; key: string; higherIsBetter: boolean }> = [
  { label: 'PR-AUC', key: 'pr_auc', higherIsBetter: true },
  { label: 'ROC-AUC', key: 'roc_auc', higherIsBetter: true },
  { label: 'Val Loss', key: 'loss', higherIsBetter: false },
  { label: 'Cal LogLoss', key: 'log_loss', higherIsBetter: false },
  { label: 'ECE (校准误差)', key: 'ece', higherIsBetter: false },
  { label: 'Brier Score', key: 'brier', higherIsBetter: false },
  { label: 'Precision', key: 'precision', higherIsBetter: true },
  { label: 'Recall', key: 'recall', higherIsBetter: true },
]

function MetricBlock({
  title,
  model,
  baselineModel,
  isCandidate,
}: {
  title: string
  model: ModelRead | null
  baselineModel?: ModelRead | null
  isCandidate?: boolean
}) {
  const formatVersion = model ? readFormatVersion(model) : null
  const bias = model ? readCalibrationBias(model) : 0
  const hygiene = model ? buildHygienePills(model) : []

  return (
    <div className="min-w-0 space-y-3 p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-sm font-semibold text-ink">
        <span className="min-w-0 break-all">{title}</span>
        <div className="flex shrink-0 items-center gap-1.5">
          {formatVersion != null ? (
            <span
              className={`ui-badge ${
                formatVersion < 3 ? 'bg-warn/15 text-warn' : 'bg-model/12 text-model'
              }`}
            >
              v{formatVersion}
            </span>
          ) : null}
          {isCandidate ? (
            <span className="ui-badge bg-accent font-semibold text-accent-ink">评估目标</span>
          ) : null}
        </div>
      </div>
      {model ? (
        <div className="space-y-0 text-xs">
          {COMPARISON_METRICS.map((item) => {
            const val = metric(model, item.key)
            const candNum = isCandidate ? readMetricNumber(model, item.key) : null
            const baseNum = isCandidate && baselineModel ? readMetricNumber(baselineModel, item.key) : null
            const hasDelta = candNum != null && baseNum != null
            const diff = hasDelta ? candNum - baseNum : 0
            const isFlat = Math.abs(diff) < 0.00005
            const isImproved = !isFlat && (item.higherIsBetter ? diff > 0 : diff < 0)
            const deltaText = isFlat
              ? 'Δ 0.0000'
              : `Δ ${diff > 0 ? '+' : ''}${diff.toFixed(4)}`
            const deltaTone = isFlat
              ? 'bg-elevated text-muted'
              : isImproved
                ? 'bg-jade/15 text-jade'
                : 'bg-danger/15 text-danger'

            return (
              <div
                key={item.key}
                className="flex items-center justify-between gap-2 border-b border-line py-2"
              >
                <span className="shrink-0 text-muted">{item.label}</span>
                <span className="flex flex-wrap items-center justify-end gap-1.5 font-mono font-medium tabular-nums text-ink">
                  {hasDelta ? (
                    <span className={`rounded px-1.5 py-0.5 font-sans text-[11px] font-medium ${deltaTone}`}>
                      {deltaText}
                    </span>
                  ) : null}
                  <span>{val}</span>
                </span>
              </div>
            )
          })}
          <div className="flex justify-between border-b border-line py-2">
            <span className="text-muted">判定阈值</span>
            <span className="font-mono font-medium tabular-nums text-ink">
              {model.decision_threshold.toFixed(3)}
            </span>
          </div>
          <div className="flex flex-wrap justify-between gap-x-3 gap-y-1 border-b border-line py-2">
            <span className="text-muted">Platt 温度 T / 偏置 b</span>
            <span className="font-mono font-medium tabular-nums text-ink">
              T={model.temperature.toFixed(2)} / b={formatSigned(bias)}
            </span>
          </div>
          {hygiene.map((pill) => (
            <div key={pill.label} className="flex flex-wrap justify-between gap-2 border-t border-line py-2">
              <span className="text-muted">{pill.label}</span>
              <span className="font-mono font-medium text-model">{pill.value}</span>
            </div>
          ))}
        </div>
      ) : (
        <div className="py-6 text-center text-xs text-subtle">暂无可对比的模型数据</div>
      )}
    </div>
  )
}

const METRIC_KEY_ALIASES: Record<string, string[]> = {
  brier: ['brier', 'brier_score'],
  loss: ['loss', 'val_loss'],
}

function readMetricNumber(model: ModelRead, key: string): number | null {
  const keys = METRIC_KEY_ALIASES[key] ?? [key]
  for (const candidateKey of keys) {
    const top = model.metrics?.[candidateKey]
    if (typeof top === 'number' && Number.isFinite(top)) return top
    const valSplit = model.metrics?.validation?.[candidateKey]
    if (typeof valSplit === 'number' && Number.isFinite(valSplit)) return valSplit
    const extSplit = model.metrics?.external_test?.[candidateKey]
    if (typeof extSplit === 'number' && Number.isFinite(extSplit)) return extSplit
  }
  return null
}

function metric(model: ModelRead, key: string): string {
  const value = readMetricNumber(model, key)
  return value != null ? value.toFixed(4) : '—'
}

function readCalibrationBias(model: ModelRead): number {
  if (typeof model.calibration_bias === 'number' && Number.isFinite(model.calibration_bias)) {
    return model.calibration_bias
  }
  const fromMetrics = model.metrics?.calibration_bias
  if (typeof fromMetrics === 'number' && Number.isFinite(fromMetrics)) {
    return fromMetrics
  }
  return 0
}

function readFormatVersion(model: ModelRead): number | null {
  if (typeof model.format_version === 'number' && Number.isFinite(model.format_version)) {
    return model.format_version
  }
  const fromMetrics = model.metrics?.format_version
  if (typeof fromMetrics === 'number' && Number.isFinite(fromMetrics)) {
    return fromMetrics
  }
  return null
}

function formatSigned(value: number): string {
  const normalized = Object.is(value, -0) ? 0 : value
  return `${normalized >= 0 ? '+' : ''}${normalized.toFixed(3)}`
}

function buildHygienePills(model: ModelRead): Array<{ label: string; value: string }> {
  const pills: Array<{ label: string; value: string }> = []
  const nf = model.metrics?.noise_filter
  if (nf && typeof nf === 'object') {
    const removed = typeof nf.removed_count === 'number' ? nf.removed_count : null
    const suspected = typeof nf.suspected_count === 'number' ? nf.suspected_count : null
    const rate = typeof nf.suspected_rate === 'number' ? nf.suspected_rate : null
    if (removed != null || suspected != null || nf.enabled) {
      let text = `${removed ?? suspected ?? 0}`
      if (removed != null && suspected != null && removed !== suspected) {
        text = `${removed} / 疑似 ${suspected}`
      }
      if (rate != null) {
        text += ` (${(rate * 100).toFixed(1)}%)`
      }
      pills.push({ label: 'OOF 筛除错标', value: text })
    }
  }
  if (typeof model.metrics?.dynamic_high_loss_count === 'number') {
    pills.push({ label: '动态高损裁剪', value: String(model.metrics.dynamic_high_loss_count) })
  }
  if (typeof model.metrics?.validation_error_count === 'number') {
    pills.push({ label: '验证错分', value: String(model.metrics.validation_error_count) })
  }
  if (typeof model.metrics?.external_test_error_count === 'number') {
    pills.push({ label: '外测错分', value: String(model.metrics.external_test_error_count) })
  }
  return pills
}

function readDiagnosticArtifacts(model: ModelRead): string[] {
  const raw =
    Array.isArray(model.artifact_files) && model.artifact_files.length > 0
      ? model.artifact_files
      : Array.isArray(model.metrics?.artifact_files)
        ? model.metrics.artifact_files
        : []
  return raw.filter((name): name is string => typeof name === 'string' && name !== 'best_model.pth')
}

function StatusPill({ status }: { status: string }) {
  const meta = MODEL_STATUS_META[status] ?? {
    label: status,
    badgeClass: 'bg-elevated text-muted',
  }
  return <span className={`ui-badge ${meta.badgeClass}`}>{meta.label}</span>
}
