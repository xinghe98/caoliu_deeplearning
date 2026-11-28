import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Database,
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

const MODEL_STATUS_META: Record<string, { label: string; pillClass: string }> = {
  active: {
    label: '线上活跃',
    pillClass: 'bg-[#5B4EFF] text-white font-extrabold shadow-[0_4px_12px_rgba(91,78,255,0.35)]',
  },
  candidate: {
    label: '候选待发',
    pillClass: 'bg-amber-500/15 text-amber-800 font-extrabold border border-amber-300/80',
  },
  archived: {
    label: '历史归档',
    pillClass: 'bg-slate-200/80 text-slate-700 font-bold border border-slate-300/60',
  },
  rejected: {
    label: '已拒绝',
    pillClass: 'bg-rose-500/12 text-rose-700 font-bold border border-rose-200',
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
    <div className="space-y-8 pb-16">
      <div className="border-b border-white/60 pb-5">
        <div className="eyebrow flex items-center gap-1.5 text-[#5B4EFF]">
          <Database size={13} className="text-[#5B4EFF]" />
          RELEASE MANAGEMENT
        </div>
        <h1 className="page-heading mt-1 text-3xl md:text-4xl font-extrabold text-slate-900">模型版本库</h1>
        <p className="mt-1.5 text-sm text-slate-600 font-medium">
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
          className="flex flex-wrap items-center justify-between gap-3 rounded-3xl border border-rose-200 bg-rose-500/10 p-5 text-xs font-bold text-rose-700"
        >
          <div className="flex items-center gap-2.5">
            <AlertTriangle size={18} className="shrink-0 text-rose-600" />
            <span>
              {models.error instanceof HttpError
                ? `加载模型版本库失败：${models.error.detail}`
                : '加载模型版本库失败，请检查网络连接后重试。'}
            </span>
          </div>
          <button
            type="button"
            onClick={() => void models.refetch()}
            className="quiet-button min-h-11 inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-bold"
          >
            <RefreshCw size={14} className={models.isFetching ? 'animate-spin' : ''} />
            重试加载
          </button>
        </div>
      ) : null}

      <div className="space-y-4">
        {models.isLoading ? (
          <>
            {[0, 1].map((idx) => (
              <div
                key={idx}
                aria-busy="true"
                aria-label="正在加载模型版本卡片"
                className="glass-card p-6 space-y-4 animate-pulse"
              >
                <div className="flex flex-wrap items-start justify-between gap-4">
                  <div className="space-y-3 flex-1 min-w-0">
                    <div className="flex items-center gap-2.5">
                      <div className="h-6 w-40 rounded-full bg-slate-200/90" />
                      <div className="h-5 w-20 rounded-full bg-slate-200/80" />
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <div className="h-6 w-28 rounded-full bg-slate-200/70" />
                      <div className="h-6 w-28 rounded-full bg-slate-200/70" />
                      <div className="h-6 w-28 rounded-full bg-slate-200/70" />
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <div className="h-6 w-24 rounded-full bg-slate-200/80" />
                      <div className="h-6 w-24 rounded-full bg-slate-200/70" />
                      <div className="h-6 w-24 rounded-full bg-slate-200/70" />
                      <div className="h-6 w-24 rounded-full bg-slate-200/70" />
                    </div>
                  </div>
                  <div className="flex gap-2">
                    <div className="h-10 w-28 rounded-full bg-slate-200/80" />
                    <div className="h-10 w-24 rounded-full bg-slate-200/80" />
                  </div>
                </div>
              </div>
            ))}
          </>
        ) : null}

        {list.map((model) => (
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
        ))}
        {!models.isLoading && !models.isError && list.length === 0 ? (
          <div className="glass-card py-16 text-center text-slate-500 font-medium">
            <p className="text-base font-bold text-slate-900">暂无模型版本记录</p>
            <p className="mt-2 text-xs">请在训练管理页面导出快照训练或上传候选产物包。</p>
          </div>
        ) : null}
      </div>

      {comparisonId ? (
        <section ref={comparisonRef} className="glass-card p-6 md:p-8 space-y-5">
          <div className="flex items-center justify-between gap-2.5 border-b border-slate-200/80 pb-4">
            <div className="flex flex-wrap items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#5B4EFF]/15 text-[#5B4EFF]">
                <GitCompare size={18} />
              </div>
              <h2 className="text-lg font-extrabold text-slate-900">候选模型评估对比</h2>
              {comparison.isFetching ? (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-[#EEECFF] px-3 py-0.5 text-xs font-bold text-[#5B4EFF]">
                  <RefreshCw size={12} className="animate-spin" />
                  正在同步指标
                </span>
              ) : null}
            </div>
            <button
              type="button"
              onClick={() => setComparisonId(null)}
              className="grid min-h-11 min-w-11 place-items-center rounded-full text-slate-500 hover:bg-white hover:text-slate-900 transition-colors cursor-pointer"
              aria-label="关闭对比面板"
            >
              <X size={18} />
            </button>
          </div>

          {comparison.isError ? (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-200 bg-rose-500/10 p-4 text-xs font-bold text-rose-700"
            >
              <div className="flex items-center gap-2">
                <AlertTriangle size={16} className="shrink-0" />
                <span>
                  {comparison.error instanceof HttpError
                    ? comparison.error.detail
                    : '获取候选模型对比数据失败，请稍后重试。'}
                </span>
              </div>
              <button
                type="button"
                onClick={() => void comparison.refetch()}
                className="quiet-button min-h-11 inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-bold"
              >
                <RefreshCw size={14} /> 重试对比
              </button>
            </div>
          ) : comparison.isLoading || !comparison.data ? (
            <div
              aria-busy="true"
              aria-label="正在加载候选评估对比"
              className="grid divide-y divide-slate-200/80 overflow-hidden rounded-3xl border border-white/90 bg-white/60 md:grid-cols-2 md:divide-x md:divide-y-0 animate-pulse"
            >
              {[0, 1].map((col) => (
                <div key={col} className="p-6 space-y-3">
                  <div className="h-5 w-44 rounded-full bg-slate-200/90" />
                  {[0, 1, 2, 3, 4, 5].map((row) => (
                    <div key={row} className="flex justify-between py-1.5">
                      <div className="h-4 w-24 rounded bg-slate-200/75" />
                      <div className="h-4 w-20 rounded bg-slate-200/85" />
                    </div>
                  ))}
                </div>
              ))}
            </div>
          ) : (
            <>
              <div
                className={`grid divide-y divide-slate-200/80 overflow-hidden rounded-3xl border border-white/90 bg-white/60 md:grid-cols-2 md:divide-x md:divide-y-0 shadow-xs transition-opacity ${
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
                <div className="rounded-2xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs font-bold text-amber-800 space-y-1.5 backdrop-blur-md">
                  <div className="flex items-center gap-2 text-sm">
                    <ShieldAlert size={16} /> 评估警告提示
                  </div>
                  <ul className="list-disc pl-5 space-y-1">
                    {comparison.data.warnings.map((item) => (
                      <li key={item} className="font-semibold">
                        {item}
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}
              {comparison.data.hard_blocks.length ? (
                <div className="rounded-2xl border border-rose-200 bg-rose-500/10 p-4 text-xs font-bold text-rose-700 space-y-1.5 backdrop-blur-md">
                  <div className="flex items-center gap-2 text-sm">
                    <ShieldAlert size={16} /> 拦截原因提示
                  </div>
                  <ul className="list-disc pl-5 space-y-1">
                    {comparison.data.hard_blocks.map((item) => (
                      <li key={item} className="font-semibold">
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
    <section ref={sectionRef} className="glass-card p-6 md:p-8 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200/80 pb-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-full bg-[#5B4EFF]/15 text-[#5B4EFF]">
            <FlaskConical size={18} />
          </div>
          <div>
            <h2 className="text-lg font-extrabold text-slate-900">在线推理实测</h2>
            <p className="text-xs text-slate-500 font-semibold">
              上传 1–8 张预览图与可选标题，直接实测线上或候选 v3 模型的 Platt 校准打分表现
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="text-xs font-bold text-slate-600" htmlFor="sandbox-model-select">
            目标模型：
          </label>
          <select
            id="sandbox-model-select"
            value={selectedVersion}
            onChange={(e) => onSelectVersion(e.target.value)}
            className="min-h-11 rounded-full border border-white/90 bg-white/85 px-4 py-1.5 text-xs font-extrabold text-slate-900 shadow-xs outline-none focus:border-[#5B4EFF]"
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

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-7 space-y-3.5">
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
            className="min-h-11 w-full rounded-full border border-white/90 bg-white/85 px-4 text-xs sm:text-sm font-semibold text-slate-900 outline-none shadow-xs placeholder:text-slate-400 focus:border-[#5B4EFF] focus:bg-white"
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
            className={`cursor-pointer rounded-3xl border-2 border-dashed p-5 text-center transition-all focus-visible:outline-2 focus-visible:outline-[#5B4EFF] focus-visible:outline-offset-3 ${
              dragging
                ? 'border-[#5B4EFF] bg-[#5B4EFF]/10'
                : 'border-slate-300/80 bg-white/60 hover:border-[#5B4EFF]/60 hover:bg-white/80'
            }`}
          >
            <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-full bg-[#5B4EFF]/12 text-[#5B4EFF]">
              <Upload size={18} />
            </div>
            <p className="mt-2 text-xs sm:text-sm font-extrabold text-slate-800">
              拖拽预览图到此处，或点击选择图片（已选 {previews.length} / 8 张）
            </p>
            <p className="mt-1 text-[0.7rem] font-medium text-slate-500">
              支持 JPG / PNG / GIF / WEBP · 单张最大 10MB
            </p>
          </div>

          {previews.length > 0 ? (
            <div className="space-y-2.5">
              <div className="grid grid-cols-4 sm:grid-cols-8 gap-2">
                {previews.map((item, idx) => (
                  <div
                    key={item.id}
                    className="group relative aspect-square overflow-hidden rounded-2xl border border-white/90 bg-slate-900 shadow-xs"
                  >
                    <img src={item.url} alt={`预览 ${idx + 1}`} className="h-full w-full object-cover" />
                    <button
                      type="button"
                      aria-label={`移除图片 ${idx + 1}`}
                      onClick={(e) => {
                        e.stopPropagation()
                        removePreview(item.id)
                      }}
                      className="absolute top-1 right-1 grid h-7 w-7 min-h-7 min-w-7 place-items-center rounded-full border border-white/40 bg-slate-950/85 text-white shadow-sm hover:bg-rose-600 hover:border-rose-300 transition-colors cursor-pointer"
                    >
                      <X size={14} />
                    </button>
                  </div>
                ))}
              </div>
              <div className="flex flex-wrap items-center gap-2.5 pt-1">
                <button
                  type="button"
                  disabled={previews.length === 0 || predictMutation.isPending}
                  onClick={() => predictMutation.mutate()}
                  className="primary-button min-h-11 text-xs font-bold inline-flex items-center gap-2 rounded-full px-6 py-2.5 disabled:opacity-50"
                >
                  <Sparkles size={15} />
                  {predictMutation.isPending ? '模型校准推理中...' : '开始在线推理'}
                </button>
                <button
                  type="button"
                  disabled={predictMutation.isPending}
                  onClick={clearPreviews}
                  className="quiet-button min-h-11 text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-4 py-2 disabled:opacity-50"
                >
                  <X size={14} /> 清空图片
                </button>
              </div>
            </div>
          ) : null}
        </div>

        <div className="lg:col-span-5">
          {result ? (
            <div className="dark-card p-6 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[0.7rem] font-bold uppercase tracking-widest text-indigo-300">
                  CALIBRATED INFERENCE
                </span>
                <span
                  className={`rounded-full px-3.5 py-1 text-xs font-extrabold ${
                    result.prediction === 1
                      ? 'bg-[#5B4EFF] text-white shadow-[0_4px_14px_rgba(91,78,255,0.5)]'
                      : 'bg-white/15 text-slate-200 border border-white/15'
                  }`}
                >
                  判定：{result.label || (result.prediction === 1 ? '好看' : '不好看')}
                </span>
              </div>

              <div className="flex items-baseline justify-between gap-3">
                <div>
                  <div className="text-xs font-semibold text-slate-400">校准偏好概率</div>
                  <div className="mt-1 text-4xl font-extrabold tabular-nums text-white">
                    {(result.probability * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-xs font-semibold text-slate-400">预测置信度</div>
                  <div className="mt-1 text-xl font-extrabold tabular-nums text-indigo-300">
                    {(result.confidence * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="relative h-2.5 overflow-hidden rounded-full bg-white/10">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${
                      result.prediction === 1
                        ? 'bg-gradient-to-r from-[#6C5CE7] to-[#5B4EFF] shadow-[0_0_12px_rgba(91,78,255,0.6)]'
                        : 'bg-amber-400/80'
                    }`}
                    style={{ width: `${Math.min(100, Math.max(0, result.probability * 100))}%` }}
                  />
                </div>
                <div className="flex justify-between text-[0.68rem] font-mono text-slate-400">
                  <span>0%</span>
                  <span>阈值 {(result.decision_threshold * 100).toFixed(1)}%</span>
                  <span>100%</span>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2 pt-1 text-[0.72rem]">
                <div className="rounded-2xl bg-white/8 border border-white/10 px-3 py-2">
                  <div className="text-slate-400">执行模型</div>
                  <div className="mt-0.5 font-mono font-bold text-white truncate">{result.model_version}</div>
                </div>
                <div className="rounded-2xl bg-white/8 border border-white/10 px-3 py-2">
                  <div className="text-slate-400">判定阈值</div>
                  <div className="mt-0.5 font-mono font-bold text-white">{result.decision_threshold.toFixed(3)}</div>
                </div>
                <div className="rounded-2xl bg-white/8 border border-white/10 px-3 py-2">
                  <div className="text-slate-400">Platt 温度 T</div>
                  <div className="mt-0.5 font-mono font-bold text-white">{result.temperature.toFixed(2)}</div>
                </div>
                <div className="rounded-2xl bg-white/8 border border-white/10 px-3 py-2">
                  <div className="text-slate-400">校准偏置 b</div>
                  <div className="mt-0.5 font-mono font-bold text-white">{formatSigned(result.calibration_bias)}</div>
                </div>
              </div>
            </div>
          ) : (
            <div className="rounded-3xl border border-white/90 bg-white/55 p-6 text-center text-xs text-slate-500 space-y-2">
              <p className="font-extrabold text-sm text-slate-800">等待上传实测样本</p>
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
    <article
      className={`glass-card p-6 transition-all duration-300 space-y-4 ${
        isComparing ? 'ring-2 ring-[#5B4EFF]/55 border-[#5B4EFF]/45 bg-white/85' : ''
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-3 min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-xl font-extrabold text-slate-900 tracking-tight break-all">{model.version}</h2>
            <StatusPill status={model.status} />
            {isComparing ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-[#EEECFF] px-3 py-0.5 text-xs font-extrabold text-[#5B4EFF] border border-[#5B4EFF]/30">
                <GitCompare size={12} /> 正在对比
              </span>
            ) : null}
            {formatVersion != null ? (
              formatVersion < 3 ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-3 py-0.5 text-xs font-extrabold text-amber-800 border border-amber-400/50">
                  <AlertTriangle size={12} /> v{formatVersion} 旧版需重训
                </span>
              ) : (
                <span className="rounded-full bg-[#5B4EFF]/15 px-3 py-0.5 text-xs font-extrabold text-[#5B4EFF] border border-[#5B4EFF]/30">
                  v{formatVersion}
                </span>
              )
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600 font-bold">
            <span className="rounded-full bg-white/90 px-3.5 py-1 border border-white/90 shadow-xs">
              判定阈值: {model.decision_threshold.toFixed(3)}
            </span>
            <span className="rounded-full bg-white/90 px-3.5 py-1 border border-white/90 shadow-xs">
              Platt 温度 T: {model.temperature.toFixed(2)}
            </span>
            <span className="rounded-full bg-white/90 px-3.5 py-1 border border-white/90 shadow-xs">
              校准偏置 b: {formatSigned(bias)}
            </span>
          </div>

          <div className="flex flex-wrap gap-2 text-xs font-extrabold">
            <span className="rounded-full bg-[#5B4EFF] px-4 py-1 text-white shadow-[0_4px_12px_rgba(91,78,255,0.35)]">
              PR-AUC {prAuc}
            </span>
            <span className="rounded-full bg-white px-3.5 py-1 text-slate-800 border border-slate-200/80 shadow-xs">
              ROC-AUC {rocAuc}
            </span>
            <span className="rounded-full bg-white px-3.5 py-1 text-slate-800 border border-slate-200/80 shadow-xs">
              Val Loss {valLoss}
            </span>
            <span className="rounded-full bg-white px-3.5 py-1 text-slate-800 border border-slate-200/80 shadow-xs">
              Cal LogLoss {calLogLoss}
            </span>
            <span className="rounded-full bg-white px-3.5 py-1 text-slate-800 border border-slate-200/80 shadow-xs">
              ECE {ece}
            </span>
            <span className="rounded-full bg-white px-3.5 py-1 text-slate-800 border border-slate-200/80 shadow-xs">
              Precision {precision}
            </span>
            <span className="rounded-full bg-white px-3.5 py-1 text-slate-800 border border-slate-200/80 shadow-xs">
              Recall {recall}
            </span>
          </div>

          {hygienePills.length > 0 ? (
            <div className="flex flex-wrap items-center gap-2 text-[0.72rem] font-bold">
              {hygienePills.map((pill) => (
                <span
                  key={pill.label}
                  className="rounded-full bg-[#EEECFF] px-3 py-0.5 text-[#5B4EFF] border border-[#5B4EFF]/25"
                >
                  {pill.label}: {pill.value}
                </span>
              ))}
            </div>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <a
            href={modelsApi.downloadBundleUrl(model.id)}
            className="quiet-button min-h-11 text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-4 py-2"
          >
            <Download size={14} /> 下载模型包
          </a>
          <button
            type="button"
            onClick={onTestInSandbox}
            className="quiet-button min-h-11 text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-4 py-2"
          >
            <FlaskConical size={14} /> 在线实测
          </button>

          {model.status === 'candidate' ? (
            <>
              <button
                type="button"
                aria-pressed={isComparing}
                className={`quiet-button min-h-11 text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-4 py-2 ${
                  isComparing ? 'border-[#5B4EFF] bg-[#EEECFF] text-[#5B4EFF]' : ''
                }`}
                onClick={onCompare}
              >
                <GitCompare size={15} /> {isComparing ? '查看对比' : '对比评估'}
              </button>
              <button
                type="button"
                disabled={busy}
                className="primary-button min-h-11 text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-5 py-2 disabled:opacity-50"
                onClick={() => onActivate(false)}
              >
                <CheckCircle2 size={15} /> 正式发布
              </button>

              {pendingAction === 'force' ? (
                <div
                  role="group"
                  aria-label="确认强制上线"
                  className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-500/10 p-1"
                >
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onActivate(true)}
                    className="min-h-9 rounded-full bg-amber-600 hover:bg-amber-700 px-3.5 py-1.5 text-xs font-extrabold text-white transition-colors cursor-pointer disabled:opacity-50"
                  >
                    确认强制上线
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onRequestConfirm(null)}
                    className="min-h-9 rounded-full bg-white/90 hover:bg-white px-3 py-1.5 text-xs font-bold text-slate-700 transition-colors cursor-pointer disabled:opacity-50"
                  >
                    取消
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  disabled={busy}
                  className="quiet-button min-h-11 text-xs font-bold rounded-full px-4 py-2 disabled:opacity-50"
                  onClick={() => onRequestConfirm('force')}
                >
                  强制上线
                </button>
              )}

              {pendingAction === 'reject' ? (
                <div
                  role="group"
                  aria-label="确认拒绝该候选"
                  className="inline-flex items-center gap-1.5 rounded-full border border-rose-200 bg-rose-500/10 p-1"
                >
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onReject()}
                    className="min-h-9 rounded-full bg-rose-600 hover:bg-rose-700 px-3.5 py-1.5 text-xs font-extrabold text-white transition-colors cursor-pointer disabled:opacity-50"
                  >
                    确认拒绝
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onRequestConfirm(null)}
                    className="min-h-9 rounded-full bg-white/90 hover:bg-white px-3 py-1.5 text-xs font-bold text-slate-700 transition-colors cursor-pointer disabled:opacity-50"
                  >
                    取消
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  disabled={busy}
                  className="quiet-button min-h-11 text-xs font-bold text-rose-600 hover:bg-rose-50 hover:border-rose-200 border-transparent rounded-full px-4 py-2 disabled:opacity-50"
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
                className="inline-flex items-center gap-1.5 rounded-full border border-[#5B4EFF]/35 bg-[#EEECFF]/80 p-1"
              >
                <button
                  type="button"
                  disabled={busy}
                  onClick={onRollback}
                  className="min-h-9 inline-flex items-center gap-1 rounded-full bg-[#5B4EFF] hover:bg-[#483AE7] px-3.5 py-1.5 text-xs font-extrabold text-white transition-colors cursor-pointer disabled:opacity-50"
                >
                  <RotateCcw size={13} /> 确认回滚
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onRequestConfirm(null)}
                  className="min-h-9 rounded-full bg-white/90 hover:bg-white px-3 py-1.5 text-xs font-bold text-slate-700 transition-colors cursor-pointer disabled:opacity-50"
                >
                  取消
                </button>
              </div>
            ) : (
              <button
                type="button"
                disabled={busy}
                className="quiet-button min-h-11 text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-4 py-2 disabled:opacity-50"
                onClick={() => onRequestConfirm('rollback')}
              >
                <RotateCcw size={14} /> 回滚到此版本
              </button>
            )
          ) : null}
          {model.status === 'active' ? (
            <span className="inline-flex min-h-11 items-center gap-2 rounded-full bg-[#5B4EFF] px-4 py-2 text-xs font-extrabold text-white shadow-[0_4px_14px_rgba(91,78,255,0.4)]">
              <CheckCircle2 size={15} /> 正在提供线上预测服务
            </span>
          ) : null}
        </div>
      </div>

      {diagnosticArtifacts.length > 0 ? (
        <div className="flex flex-wrap items-center gap-2 border-t border-slate-200/70 pt-3.5">
          <span className="inline-flex items-center gap-1 text-[0.72rem] font-bold text-slate-500 mr-1">
            <FileSpreadsheet size={13} className="text-[#5B4EFF]" /> 诊断产物：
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
                className="inline-flex items-center gap-1 rounded-full border border-white/90 bg-white/80 hover:bg-white hover:border-[#5B4EFF] hover:text-[#5B4EFF] px-3 py-1 text-[0.7rem] font-bold text-slate-700 shadow-xs transition-colors"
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
    <div className="p-6 space-y-3">
      <div className="font-extrabold text-sm text-slate-900 flex flex-wrap items-center justify-between gap-2">
        <span className="break-all">{title}</span>
        <div className="flex items-center gap-1.5">
          {formatVersion != null ? (
            <span
              className={`text-[0.68rem] font-extrabold px-2.5 py-0.5 rounded-full ${
                formatVersion < 3 ? 'bg-amber-500/20 text-amber-800' : 'bg-[#EEECFF] text-[#5B4EFF]'
              }`}
            >
              v{formatVersion}
            </span>
          ) : null}
          {isCandidate ? (
            <span className="text-[0.68rem] font-bold bg-[#5B4EFF] text-white px-3 py-0.5 rounded-full shadow-xs">
              评估目标
            </span>
          ) : null}
        </div>
      </div>
      {model ? (
        <div className="space-y-1.5 text-xs font-semibold text-slate-600">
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
              ? 'bg-slate-200/70 text-slate-600 border border-slate-300/60'
              : isImproved
                ? 'bg-emerald-500/12 text-emerald-700 border border-emerald-200/80'
                : 'bg-rose-500/12 text-rose-700 border border-rose-200/80'

            return (
              <div key={item.key} className="flex items-center justify-between gap-2 border-b border-slate-200/60 py-1.5">
                <span>{item.label}</span>
                <span className="inline-flex items-center gap-1.5 font-mono font-bold text-slate-900">
                  {hasDelta ? (
                    <span className={`rounded-full px-2 py-0.5 text-[0.66rem] font-extrabold ${deltaTone}`}>
                      {deltaText}
                    </span>
                  ) : null}
                  <span>{val}</span>
                </span>
              </div>
            )
          })}
          <div className="flex justify-between border-b border-slate-200/60 py-1.5">
            <span>判定阈值</span>
            <span className="font-mono font-bold text-slate-900">{model.decision_threshold.toFixed(3)}</span>
          </div>
          <div className="flex justify-between border-b border-slate-200/60 py-1.5 last:border-b-0">
            <span>Platt 温度 T / 偏置 b</span>
            <span className="font-mono font-bold text-slate-900">
              T={model.temperature.toFixed(2)} / b={formatSigned(bias)}
            </span>
          </div>
          {hygiene.map((pill) => (
            <div key={pill.label} className="flex justify-between border-t border-slate-200/60 pt-1.5">
              <span>{pill.label}</span>
              <span className="font-mono font-bold text-[#5B4EFF]">{pill.value}</span>
            </div>
          ))}
        </div>
      ) : (
        <div className="py-6 text-center text-xs font-medium text-slate-400">暂无可对比的模型数据</div>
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
    pillClass: 'bg-slate-200/80 text-slate-700 font-bold border border-slate-300/60',
  }
  return <span className={`rounded-full px-3 py-0.5 text-xs ${meta.pillClass}`}>{meta.label}</span>
}


