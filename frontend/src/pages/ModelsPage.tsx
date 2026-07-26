import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { modelsApi, trainingApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import type { ModelRead } from '../api/types'
import { useToast } from '../components/Toast'
import { useState } from 'react'
import { Database, GitCompare, CheckCircle2, ShieldAlert, RotateCcw } from 'lucide-react'

export function ModelsPage() {
  const queryClient = useQueryClient()
  const { push } = useToast()
  const [comparisonId, setComparisonId] = useState<string | null>(null)

  const models = useQuery({ queryKey: ['models'], queryFn: modelsApi.list })
  const comparison = useQuery({
    queryKey: ['comparison', comparisonId],
    queryFn: () => trainingApi.comparison(comparisonId!),
    enabled: Boolean(comparisonId),
  })

  const invalidate = () => {
    void queryClient.invalidateQueries({ queryKey: ['models'] })
  }

  const activate = useMutation({
    mutationFn: ({ id, force }: { id: string; force?: boolean }) => modelsApi.activate(id, force),
    onSuccess: (model) => {
      push({ message: `已发布 ${model.version}` })
      invalidate()
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '发布失败' }),
  })

  const reject = useMutation({
    mutationFn: (id: string) => modelsApi.reject(id),
    onSuccess: () => {
      push({ message: '已拒绝候选版本' })
      invalidate()
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '操作失败' }),
  })

  const rollback = useMutation({
    mutationFn: (id: string) => modelsApi.rollback(id),
    onSuccess: (model) => {
      push({ message: `已回滚到 ${model.version}` })
      invalidate()
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '回滚失败' }),
  })

  const list = models.data ?? []

  return (
    <div className="space-y-8 pb-16">
      <div className="border-b border-white/60 pb-5">
        <div className="eyebrow flex items-center gap-1.5 text-[#5B4EFF]">
          <Database size={13} className="text-[#5B4EFF]" />
          RELEASE MANAGEMENT
        </div>
        <h1 className="page-heading mt-1 text-3xl md:text-4xl font-extrabold text-slate-900">模型版本库</h1>
        <p className="mt-1.5 text-sm text-slate-600 font-medium">包含全量架构产物与候选发布对比，保障准确率 (PR-AUC / Precision / Recall)</p>
      </div>

      <div className="space-y-4">
        {list.map((model) => (
          <ModelCard
            key={model.id}
            model={model}
            onCompare={() => setComparisonId(model.id)}
            onActivate={(force) => activate.mutate({ id: model.id, force })}
            onReject={() => reject.mutate(model.id)}
            onRollback={() => rollback.mutate(model.id)}
            busy={activate.isPending || reject.isPending || rollback.isPending}
          />
        ))}
        {!models.isLoading && list.length === 0 ? (
          <div className="glass-card py-16 text-center text-slate-500 font-medium">
            <p className="text-base font-bold text-slate-900">暂无模型版本记录</p>
            <p className="mt-2 text-xs">请在训练管理页面触发训练任务或导入产物。</p>
          </div>
        ) : null}
      </div>

      {comparison.data ? (
        <section className="glass-card p-6 md:p-8 space-y-5">
          <div className="flex items-center gap-2.5 border-b border-slate-200/80 pb-4">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#5B4EFF]/15 text-[#5B4EFF]">
              <GitCompare size={18} />
            </div>
            <h2 className="text-lg font-extrabold text-slate-900">候选模型评估对比</h2>
          </div>
          <div className="grid divide-y divide-slate-200/80 overflow-hidden rounded-3xl border border-white/90 bg-white/60 md:grid-cols-2 md:divide-x md:divide-y-0 shadow-xs">
            <MetricBlock title={`候选 ${comparison.data.candidate.version}`} model={comparison.data.candidate} isCandidate />
            <MetricBlock title={comparison.data.active ? `当前线上 ${comparison.data.active.version}` : '当前线上：无活跃模型'} model={comparison.data.active} />
          </div>
          {comparison.data.warnings.length ? (
            <div className="rounded-2xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs font-bold text-amber-800 space-y-1 backdrop-blur-md">
              <div className="flex items-center gap-2 text-sm mb-1.5">
                <ShieldAlert size={16} /> 评估警告提示
              </div>
              {comparison.data.warnings.map((item) => (
                <li key={item} className="ml-4 font-semibold">{item}</li>
              ))}
            </div>
          ) : null}
          {comparison.data.hard_blocks.length ? (
            <div className="rounded-2xl border border-rose-200 bg-rose-500/10 p-4 text-xs font-bold text-rose-700 space-y-1 backdrop-blur-md">
              <div className="flex items-center gap-2 text-sm mb-1.5">
                <ShieldAlert size={16} /> 拦截原因提示
              </div>
              {comparison.data.hard_blocks.map((item) => (
                <li key={item} className="ml-4 font-semibold">{item}</li>
              ))}
            </div>
          ) : null}
        </section>
      ) : null}
    </div>
  )
}

function ModelCard({
  model,
  onCompare,
  onActivate,
  onReject,
  onRollback,
  busy,
}: {
  model: ModelRead
  onCompare: () => void
  onActivate: (force?: boolean) => void
  onReject: () => void
  onRollback: () => void
  busy: boolean
}) {
  const prAuc = metric(model, 'pr_auc')
  const precision = metric(model, 'precision')
  const recall = metric(model, 'recall')

  return (
    <article className="glass-card p-6 transition-all duration-300">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-3">
            <h2 className="text-xl font-extrabold text-slate-900 tracking-tight">{model.version}</h2>
            <StatusPill status={model.status} />
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-2.5 text-xs text-slate-600 font-bold">
            <span className="rounded-full bg-white/90 px-3.5 py-1 border border-white/90 shadow-xs">
              判定阈值: {model.decision_threshold.toFixed(3)}
            </span>
            <span className="rounded-full bg-white/90 px-3.5 py-1 border border-white/90 shadow-xs">
              Softmax 温度: {model.temperature.toFixed(2)}
            </span>
          </div>
          <div className="mt-3.5 flex flex-wrap gap-2.5 text-xs font-extrabold">
            <span className="rounded-full bg-[#5B4EFF] px-4 py-1 text-white shadow-[0_4px_12px_rgba(91,78,255,0.35)]">
              PR-AUC {prAuc}
            </span>
            <span className="rounded-full bg-white px-3.5 py-1 text-slate-800 border border-slate-200/80 shadow-xs">
              Precision {precision}
            </span>
            <span className="rounded-full bg-white px-3.5 py-1 text-slate-800 border border-slate-200/80 shadow-xs">
              Recall {recall}
            </span>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          {model.status === 'candidate' ? (
            <>
              <button type="button" className="quiet-button text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-4 py-2" onClick={onCompare}>
                <GitCompare size={15} /> 对比评估
              </button>
              <button
                type="button"
                disabled={busy}
                className="primary-button text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-5 py-2 disabled:opacity-50"
                onClick={() => onActivate(false)}
              >
                <CheckCircle2 size={15} /> 正式发布
              </button>
              <button
                type="button"
                disabled={busy}
                className="quiet-button text-xs font-bold rounded-full px-4 py-2 disabled:opacity-50"
                onClick={() => onActivate(true)}
              >
                强制上线
              </button>
              <button
                type="button"
                disabled={busy}
                className="quiet-button text-xs font-bold text-rose-600 hover:bg-rose-50 hover:border-rose-200 border-transparent rounded-full px-4 py-2 disabled:opacity-50"
                onClick={() => onReject()}
              >
                拒绝该候选
              </button>
            </>
          ) : null}
          {model.status === 'archived' ? (
            <button
              type="button"
              disabled={busy}
              className="quiet-button text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-4 py-2 disabled:opacity-50"
              onClick={onRollback}
            >
              <RotateCcw size={14} /> 回滚到此版本
            </button>
          ) : null}
          {model.status === 'active' ? (
            <span className="inline-flex items-center gap-2 rounded-full bg-[#5B4EFF] px-4 py-1.5 text-xs font-extrabold text-white shadow-[0_4px_14px_rgba(91,78,255,0.4)]">
              <CheckCircle2 size={15} /> 正在提供线上预测服务
            </span>
          ) : null}
        </div>
      </div>
    </article>
  )
}

function MetricBlock({ title, model, isCandidate }: { title: string; model: ModelRead | null; isCandidate?: boolean }) {
  return (
    <div className="p-6 space-y-3">
      <div className="font-extrabold text-sm text-slate-900 flex items-center justify-between">
        <span>{title}</span>
        {isCandidate && <span className="text-[0.68rem] font-bold bg-[#5B4EFF] text-white px-3 py-0.5 rounded-full shadow-xs">评估目标</span>}
      </div>
      {model ? (
        <div className="space-y-2 text-xs font-semibold text-slate-600">
          <div className="flex justify-between border-b border-slate-200/60 py-1.5">
            <span>PR-AUC Metric</span>
            <span className="font-mono font-bold text-slate-900">{metric(model, 'pr_auc')}</span>
          </div>
          <div className="flex justify-between border-b border-slate-200/60 py-1.5">
            <span>Precision</span>
            <span className="font-mono font-bold text-slate-900">{metric(model, 'precision')}</span>
          </div>
          <div className="flex justify-between py-1.5">
            <span>Recall</span>
            <span className="font-mono font-bold text-slate-900">{metric(model, 'recall')}</span>
          </div>
        </div>
      ) : (
        <div className="py-6 text-center text-xs font-medium text-slate-400">— 暂无数据 —</div>
      )}
    </div>
  )
}

function metric(model: ModelRead, key: string): string {
  const value = model.metrics?.[key]
  return typeof value === 'number' ? value.toFixed(4) : '—'
}

function StatusPill({ status }: { status: string }) {
  const tone =
    status === 'active'
      ? 'bg-[#5B4EFF] text-white font-extrabold shadow-[0_4px_12px_rgba(91,78,255,0.35)]'
      : status === 'candidate'
        ? 'bg-amber-500 text-white font-extrabold shadow-sm'
        : 'bg-slate-200/80 text-slate-700 font-bold border border-slate-300/60'
  return <span className={`rounded-full px-3 py-0.5 text-xs ${tone}`}>{status}</span>
}


