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
      <div className="border-b border-line/80 pb-5">
        <div className="eyebrow flex items-center gap-1.5">
          <Database size={12} className="text-teal" />
          RELEASE MANAGEMENT
        </div>
        <h1 className="page-heading mt-1 text-3xl font-extrabold text-ink">模型版本库</h1>
        <p className="mt-1.5 text-sm text-muted">包含全量架构产物与候选发布对比，保障准确率 (PR-AUC / Precision / Recall)</p>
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
          <div className="rounded-2xl border border-line/80 bg-panel py-16 text-center text-muted shadow-subtle">
            <p className="text-base font-bold text-ink">暂无模型版本记录</p>
            <p className="mt-2 text-xs">请在训练管理页面触发训练任务或导入产物。</p>
          </div>
        ) : null}
      </div>

      {comparison.data ? (
        <section className="rounded-2xl border border-line/80 bg-panel p-6 shadow-subtle space-y-4">
          <div className="flex items-center gap-2 border-b border-line/80 pb-3">
            <GitCompare size={18} className="text-teal" />
            <h2 className="text-base font-bold text-ink">候选模型评估对比</h2>
          </div>
          <div className="grid divide-y divide-line/80 overflow-hidden rounded-xl border border-line/80 bg-canvas/40 md:grid-cols-2 md:divide-x md:divide-y-0">
            <MetricBlock title={`候选 ${comparison.data.candidate.version}`} model={comparison.data.candidate} isCandidate />
            <MetricBlock title={comparison.data.active ? `当前线上 ${comparison.data.active.version}` : '当前线上：无活跃模型'} model={comparison.data.active} />
          </div>
          {comparison.data.warnings.length ? (
            <div className="rounded-xl border border-amber-500/20 bg-amber-500/10 p-3.5 text-xs text-amber-800 space-y-1">
              <div className="font-bold flex items-center gap-1.5 mb-1">
                <ShieldAlert size={14} /> 评估警告提示
              </div>
              {comparison.data.warnings.map((item) => (
                <li key={item} className="ml-4">{item}</li>
              ))}
            </div>
          ) : null}
          {comparison.data.hard_blocks.length ? (
            <div className="rounded-xl border border-like/20 bg-like-soft p-3.5 text-xs text-like space-y-1">
              <div className="font-bold flex items-center gap-1.5 mb-1">
                <ShieldAlert size={14} /> 拦截拦截原因
              </div>
              {comparison.data.hard_blocks.map((item) => (
                <li key={item} className="ml-4">{item}</li>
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
    <article className="rounded-2xl border border-line/80 bg-panel p-5 shadow-subtle transition-all duration-200 hover:border-line">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-bold text-ink">{model.version}</h2>
            <StatusPill status={model.status} />
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-muted font-medium">
            <span className="rounded-md bg-canvas px-2.5 py-1 border border-line/60">
              判定阈值: {model.decision_threshold.toFixed(3)}
            </span>
            <span className="rounded-md bg-canvas px-2.5 py-1 border border-line/60">
              Softmax 温度: {model.temperature.toFixed(2)}
            </span>
          </div>
          <div className="mt-3 flex flex-wrap gap-2 text-xs font-semibold">
            <span className="rounded-lg bg-teal-soft/80 px-2.5 py-1 text-teal border border-teal/20">
              PR-AUC {prAuc}
            </span>
            <span className="rounded-lg bg-canvas px-2.5 py-1 text-ink border border-line/60">
              Precision {precision}
            </span>
            <span className="rounded-lg bg-canvas px-2.5 py-1 text-ink border border-line/60">
              Recall {recall}
            </span>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {model.status === 'candidate' ? (
            <>
              <button type="button" className="quiet-button text-xs font-semibold inline-flex items-center gap-1" onClick={onCompare}>
                <GitCompare size={14} /> 对比评估
              </button>
              <button
                type="button"
                disabled={busy}
                className="primary-button text-xs font-semibold inline-flex items-center gap-1 disabled:opacity-50"
                onClick={() => onActivate(false)}
              >
                <CheckCircle2 size={14} /> 正式发布
              </button>
              <button
                type="button"
                disabled={busy}
                className="quiet-button text-xs font-semibold disabled:opacity-50"
                onClick={() => onActivate(true)}
              >
                强制上线
              </button>
              <button
                type="button"
                disabled={busy}
                className="quiet-button text-xs font-semibold text-like hover:bg-like-soft hover:border-like/40 disabled:opacity-50"
                onClick={onReject}
              >
                拒绝该候选
              </button>
            </>
          ) : null}
          {model.status === 'archived' ? (
            <button
              type="button"
              disabled={busy}
              className="quiet-button text-xs font-semibold inline-flex items-center gap-1 disabled:opacity-50"
              onClick={onRollback}
            >
              <RotateCcw size={14} /> 回滚到此版本
            </button>
          ) : null}
          {model.status === 'active' ? (
            <span className="inline-flex items-center gap-1 rounded-full bg-teal-soft px-3.5 py-1 text-xs font-bold text-teal border border-teal/30">
              <CheckCircle2 size={14} /> 正在提供线上预测服务
            </span>
          ) : null}
        </div>
      </div>
    </article>
  )
}

function MetricBlock({ title, model, isCandidate }: { title: string; model: ModelRead | null; isCandidate?: boolean }) {
  return (
    <div className="p-4 space-y-2">
      <div className="font-bold text-sm text-ink flex items-center justify-between">
        <span>{title}</span>
        {isCandidate && <span className="text-[0.68rem] bg-teal-soft text-teal px-2 py-0.5 rounded-full">评估目标</span>}
      </div>
      {model ? (
        <div className="space-y-1.5 text-xs text-muted">
          <div className="flex justify-between border-b border-line/40 py-1">
            <span>PR-AUC Metric</span>
            <span className="font-mono font-bold text-ink">{metric(model, 'pr_auc')}</span>
          </div>
          <div className="flex justify-between border-b border-line/40 py-1">
            <span>Precision</span>
            <span className="font-mono font-bold text-ink">{metric(model, 'precision')}</span>
          </div>
          <div className="flex justify-between py-1">
            <span>Recall</span>
            <span className="font-mono font-bold text-ink">{metric(model, 'recall')}</span>
          </div>
        </div>
      ) : (
        <div className="py-4 text-center text-xs text-muted">— 暂无数据 —</div>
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
      ? 'bg-teal-soft text-teal border border-teal/30 font-bold'
      : status === 'candidate'
        ? 'bg-amber-500/10 text-amber-600 border border-amber-500/30 font-bold'
        : 'bg-canvas text-muted border border-line/60'
  return <span className={`rounded-full px-2.5 py-0.5 text-xs ${tone}`}>{status}</span>
}

