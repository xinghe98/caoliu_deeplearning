import { Link } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { labelsApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import { useToast } from '../components/Toast'
import { History, RotateCcw, Heart, ThumbsDown, FileText, RefreshCw } from 'lucide-react'

function formatLabelSource(source: string): string {
  switch (source) {
    case 'explicit_web':
      return '网页标注'
    case 'legacy_import':
      return '历史导入'
    case 'undo':
      return '撤销记录'
    default:
      return source || '未知来源'
  }
}

export function LabelsPage() {
  const queryClient = useQueryClient()
  const { push } = useToast()
  const history = useQuery({
    queryKey: ['labels', 'history'],
    queryFn: () => labelsApi.history(),
  })

  const undo = useMutation({
    mutationFn: (eventId: string) => labelsApi.undo(eventId),
    onSuccess: () => {
      push({ message: '已撤销标签操作' })
      void queryClient.invalidateQueries({ queryKey: ['labels'] })
      void queryClient.invalidateQueries({ queryKey: ['feed'] })
      void queryClient.invalidateQueries({ queryKey: ['contents'] })
      void queryClient.invalidateQueries({ queryKey: ['training-status'] })
    },
    onError: (err) => {
      push({ message: err instanceof HttpError ? err.detail : '撤销失败' })
    },
  })

  const items = history.data ?? []
  const decisions = items.filter((item) => item.source !== 'undo')
  const likes = decisions.filter((item) => item.label === 1).length
  const dislikes = decisions.filter((item) => item.label === 0).length
  const latestByContent = new Map<string, string>()
  for (const item of items) {
    if (!latestByContent.has(item.content_id)) latestByContent.set(item.content_id, item.id)
  }

  return (
    <div className="space-y-7 pb-16">
      <div className="border-b border-white/60 pb-5">
        <div className="eyebrow flex items-center gap-1.5 text-[#5B4EFF]">
          <History size={13} className="text-[#5B4EFF]" />
          ANNOTATION AUDIT LOG
        </div>
        <h1 className="page-heading mt-1 text-2xl sm:text-3xl md:text-4xl font-extrabold text-slate-900">人工标签历史</h1>
        <p className="mt-1.5 text-xs sm:text-sm text-slate-600 font-medium">包含明确标注记录审计与可撤销溯源（跳过操作不入库）</p>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Stat
          label="审计历史记录"
          value={history.isLoading ? '—' : String(items.length)}
          loading={history.isLoading}
          icon={<FileText size={20} className="text-[#5B4EFF]" />}
        />
        <Stat
          label="明确喜欢"
          value={history.isLoading ? '—' : String(likes)}
          loading={history.isLoading}
          icon={<Heart size={20} className="text-rose-500" />}
        />
        <Stat
          label="明确不喜欢"
          value={history.isLoading ? '—' : String(dislikes)}
          loading={history.isLoading}
          icon={<ThumbsDown size={20} className="text-slate-800" />}
        />
      </div>

      {history.isError ? (
        <div role="alert" className="flex flex-wrap items-center justify-between gap-4 rounded-3xl border border-rose-200 bg-rose-500/10 p-6 text-rose-700 font-bold backdrop-blur-2xl">
          <div className="text-xs sm:text-sm">
            无法加载标签审计历史：{history.error instanceof HttpError ? history.error.detail : '请检查服务连接后再试。'}
          </div>
          <button
            type="button"
            onClick={() => void history.refetch()}
            className="quiet-button inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-bold"
          >
            <RefreshCw size={14} /> 重新加载
          </button>
        </div>
      ) : null}

      <div className="glass-card p-5 sm:p-6 md:p-8 space-y-5">
        <h2 className="text-base sm:text-lg font-extrabold text-slate-900 border-b border-slate-200/80 pb-4">标注操作审计追踪</h2>

        {history.isLoading ? (
          <LabelsSkeleton />
        ) : !history.isError ? (
          <div className="divide-y divide-slate-200/80">
            {items.map((item) => (
              <div key={item.id} className="flex flex-wrap items-center justify-between gap-3 py-4 first:pt-0 last:pb-0">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2 text-xs font-bold">
                    <span className={`rounded-full px-3 py-1 text-xs font-extrabold shadow-xs ${
                      item.source === 'undo'
                        ? 'bg-slate-200/80 text-slate-600 border border-slate-300/60'
                        : item.label === 1
                        ? 'bg-rose-500/15 text-rose-600 border border-rose-200'
                        : 'bg-slate-900 text-white border border-slate-800'
                    }`}>
                      {item.source === 'undo'
                        ? item.label === -1 ? '撤销 (恢复未标注)' : `撤销 (恢复${item.label === 1 ? '喜欢' : '不喜欢'})`
                        : item.label === 1 ? '喜欢' : '不喜欢'}
                    </span>
                    <span className="rounded-full bg-white/80 border border-white/90 px-2.5 py-0.5 text-[0.7rem] font-semibold text-slate-600">
                      来源：{formatLabelSource(item.source)}
                    </span>
                  </div>
                  <div className="mt-2 text-xs text-slate-600 font-medium flex flex-wrap items-center gap-x-2.5 gap-y-1">
                    <Link
                      to={`/library/${item.content_id}`}
                      className="inline-flex items-center gap-1.5 font-semibold text-[#5B4EFF] hover:underline"
                    >
                      <span>资源 ID: <code className="font-mono text-slate-900 font-bold">{item.content_id.slice(0, 10)}...</code></span>
                      <span>查看该内容 →</span>
                    </Link>
                    <span aria-hidden="true">·</span>
                    <span>{new Date(item.created_at).toLocaleString('zh-CN')}</span>
                    {item.model_version ? <span>· 模型 {item.model_version}</span> : null}
                    {item.probability_at_label != null ? <span>· 标注时预测 {(item.probability_at_label * 100).toFixed(1)}%</span> : null}
                  </div>
                </div>

                {item.source !== 'undo' && latestByContent.get(item.content_id) === item.id ? (
                  <button
                    type="button"
                    className="quiet-button min-h-10 text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-4 py-2"
                    disabled={undo.isPending}
                    onClick={() => undo.mutate(item.id)}
                  >
                    <RotateCcw size={13} /> 撤销
                  </button>
                ) : null}
              </div>
            ))}
            {items.length === 0 ? (
              <div className="py-12 text-center text-xs sm:text-sm font-medium text-slate-500">
                暂无明确标注记录。前往 <Link to="/" className="font-bold text-[#5B4EFF] hover:underline">待筛选推荐</Link> 标注喜欢或不喜欢后将自动记录在此。
              </div>
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  )
}

function Stat({ label, value, loading, icon }: { label: string; value: string; loading?: boolean; icon: React.ReactNode }) {
  return (
    <div className="glass-card p-5 sm:p-6 flex items-center justify-between">
      <div>
        <div className="text-xs font-bold text-slate-500 uppercase tracking-wider">{label}</div>
        {loading ? (
          <div className="mt-2 h-8 w-16 animate-pulse rounded-xl bg-white/80" />
        ) : (
          <div className="mt-1.5 text-3xl font-extrabold text-slate-900 tabular-nums">{value}</div>
        )}
      </div>
      <div className="rounded-2xl bg-white/80 p-3.5 border border-white/90 shadow-sm">{icon}</div>
    </div>
  )
}

function LabelsSkeleton() {
  return (
    <div className="animate-pulse divide-y divide-slate-200/70" aria-label="正在加载标签历史">
      {Array.from({ length: 5 }, (_, index) => (
        <div key={index} className="flex items-center justify-between gap-4 py-4 first:pt-0 last:pb-0">
          <div className="space-y-2.5 flex-1">
            <div className="flex items-center gap-2">
              <div className="h-6 w-16 rounded-full bg-white/80" />
              <div className="h-5 w-24 rounded-full bg-white/70" />
            </div>
            <div className="h-4 w-72 max-w-full rounded-full bg-white/70" />
          </div>
          <div className="h-9 w-20 rounded-full bg-white/75 shrink-0" />
        </div>
      ))}
    </div>
  )
}


