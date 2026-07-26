import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { labelsApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import { useToast } from '../components/Toast'
import { History, RotateCcw, Heart, ThumbsDown, FileText } from 'lucide-react'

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
      <div className="border-b border-line/80 pb-5">
        <div className="eyebrow flex items-center gap-1.5">
          <History size={12} className="text-teal" />
          ANNOTATION AUDIT LOG
        </div>
        <h1 className="page-heading mt-1 text-3xl font-extrabold text-ink">人工标签历史</h1>
        <p className="mt-1.5 text-sm text-muted">包含明确标注记录审计与可撤销溯源（跳过操作不入库）</p>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <Stat label="审计历史记录" value={String(items.length)} icon={<FileText size={18} className="text-teal" />} />
        <Stat label="明确喜欢 (Positive)" value={String(likes)} icon={<Heart size={18} className="text-like" />} />
        <Stat label="明确不喜欢 (Negative)" value={String(dislikes)} icon={<ThumbsDown size={18} className="text-dislike" />} />
      </div>

      <div className="rounded-2xl border border-line/80 bg-panel p-6 shadow-subtle space-y-4">
        <h2 className="text-base font-bold text-ink border-b border-line/80 pb-3">标注操作审计追踪</h2>
        <div className="divide-y divide-line/80">
          {items.map((item) => (
            <div key={item.id} className="flex flex-wrap items-center justify-between gap-3 py-3.5 first:pt-0 last:pb-0">
              <div>
                <div className="flex items-center gap-2 text-xs font-semibold">
                  <span className={`rounded-full px-2.5 py-0.5 font-bold ${
                    item.source === 'undo'
                      ? 'bg-canvas text-muted border border-line/60'
                      : item.label === 1
                      ? 'bg-like-soft text-like border border-like/20'
                      : 'bg-canvas text-ink border border-line/60'
                  }`}>
                    {item.source === 'undo'
                      ? item.label === -1 ? '撤销 (恢复未标注)' : `撤销 (恢复${item.label === 1 ? '喜欢' : '不喜欢'})`
                      : item.label === 1 ? '喜欢' : '不喜欢'}
                  </span>
                  <span className="text-muted font-mono text-[0.68rem]">来源: {item.source}</span>
                </div>
                <div className="mt-1.5 text-xs text-muted font-medium flex flex-wrap gap-2">
                  <span>资源 ID: <code className="font-mono text-ink">{item.content_id.slice(0, 10)}...</code></span>
                  <span>·</span>
                  <span>{new Date(item.created_at).toLocaleString('zh-CN')}</span>
                  {item.model_version ? <span>· 模型 {item.model_version}</span> : null}
                  {item.probability_at_label != null ? <span>· 预测分 p={item.probability_at_label.toFixed(3)}</span> : null}
                </div>
              </div>

              {item.source !== 'undo' && latestByContent.get(item.content_id) === item.id ? (
                <button
                  type="button"
                  className="quiet-button text-xs font-semibold inline-flex items-center gap-1.5"
                  disabled={undo.isPending}
                  onClick={() => undo.mutate(item.id)}
                >
                  <RotateCcw size={13} /> 撤销
                </button>
              ) : null}
            </div>
          ))}
          {!history.isLoading && items.length === 0 ? (
            <div className="py-12 text-center text-xs text-muted">暂无标签记录。</div>
          ) : null}
        </div>
      </div>
    </div>
  )
}

function Stat({ label, value, icon }: { label: string; value: string; icon: React.ReactNode }) {
  return (
    <div className="rounded-2xl border border-line/80 bg-panel p-5 shadow-subtle flex items-center justify-between">
      <div>
        <div className="text-xs font-semibold text-muted uppercase">{label}</div>
        <div className="mt-1 text-2xl font-extrabold text-ink tabular-nums">{value}</div>
      </div>
      <div className="rounded-xl bg-canvas p-3 border border-line/60">{icon}</div>
    </div>
  )
}

