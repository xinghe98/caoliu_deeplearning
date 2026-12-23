import { Link } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { labelsApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import { useToast } from '../components/Toast'
import { RefreshCw, RotateCcw } from 'lucide-react'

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
    <div className="space-y-6 pb-8 sm:space-y-8">
      <div className="border-b border-line pb-4 sm:pb-5">
        <h1 className="text-xl font-semibold tracking-tight text-ink sm:text-2xl">人工标签历史</h1>
        <p className="mt-1 text-xs text-muted sm:text-sm">
          包含明确标注记录审计与可撤销溯源（跳过操作不入库）
        </p>
      </div>

      <div className="grid grid-cols-3 divide-x divide-line rounded-xl border border-line bg-surface py-3.5 sm:py-4">
        <div className="min-w-0 px-2 text-center sm:px-3">
          <div className="text-xs text-muted">审计记录</div>
          {history.isLoading ? (
            <div className="mx-auto mt-1.5 h-7 w-12 animate-pulse rounded bg-elevated" />
          ) : (
            <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-ink sm:text-2xl">
              {items.length}
            </div>
          )}
        </div>
        <div className="min-w-0 px-2 text-center sm:px-3">
          <div className="text-xs text-muted">明确喜欢</div>
          {history.isLoading ? (
            <div className="mx-auto mt-1.5 h-7 w-12 animate-pulse rounded bg-elevated" />
          ) : (
            <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-like sm:text-2xl">
              {likes}
            </div>
          )}
        </div>
        <div className="min-w-0 px-2 text-center sm:px-3">
          <div className="text-xs text-muted">明确不喜欢</div>
          {history.isLoading ? (
            <div className="mx-auto mt-1.5 h-7 w-12 animate-pulse rounded bg-elevated" />
          ) : (
            <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-muted sm:text-2xl">
              {dislikes}
            </div>
          )}
        </div>
      </div>

      {history.isError ? (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-danger/40 bg-danger/10 p-4 text-xs text-danger sm:text-sm"
        >
          <span className="min-w-0 flex-1 break-words">
            无法加载标签审计历史：
            {history.error instanceof HttpError ? history.error.detail : '请检查服务连接后再试。'}
          </span>
          <button
            type="button"
            onClick={() => void history.refetch()}
            className="ui-btn-secondary min-h-11 shrink-0"
          >
            <RefreshCw size={14} /> 重新加载
          </button>
        </div>
      ) : null}

      <div className="ui-panel overflow-hidden">
        <div className="border-b border-line px-4 py-3.5">
          <h2 className="text-sm font-semibold text-ink">标注操作审计追踪</h2>
        </div>

        <div className="divide-y divide-line px-4">
          {history.isLoading ? (
            <LabelsSkeleton />
          ) : !history.isError ? (
            <>
              {items.map((item) => (
                <div
                  key={item.id}
                  className="flex flex-col gap-3 py-4 sm:flex-row sm:items-center sm:justify-between sm:gap-4"
                >
                  <div className="min-w-0 flex-1 space-y-2">
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
                      <span
                        className={`ui-badge ${
                          item.source === 'undo'
                            ? 'bg-elevated text-muted'
                            : item.label === 1
                              ? 'bg-like/12 text-like'
                              : 'bg-elevated text-ink'
                        }`}
                      >
                        {item.source === 'undo'
                          ? item.label === -1
                            ? '撤销 (恢复未标注)'
                            : `撤销 (恢复${item.label === 1 ? '喜欢' : '不喜欢'})`
                          : item.label === 1
                            ? '喜欢'
                            : '不喜欢'}
                      </span>
                      <span className="text-xs text-subtle">
                        来源：{formatLabelSource(item.source)}
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted">
                      <Link
                        to={`/library/${item.content_id}`}
                        className="inline-flex items-center gap-1.5 font-medium text-accent hover:underline"
                      >
                        <span>
                          资源 ID{' '}
                          <code className="font-mono text-ink">{item.content_id.slice(0, 10)}…</code>
                        </span>
                        <span>查看内容</span>
                      </Link>
                      <span className="tabular-nums">
                        {new Date(item.created_at).toLocaleString('zh-CN')}
                      </span>
                      {item.model_version ? (
                        <span className="font-mono text-subtle">模型 {item.model_version}</span>
                      ) : null}
                      {item.probability_at_label != null ? (
                        <span>
                          标注时预测{' '}
                          <span className="font-mono tabular-nums text-model">
                            {(item.probability_at_label * 100).toFixed(1)}%
                          </span>
                        </span>
                      ) : null}
                    </div>
                  </div>

                  {item.source !== 'undo' && latestByContent.get(item.content_id) === item.id ? (
                    <button
                      type="button"
                      className="ui-btn-secondary shrink-0 self-start sm:self-center"
                      disabled={undo.isPending}
                      onClick={() => undo.mutate(item.id)}
                    >
                      <RotateCcw size={14} /> 撤销
                    </button>
                  ) : null}
                </div>
              ))}
              {items.length === 0 ? (
                <div className="py-12 text-center text-sm text-muted">
                  暂无明确标注记录。前往{' '}
                  <Link to="/" className="font-medium text-accent hover:underline">
                    待筛选推荐
                  </Link>{' '}
                  标注喜欢或不喜欢后将自动记录在此。
                </div>
              ) : null}
            </>
          ) : null}
        </div>
      </div>
    </div>
  )
}

function LabelsSkeleton() {
  return (
    <div className="animate-pulse divide-y divide-line" aria-label="正在加载标签历史">
      {Array.from({ length: 5 }, (_, index) => (
        <div
          key={index}
          className="flex flex-col gap-3 py-4 sm:flex-row sm:items-center sm:justify-between sm:gap-4"
        >
          <div className="min-w-0 flex-1 space-y-2.5">
            <div className="flex items-center gap-2">
              <div className="h-5 w-16 rounded-md bg-elevated" />
              <div className="h-4 w-24 rounded bg-elevated" />
            </div>
            <div className="h-4 w-72 max-w-full rounded bg-elevated" />
          </div>
          <div className="h-11 w-20 shrink-0 rounded-xl bg-elevated" />
        </div>
      ))}
    </div>
  )
}
