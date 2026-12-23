import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { healthApi, jobsApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import { useToast } from '../components/Toast'
import {
  Activity,
  Cpu,
  CheckCircle2,
  AlertCircle,
  AlertTriangle,
  RefreshCw,
  Play,
  RotateCcw,
} from 'lucide-react'

const JOB_TYPE_LABELS: Record<string, string> = {
  predict: '模型推理打分',
  export_training_snapshot: '导出训练快照',
}

const JOB_STATUS_META: Record<string, { label: string; className: string }> = {
  succeeded: {
    label: '已完成',
    className: 'bg-jade/12 text-jade',
  },
  running: {
    label: '运行中',
    className: 'bg-model/12 text-model',
  },
  pending: {
    label: '排队中',
    className: 'bg-elevated text-muted',
  },
  failed: {
    label: '执行失败',
    className: 'bg-danger/12 text-danger',
  },
}

function parseServerTimestamp(raw: string): Date {
  const trimmed = raw.trim()
  if (/^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?$/.test(trimmed)) {
    return new Date(`${trimmed.replace(' ', 'T')}Z`)
  }
  return new Date(trimmed)
}

function evaluateWorkerHeartbeat(lastSeenRaw: string): {
  state: 'online' | 'delayed' | 'offline'
  label: string
  dotClass: string
  badgeClass: string
  relativeText: string
  timestampText: string
} {
  const parsed = parseServerTimestamp(lastSeenRaw)
  if (Number.isNaN(parsed.getTime())) {
    return {
      state: 'offline',
      label: '已离线',
      dotClass: 'bg-danger',
      badgeClass: 'bg-danger/12 text-danger',
      relativeText: '时间未知',
      timestampText: lastSeenRaw,
    }
  }

  const timestampText = parsed.toLocaleString('zh-CN')
  const elapsedMs = Math.max(0, Date.now() - parsed.getTime())

  if (elapsedMs <= 60_000) {
    const secs = Math.floor(elapsedMs / 1000)
    return {
      state: 'online',
      label: '在线',
      dotClass: 'bg-jade animate-pulse',
      badgeClass: 'bg-jade/12 text-jade',
      relativeText: secs < 5 ? '刚刚' : `${secs} 秒前`,
      timestampText,
    }
  }

  if (elapsedMs <= 300_000) {
    const mins = Math.max(1, Math.floor(elapsedMs / 60_000))
    return {
      state: 'delayed',
      label: '响应延迟',
      dotClass: 'bg-warn animate-pulse',
      badgeClass: 'bg-warn/12 text-warn',
      relativeText: `${mins} 分钟前`,
      timestampText,
    }
  }

  const mins = Math.floor(elapsedMs / 60_000)
  const hours = Math.floor(elapsedMs / 3_600_000)
  const days = Math.floor(elapsedMs / 86_400_000)
  const relativeText =
    days >= 1 ? `${days} 天前` : hours >= 1 ? `${hours} 小时前` : `${Math.max(5, mins)} 分钟前`

  return {
    state: 'offline',
    label: '已离线',
    dotClass: 'bg-danger',
    badgeClass: 'bg-danger/12 text-danger',
    relativeText,
    timestampText,
  }
}

export function CrawlerPage() {
  const queryClient = useQueryClient()
  const { push } = useToast()
  const [confirmFullRequeue, setConfirmFullRequeue] = useState(false)

  const jobs = useQuery({ queryKey: ['jobs'], queryFn: jobsApi.list, refetchInterval: 5000 })
  const stats = useQuery({ queryKey: ['job-stats'], queryFn: jobsApi.stats, refetchInterval: 3000 })
  const worker = useQuery({ queryKey: ['health-worker'], queryFn: healthApi.worker, refetchInterval: 5000 })

  const requeue = useMutation({
    mutationFn: (onlyMissing: boolean) => jobsApi.requeue(onlyMissing),
    onSuccess: (res) => {
      setConfirmFullRequeue(false)
      push({ message: `已入队 ${res.queued} 条预测任务` })
      void queryClient.invalidateQueries({ queryKey: ['job-stats'] })
      void queryClient.invalidateQueries({ queryKey: ['jobs'] })
      void queryClient.invalidateQueries({ queryKey: ['contents'] })
      void queryClient.invalidateQueries({ queryKey: ['feed'] })
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '触发预测队列失败' }),
  })

  const s = stats.data
  const scored = s?.scored_contents ?? 0
  const total = s?.contents_total ?? 0
  const pct = total > 0 ? Math.min(100, Math.round((scored / total) * 100)) : 0
  const remaining = (s?.predict_pending ?? 0) + (s?.predict_running ?? 0)

  const hasError = stats.isError || jobs.isError || worker.isError
  const errorMessage =
    stats.error instanceof HttpError
      ? stats.error.detail
      : jobs.error instanceof HttpError
        ? jobs.error.detail
        : worker.error instanceof HttpError
          ? worker.error.detail
          : '任务队列或 Worker 状态读取失败，请检查后端连接后重试。'

  const workerRows = (worker.data?.workers ?? []).map((row) => ({
    ...row,
    health: evaluateWorkerHeartbeat(row.last_seen_at),
  }))
  const allWorkersOffline = workerRows.length > 0 && workerRows.every((w) => w.health.state === 'offline')

  return (
    <div className="space-y-6 pb-8 sm:space-y-8">
      <header className="border-b border-line pb-4 sm:pb-5">
        <h1 className="text-xl font-semibold tracking-tight text-ink sm:text-2xl">任务与抓取状态</h1>
        <p className="mt-1 text-xs text-muted sm:text-sm">
          监控离线推断计算、Worker 节点运行心跳与异步后台任务
        </p>
      </header>

      {hasError ? (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-danger/40 bg-danger/10 p-4 text-xs text-danger"
        >
          <div className="flex min-w-0 items-center gap-2.5">
            <AlertTriangle size={16} className="shrink-0" />
            <span className="min-w-0 break-words font-medium">{errorMessage}</span>
          </div>
          <button
            type="button"
            onClick={() => {
              if (stats.isError) void stats.refetch()
              if (jobs.isError) void jobs.refetch()
              if (worker.isError) void worker.refetch()
            }}
            className="ui-btn-secondary shrink-0 text-xs"
          >
            <RefreshCw
              size={14}
              className={stats.isFetching || jobs.isFetching || worker.isFetching ? 'animate-spin' : ''}
            />
            重试加载
          </button>
        </div>
      ) : null}

      <section className="ui-panel space-y-5 p-4 sm:p-6">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div className="min-w-0">
            <h2 className="flex items-center gap-2 text-base font-semibold text-ink">
              <Cpu size={18} className="shrink-0 text-accent" />
              <span>模型推理计算进度</span>
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-muted">
              活跃模型:{' '}
              <strong className="font-mono font-medium break-all text-ink">
                {s?.active_model_version || '无'}
              </strong>{' '}
              · 已预测 <span className="tabular-nums text-ink">{scored}</span> /{' '}
              <span className="tabular-nums text-ink">{total}</span> 项
              {remaining > 0 ? ` · 队列排队中 ${remaining}` : ''}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={requeue.isPending}
              onClick={() => {
                setConfirmFullRequeue(false)
                requeue.mutate(true)
              }}
              className="ui-btn-primary text-xs"
            >
              <Play size={14} />
              <span>{requeue.isPending && requeue.variables === true ? '正在入队...' : '补齐缺失预测'}</span>
            </button>

            {confirmFullRequeue ? (
              <div
                role="group"
                aria-label="确认全量重算当前模型"
                className="flex flex-wrap items-center gap-2"
              >
                <button
                  type="button"
                  disabled={requeue.isPending}
                  onClick={() => requeue.mutate(false)}
                  className="ui-btn-secondary border-warn/50 bg-warn/15 text-xs text-warn hover:bg-warn/25 hover:text-warn"
                >
                  <RotateCcw size={14} />
                  <span>{requeue.isPending && requeue.variables === false ? '重算入队中...' : '确认全量重算？'}</span>
                </button>
                <button
                  type="button"
                  disabled={requeue.isPending}
                  onClick={() => setConfirmFullRequeue(false)}
                  className="ui-btn-secondary min-h-11 text-xs"
                >
                  取消
                </button>
              </div>
            ) : (
              <button
                type="button"
                disabled={requeue.isPending}
                onClick={() => setConfirmFullRequeue(true)}
                className="ui-btn-secondary text-xs"
              >
                <RotateCcw size={14} />
                <span>{requeue.isPending && requeue.variables === false ? '重算入队中...' : '全量重算当前模型'}</span>
              </button>
            )}
          </div>
        </div>

        <div className="space-y-2">
          <div className="flex items-baseline justify-between gap-3">
            <span className="text-xs text-muted">总体完成度</span>
            <div className="font-mono text-xl font-semibold tabular-nums text-ink sm:ml-auto">{pct}%</div>
          </div>
          <div
            className="ui-progress"
            role="progressbar"
            aria-valuenow={pct}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label="模型推理计算进度"
          >
            <span className="ui-progress-fill" style={{ transform: `scaleX(${pct / 100})` }} />
          </div>
        </div>

        <dl className="grid grid-cols-2 gap-x-4 gap-y-4 border-t border-line pt-4 sm:grid-cols-4">
          {[
            { label: '成功完成', value: s?.predict_succeeded, tone: 'text-ink' },
            {
              label: '正在运行',
              value: s?.predict_running,
              tone: (s?.predict_running ?? 0) > 0 ? 'text-model' : 'text-ink',
            },
            { label: '排队等待', value: s?.predict_pending, tone: 'text-muted' },
            {
              label: '预测失败',
              value: s?.predict_failed,
              tone: (s?.predict_failed ?? 0) > 0 ? 'text-danger' : 'text-ink',
            },
          ].map((card) => (
            <div key={card.label} className="min-w-0">
              <dt className="text-xs text-muted">{card.label}</dt>
              {stats.isLoading ? (
                <dd className="mt-1.5 h-6 w-12 animate-pulse rounded bg-elevated" />
              ) : (
                <dd className={`mt-1 font-mono text-lg font-semibold tabular-nums sm:text-xl ${card.tone}`}>
                  {card.value ?? '—'}
                </dd>
              )}
            </div>
          ))}
        </dl>

        {remaining === 0 && total > 0 && scored > 0 ? (
          <div className="flex items-center gap-2 rounded-lg bg-jade/10 px-3 py-2.5 text-xs font-medium text-jade">
            <CheckCircle2 size={15} className="shrink-0" />
            <span>当前队列已全部推断完成。新抓取内容将实时自动入队列处理。</span>
          </div>
        ) : null}

        {total > 0 && scored === 0 && remaining === 0 ? (
          <div className="flex flex-wrap items-center gap-2 rounded-lg border border-danger/30 bg-danger/10 p-3 text-xs text-danger">
            <AlertCircle size={15} className="shrink-0" />
            <span>当前活跃模型尚无打分记录。可点击上方「补齐缺失预测」按钮，或在终端执行：</span>
            <code className="max-w-full break-all rounded border border-line bg-canvas px-2 py-0.5 font-mono text-ink">
              python -m platform_app.requeue_predictions
            </code>
          </div>
        ) : null}
      </section>

      <section className="ui-panel space-y-4 p-4 sm:p-6">
        <h2 className="flex items-center gap-2 text-base font-semibold text-ink">
          <Activity size={18} className="shrink-0 text-accent" />
          <span>Worker 节点心跳</span>
        </h2>

        {allWorkersOffline ? (
          <div className="flex flex-wrap items-center gap-2 rounded-lg border border-warn/35 bg-warn/10 p-3.5 text-xs text-warn">
            <AlertTriangle size={15} className="shrink-0" />
            <span>所有已注册 Worker 心跳均已超时离线，后台推理任务将暂停消费。请重启：</span>
            <code className="max-w-full break-all rounded border border-line bg-canvas px-2 py-0.5 font-mono text-ink">
              python -m platform_app.worker
            </code>
          </div>
        ) : null}

        <div className="divide-y divide-line">
          {worker.isLoading ? (
            <div
              aria-busy="true"
              aria-label="正在加载 Worker 节点状态"
              className="flex flex-wrap items-center justify-between gap-3 py-3 animate-pulse"
            >
              <div className="flex flex-wrap items-center gap-2.5">
                <div className="h-2 w-2 rounded-full bg-elevated" />
                <div className="h-4 w-32 rounded bg-elevated" />
                <div className="h-5 w-14 rounded-md bg-elevated" />
              </div>
              <div className="h-4 w-32 rounded bg-elevated" />
            </div>
          ) : null}

          {workerRows.map((row) => (
            <div
              key={row.worker_id}
              className="flex flex-wrap items-center justify-between gap-2 py-3.5 first:pt-0 last:pb-0"
            >
              <div className="flex min-w-0 flex-wrap items-center gap-2.5">
                <span className={`h-2 w-2 shrink-0 rounded-full ${row.health.dotClass}`} />
                <span className="font-mono text-sm font-semibold break-all text-ink">{row.worker_id}</span>
                <span className={`ui-badge ${row.health.badgeClass}`}>{row.health.label}</span>
                <span className="text-xs text-muted">
                  模型 <span className="font-mono break-all text-ink">{row.model_version || '未加载'}</span>
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-x-2 text-xs text-muted">
                <span className="font-medium text-ink">{row.health.relativeText}</span>
                <span aria-hidden="true" className="text-subtle">
                  ·
                </span>
                <span className="font-mono text-subtle">{row.health.timestampText}</span>
              </div>
            </div>
          ))}
          {!worker.isLoading && !worker.isError && workerRows.length === 0 ? (
            <div className="py-4 text-center text-xs leading-relaxed text-subtle">
              暂无 Worker 活跃节点。请在后端运行:{' '}
              <code className="inline-block max-w-full break-all rounded border border-line bg-canvas px-2 py-0.5 font-mono text-ink">
                python -m platform_app.worker
              </code>
            </div>
          ) : null}
        </div>
      </section>

      <section className="ui-panel p-4 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3">
          <h2 className="text-base font-semibold text-ink">最近后台任务调度历史</h2>
          <span className="flex items-center gap-1.5 text-xs text-muted">
            <RefreshCw size={13} className={`text-accent ${jobs.isFetching ? 'animate-spin' : ''}`} />
            每 5 秒自动刷新
          </span>
        </div>
        <div className="divide-y divide-line">
          {jobs.isLoading ? (
            <>
              {[0, 1, 2].map((idx) => (
                <div key={idx} aria-busy="true" className="py-4 first:pt-3 last:pb-0 animate-pulse">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5">
                      <div className="h-4 w-28 rounded bg-elevated" />
                      <div className="h-5 w-16 rounded-md bg-elevated" />
                      <div className="h-4 w-14 rounded bg-elevated" />
                    </div>
                    <div className="h-4 w-32 rounded bg-elevated" />
                  </div>
                </div>
              ))}
            </>
          ) : null}

          {(jobs.data ?? []).map((job) => {
            const jobTypeLabel = JOB_TYPE_LABELS[job.job_type] ?? job.job_type
            const statusMeta = JOB_STATUS_META[job.status] ?? {
              label: job.status,
              className: 'bg-elevated text-muted',
            }
            const createdDate = parseServerTimestamp(job.created_at)
            const createdLabel = Number.isNaN(createdDate.getTime())
              ? job.created_at
              : createdDate.toLocaleString('zh-CN')

            return (
              <div key={job.id} className="min-w-0 py-4 first:pt-3 last:pb-0">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex min-w-0 flex-wrap items-center gap-2">
                    <span className="text-sm font-medium text-ink">{jobTypeLabel}</span>
                    <span className={`ui-badge ${statusMeta.className}`}>{statusMeta.label}</span>
                    <span className="font-mono text-xs text-muted">重试: {job.attempts}</span>
                  </div>
                  <div className="font-mono text-xs text-subtle">{createdLabel}</div>
                </div>
                {job.last_error ? (
                  <pre className="mt-2.5 max-w-full overflow-x-auto whitespace-pre-wrap break-all rounded-lg border border-line bg-canvas p-3 font-mono text-xs leading-relaxed text-danger">
                    {job.last_error}
                  </pre>
                ) : null}
              </div>
            )
          })}
          {!jobs.isLoading && !jobs.isError && (jobs.data?.length ?? 0) === 0 ? (
            <div className="py-8 text-center text-xs text-subtle">暂无后台任务记录。</div>
          ) : null}
        </div>
      </section>
    </div>
  )
}
