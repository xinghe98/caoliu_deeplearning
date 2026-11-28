import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { healthApi, jobsApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import { useToast } from '../components/Toast'
import {
  BookmarkCheck,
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
    className: 'bg-emerald-500/15 text-emerald-800 border border-emerald-300/70',
  },
  running: {
    label: '运行中',
    className: 'bg-[#EEECFF] text-[#5B4EFF] border border-[#5B4EFF]/30',
  },
  pending: {
    label: '排队中',
    className: 'bg-slate-200/80 text-slate-700 border border-slate-300/60',
  },
  failed: {
    label: '执行失败',
    className: 'bg-rose-500/15 text-rose-700 border border-rose-200',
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
      dotClass: 'bg-rose-500',
      badgeClass: 'bg-rose-500/15 text-rose-700 border border-rose-200',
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
      dotClass: 'bg-[#5B4EFF] animate-pulse shadow-[0_0_10px_#5B4EFF]',
      badgeClass: 'bg-[#EEECFF] text-[#5B4EFF] border border-[#5B4EFF]/25',
      relativeText: secs < 5 ? '刚刚' : `${secs} 秒前`,
      timestampText,
    }
  }

  if (elapsedMs <= 300_000) {
    const mins = Math.max(1, Math.floor(elapsedMs / 60_000))
    return {
      state: 'delayed',
      label: '响应延迟',
      dotClass: 'bg-amber-500 animate-pulse shadow-[0_0_8px_rgba(245,158,11,0.5)]',
      badgeClass: 'bg-amber-500/15 text-amber-800 border border-amber-300/80',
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
    dotClass: 'bg-rose-500',
    badgeClass: 'bg-rose-500/15 text-rose-700 border border-rose-200',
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
    <div className="space-y-8 pb-16">
      <div className="border-b border-white/60 pb-5">
        <div className="eyebrow flex items-center gap-1.5 text-[#5B4EFF]">
          <BookmarkCheck size={13} className="text-[#5B4EFF]" />
          BACKGROUND TASKS
        </div>
        <h1 className="page-heading mt-1 text-3xl md:text-4xl font-extrabold text-slate-900">任务与抓取状态</h1>
        <p className="mt-1.5 text-sm text-slate-600 font-medium">监控离线推断计算、Worker 节点运行心跳与异步后台任务</p>
      </div>

      {hasError ? (
        <div
          role="alert"
          className="flex flex-wrap items-center justify-between gap-3 rounded-3xl border border-rose-200 bg-rose-500/10 p-5 text-xs font-bold text-rose-700"
        >
          <div className="flex items-center gap-2.5">
            <AlertTriangle size={18} className="shrink-0 text-rose-600" />
            <span>{errorMessage}</span>
          </div>
          <button
            type="button"
            onClick={() => {
              if (stats.isError) void stats.refetch()
              if (jobs.isError) void jobs.refetch()
              if (worker.isError) void worker.refetch()
            }}
            className="quiet-button min-h-11 inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-bold"
          >
            <RefreshCw
              size={14}
              className={stats.isFetching || jobs.isFetching || worker.isFetching ? 'animate-spin' : ''}
            />
            重试加载
          </button>
        </div>
      ) : null}

      <section className="glass-card p-6 md:p-8 space-y-5">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-lg font-extrabold text-slate-900 flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#5B4EFF]/15 text-[#5B4EFF]">
                <Cpu size={18} />
              </div>
              模型推理计算进度
            </h2>
            <p className="mt-1.5 text-xs text-slate-600 font-semibold">
              活跃模型: <strong className="text-slate-900 font-extrabold">{s?.active_model_version || '无'}</strong> · 已预测 {scored} / {total} 项
              {remaining > 0 ? ` · 队列排队中 ${remaining}` : ''}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={requeue.isPending}
              onClick={() => {
                setConfirmFullRequeue(false)
                requeue.mutate(true)
              }}
              className="primary-button min-h-11 text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-4 py-2 disabled:opacity-50"
            >
              <Play size={14} />
              {requeue.isPending && requeue.variables === true ? '正在入队...' : '补齐缺失预测'}
            </button>

            {confirmFullRequeue ? (
              <div
                role="group"
                aria-label="确认全量重算当前模型"
                className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-500/10 p-1"
              >
                <button
                  type="button"
                  disabled={requeue.isPending}
                  onClick={() => requeue.mutate(false)}
                  className="min-h-9 inline-flex items-center gap-1 rounded-full bg-amber-600 hover:bg-amber-700 px-3.5 py-1.5 text-xs font-extrabold text-white transition-colors cursor-pointer disabled:opacity-50"
                >
                  <RotateCcw size={13} />
                  {requeue.isPending && requeue.variables === false ? '重算入队中...' : '确认全量重算？'}
                </button>
                <button
                  type="button"
                  disabled={requeue.isPending}
                  onClick={() => setConfirmFullRequeue(false)}
                  className="min-h-9 rounded-full bg-white/90 hover:bg-white px-3 py-1.5 text-xs font-bold text-slate-700 transition-colors cursor-pointer disabled:opacity-50"
                >
                  取消
                </button>
              </div>
            ) : (
              <button
                type="button"
                disabled={requeue.isPending}
                onClick={() => setConfirmFullRequeue(true)}
                className="quiet-button min-h-11 text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-4 py-2 disabled:opacity-50"
              >
                <RotateCcw size={14} />
                {requeue.isPending && requeue.variables === false ? '重算入队中...' : '全量重算当前模型'}
              </button>
            )}

            <div className="text-3xl sm:text-4xl font-extrabold tabular-nums text-[#5B4EFF] ml-1">{pct}%</div>
          </div>
        </div>

        <div className="h-3 overflow-hidden rounded-full bg-slate-200/60 border border-white/40">
          <div
            className="h-full rounded-full bg-gradient-to-r from-[#6C5CE7] to-[#5B4EFF] transition-all duration-500 shadow-[0_0_15px_rgba(91,78,255,0.4)]"
            style={{ width: `${pct}%` }}
          />
        </div>

        <div className="grid grid-cols-2 gap-3 text-xs font-bold text-slate-600 sm:grid-cols-4 pt-1">
          {[
            { label: '成功完成', value: s?.predict_succeeded, tone: 'text-[#5B4EFF]' },
            { label: '正在运行', value: s?.predict_running, tone: 'text-slate-900' },
            { label: '排队等待', value: s?.predict_pending, tone: 'text-slate-500' },
            { label: '预测失败', value: s?.predict_failed, tone: 'text-rose-600' },
          ].map((card) => (
            <div
              key={card.label}
              className="rounded-2xl border border-white/90 bg-white/70 backdrop-blur-md p-4 text-center shadow-xs"
            >
              <div className="text-[0.68rem] text-slate-500 uppercase tracking-wider">{card.label}</div>
              {stats.isLoading ? (
                <div className="mx-auto mt-2 h-6 w-12 rounded-lg bg-slate-200/80 animate-pulse" />
              ) : (
                <div className={`mt-1.5 text-xl font-extrabold tabular-nums ${card.tone}`}>
                  {card.value ?? '—'}
                </div>
              )}
            </div>
          ))}
        </div>

        {remaining === 0 && total > 0 && scored > 0 ? (
          <div className="flex items-center gap-2 rounded-2xl bg-[#5B4EFF]/15 p-4 text-xs font-bold text-[#5B4EFF] border border-[#5B4EFF]/30">
            <CheckCircle2 size={16} /> 当前队列已全部推断完成。新抓取内容将实时自动入队列处理。
          </div>
        ) : null}

        {total > 0 && scored === 0 && remaining === 0 ? (
          <div className="flex flex-wrap items-center gap-2 rounded-2xl bg-rose-500/10 p-4 text-xs font-bold text-rose-700 border border-rose-200">
            <AlertCircle size={16} /> 当前活跃模型尚无打分记录。可点击上方「补齐缺失预测」按钮，或在终端执行：
            <code className="font-mono text-slate-900 bg-white px-2.5 py-1 rounded-md border border-slate-200 shadow-xs">
              python -m platform_app.requeue_predictions
            </code>
          </div>
        ) : null}
      </section>

      <section className="glass-card p-6 md:p-8 space-y-4">
        <h2 className="text-lg font-extrabold text-slate-900 flex items-center gap-2.5">
          <Activity size={18} className="text-[#5B4EFF]" /> Worker 节点心跳 (Heartbeat)
        </h2>

        {allWorkersOffline ? (
          <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-rose-200 bg-rose-500/10 p-3.5 text-xs font-bold text-rose-700">
            <AlertTriangle size={15} className="shrink-0" />
            <span>
              所有已注册 Worker 心跳均已超时离线，后台推理任务将暂停消费。请重启：
            </span>
            <code className="font-mono text-slate-900 bg-white px-2 py-0.5 rounded border border-slate-200">
              python -m platform_app.worker
            </code>
          </div>
        ) : null}

        <div className="space-y-3">
          {worker.isLoading ? (
            <div
              aria-busy="true"
              aria-label="正在加载 Worker 节点状态"
              className="flex items-center justify-between gap-3 rounded-2xl border border-white/90 bg-white/70 p-4 animate-pulse"
            >
              <div className="flex items-center gap-3">
                <div className="h-2.5 w-2.5 rounded-full bg-slate-300" />
                <div className="h-4 w-36 rounded bg-slate-200/85" />
                <div className="h-5 w-24 rounded-full bg-slate-200/75" />
              </div>
              <div className="h-4 w-36 rounded bg-slate-200/75" />
            </div>
          ) : null}

          {workerRows.map((row) => (
            <div
              key={row.worker_id}
              className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/90 bg-white/70 backdrop-blur-md p-4 text-xs font-semibold shadow-xs"
            >
              <div className="flex flex-wrap items-center gap-2.5 min-w-0">
                <span className={`h-2.5 w-2.5 shrink-0 rounded-full ${row.health.dotClass}`} />
                <span className="font-mono font-extrabold text-slate-900 text-sm break-all">{row.worker_id}</span>
                <span className={`rounded-full px-2.5 py-0.5 text-xs font-extrabold ${row.health.badgeClass}`}>
                  {row.health.label}
                </span>
                <span className="rounded-full bg-white/90 border border-slate-200/80 px-3 py-0.5 text-xs font-bold text-slate-700">
                  模型 {row.model_version || '未加载'}
                </span>
              </div>
              <div className="text-slate-600 text-xs flex flex-wrap items-center gap-1.5">
                <span className="font-bold text-slate-800">{row.health.relativeText}</span>
                <span className="text-slate-400">·</span>
                <span className="font-mono text-slate-500">{row.health.timestampText}</span>
              </div>
            </div>
          ))}
          {!worker.isLoading && !worker.isError && workerRows.length === 0 ? (
            <div className="py-6 text-center text-xs font-medium text-slate-500">
              暂无 Worker 活跃节点。请在后端运行:{' '}
              <code className="font-mono text-slate-900 bg-white px-2 py-0.5 rounded border border-slate-200">
                python -m platform_app.worker
              </code>
            </div>
          ) : null}
        </div>
      </section>

      <section className="glass-card p-6 md:p-8 space-y-4">
        <div className="flex items-center justify-between border-b border-slate-200/80 pb-4">
          <h2 className="text-lg font-extrabold text-slate-900">最近后台任务调度历史</h2>
          <span className="text-xs text-slate-500 font-bold flex items-center gap-1.5">
            <RefreshCw size={13} className={jobs.isFetching ? 'animate-spin text-[#5B4EFF]' : 'text-[#5B4EFF]'} />
            每 5 秒自动刷新
          </span>
        </div>
        <div className="divide-y divide-slate-200/80">
          {jobs.isLoading ? (
            <>
              {[0, 1, 2].map((idx) => (
                <div key={idx} aria-busy="true" className="py-4 first:pt-0 last:pb-0 animate-pulse">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5">
                      <div className="h-4 w-28 rounded bg-slate-200/90" />
                      <div className="h-5 w-16 rounded-full bg-slate-200/80" />
                      <div className="h-4 w-14 rounded bg-slate-200/70" />
                    </div>
                    <div className="h-4 w-32 rounded bg-slate-200/70" />
                  </div>
                </div>
              ))}
            </>
          ) : null}

          {(jobs.data ?? []).map((job) => {
            const jobTypeLabel = JOB_TYPE_LABELS[job.job_type] ?? job.job_type
            const statusMeta = JOB_STATUS_META[job.status] ?? {
              label: job.status,
              className: 'bg-slate-200/80 text-slate-700 border border-slate-300/60',
            }
            const createdDate = parseServerTimestamp(job.created_at)
            const createdLabel = Number.isNaN(createdDate.getTime())
              ? job.created_at
              : createdDate.toLocaleString('zh-CN')

            return (
              <div key={job.id} className="py-4 first:pt-0 last:pb-0">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-bold">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <span className="text-slate-900 font-extrabold text-sm">{jobTypeLabel}</span>
                    <span className={`rounded-full px-3 py-0.5 text-[0.72rem] font-extrabold ${statusMeta.className}`}>
                      {statusMeta.label}
                    </span>
                    <span className="text-slate-500 font-mono text-[0.7rem]">重试: {job.attempts}</span>
                  </div>
                  <div className="text-slate-500 text-[0.7rem] font-mono">{createdLabel}</div>
                </div>
                {job.last_error ? (
                  <div className="mt-3 rounded-2xl dark-card p-4 text-[0.75rem] font-mono text-rose-400 overflow-x-auto">
                    {job.last_error}
                  </div>
                ) : null}
              </div>
            )
          })}
          {!jobs.isLoading && !jobs.isError && (jobs.data?.length ?? 0) === 0 ? (
            <div className="py-10 text-center text-xs font-medium text-slate-500">暂无后台任务记录。</div>
          ) : null}
        </div>
      </section>
    </div>
  )
}


