import { useQuery } from '@tanstack/react-query'
import { healthApi, jobsApi } from '../api/endpoints'
import { BookmarkCheck, Activity, Cpu, CheckCircle2, AlertCircle, RefreshCw } from 'lucide-react'

export function CrawlerPage() {
  const jobs = useQuery({ queryKey: ['jobs'], queryFn: jobsApi.list, refetchInterval: 5000 })
  const stats = useQuery({ queryKey: ['job-stats'], queryFn: jobsApi.stats, refetchInterval: 3000 })
  const worker = useQuery({ queryKey: ['health-worker'], queryFn: healthApi.worker, refetchInterval: 5000 })

  const s = stats.data
  const scored = s?.scored_contents ?? 0
  const total = s?.contents_total ?? 0
  const pct = total > 0 ? Math.min(100, Math.round((scored / total) * 100)) : 0
  const remaining = (s?.predict_pending ?? 0) + (s?.predict_running ?? 0)

  return (
    <div className="space-y-8 pb-16">
      <div className="border-b border-line/80 pb-5">
        <div className="eyebrow flex items-center gap-1.5">
          <BookmarkCheck size={12} className="text-teal" />
          BACKGROUND TASKS
        </div>
        <h1 className="page-heading mt-1 text-3xl font-extrabold text-ink">任务与抓取状态</h1>
        <p className="mt-1.5 text-sm text-muted">监控离线推断计算、Worker 节点运行心跳与异步后台 Jobs</p>
      </div>

      <section className="rounded-2xl border border-line/80 bg-panel p-6 shadow-subtle space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-base font-bold text-ink flex items-center gap-2">
              <Cpu size={18} className="text-teal" /> 模型推理计算进度
            </h2>
            <p className="mt-1 text-xs text-muted">
              活跃模型: <strong className="text-ink">{s?.active_model_version || '无'}</strong> · 已预测 {scored} / {total} 项
              {remaining > 0 ? ` · 队列排队中 ${remaining}` : ''}
            </p>
          </div>
          <div className="text-3xl font-extrabold tabular-nums text-teal">{pct}%</div>
        </div>

        <div className="h-3 overflow-hidden rounded-full bg-canvas border border-line/40">
          <div className="h-full rounded-full bg-teal transition-all duration-500" style={{ width: `${pct}%` }} />
        </div>

        <div className="grid grid-cols-2 gap-3 text-xs text-muted sm:grid-cols-4 font-medium pt-1">
          <div className="rounded-xl border border-line/60 bg-canvas/60 p-3 text-center">
            <div className="text-[0.68rem] text-muted uppercase">成功完成</div>
            <div className="mt-1 text-base font-bold text-teal">{s?.predict_succeeded ?? '—'}</div>
          </div>
          <div className="rounded-xl border border-line/60 bg-canvas/60 p-3 text-center">
            <div className="text-[0.68rem] text-muted uppercase">正在运行</div>
            <div className="mt-1 text-base font-bold text-ink">{s?.predict_running ?? '—'}</div>
          </div>
          <div className="rounded-xl border border-line/60 bg-canvas/60 p-3 text-center">
            <div className="text-[0.68rem] text-muted uppercase">排队等待</div>
            <div className="mt-1 text-base font-bold text-muted">{s?.predict_pending ?? '—'}</div>
          </div>
          <div className="rounded-xl border border-line/60 bg-canvas/60 p-3 text-center">
            <div className="text-[0.68rem] text-muted uppercase">预测失败</div>
            <div className="mt-1 text-base font-bold text-like">{s?.predict_failed ?? '—'}</div>
          </div>
        </div>

        {remaining === 0 && total > 0 && scored > 0 ? (
          <div className="flex items-center gap-2 rounded-xl bg-teal-soft p-3 text-xs font-semibold text-teal border border-teal/20">
            <CheckCircle2 size={16} /> 当前队列已全部推断完成。新抓取内容将实时自动入队列处理。
          </div>
        ) : null}

        {total > 0 && scored === 0 && remaining === 0 ? (
          <div className="flex items-center gap-2 rounded-xl bg-like-soft p-3 text-xs font-semibold text-like border border-like/20">
            <AlertCircle size={16} /> 尚无打分任务。可在终端命令行运行：<code className="font-mono text-ink bg-panel px-2 py-0.5 rounded">python -m platform_app.requeue_predictions</code>
          </div>
        ) : null}
      </section>

      <section className="rounded-2xl border border-line/80 bg-panel p-6 shadow-subtle space-y-4">
        <h2 className="text-base font-bold text-ink flex items-center gap-2">
          <Activity size={18} className="text-teal" /> Worker 节点心跳 (Heartbeat)
        </h2>
        <div className="space-y-2.5">
          {(worker.data?.workers ?? []).map((row) => (
            <div key={row.worker_id} className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-line/60 bg-canvas/60 p-3 text-xs">
              <div className="flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-teal animate-pulse" />
                <span className="font-mono font-bold text-ink">{row.worker_id}</span>
                <span className="rounded-md bg-panel px-2 py-0.5 text-muted border border-line/60">模型 {row.model_version || '—'}</span>
              </div>
              <div className="text-muted font-mono">{new Date(row.last_seen_at).toLocaleString('zh-CN')}</div>
            </div>
          ))}
          {!worker.isLoading && (worker.data?.workers.length ?? 0) === 0 ? (
            <div className="py-6 text-center text-xs text-muted">
              暂无 Worker 活跃节点。请在后端运行: <code className="font-mono text-ink">python -m platform_app.worker</code>
            </div>
          ) : null}
        </div>
      </section>

      <section className="rounded-2xl border border-line/80 bg-panel p-6 shadow-subtle space-y-4">
        <div className="flex items-center justify-between border-b border-line/80 pb-3">
          <h2 className="text-base font-bold text-ink">最近后台 Job 调度历史</h2>
          <span className="text-xs text-muted font-medium flex items-center gap-1">
            <RefreshCw size={12} className="animate-spin" /> 每 5 秒自动刷新
          </span>
        </div>
        <div className="divide-y divide-line/80">
          {(jobs.data ?? []).map((job) => (
            <div key={job.id} className="py-3.5 first:pt-0 last:pb-0">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <span className="font-bold text-ink">{job.job_type}</span>
                  <span className={`rounded-full px-2.5 py-0.5 text-[0.7rem] font-bold ${
                    job.status === 'succeeded' ? 'bg-teal-soft text-teal border border-teal/20' : 'bg-canvas text-muted border border-line/60'
                  }`}>
                    {job.status}
                  </span>
                  <span className="text-muted font-mono text-[0.68rem]">重试: {job.attempts}</span>
                </div>
                <div className="text-muted text-[0.68rem]">{new Date(job.created_at).toLocaleString('zh-CN')}</div>
              </div>
              {job.last_error ? (
                <div className="mt-2 rounded-xl bg-slate-950 p-3 text-[0.72rem] font-mono text-rose-400 overflow-x-auto">
                  {job.last_error}
                </div>
              ) : null}
            </div>
          ))}
          {!jobs.isLoading && (jobs.data?.length ?? 0) === 0 ? (
            <div className="py-10 text-center text-xs text-muted">暂无 Job 记录。</div>
          ) : null}
        </div>
      </section>
    </div>
  )
}

