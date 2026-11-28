import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { healthApi, jobsApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import { useToast } from '../components/Toast'
import { BookmarkCheck, Activity, Cpu, CheckCircle2, AlertCircle, RefreshCw, Play, RotateCcw } from 'lucide-react'

export function CrawlerPage() {
  const queryClient = useQueryClient()
  const { push } = useToast()
  const jobs = useQuery({ queryKey: ['jobs'], queryFn: jobsApi.list, refetchInterval: 5000 })
  const stats = useQuery({ queryKey: ['job-stats'], queryFn: jobsApi.stats, refetchInterval: 3000 })
  const worker = useQuery({ queryKey: ['health-worker'], queryFn: healthApi.worker, refetchInterval: 5000 })

  const requeue = useMutation({
    mutationFn: (onlyMissing: boolean) => jobsApi.requeue(onlyMissing),
    onSuccess: (res) => {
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

  return (
    <div className="space-y-8 pb-16">
      <div className="border-b border-white/60 pb-5">
        <div className="eyebrow flex items-center gap-1.5 text-[#5B4EFF]">
          <BookmarkCheck size={13} className="text-[#5B4EFF]" />
          BACKGROUND TASKS
        </div>
        <h1 className="page-heading mt-1 text-3xl md:text-4xl font-extrabold text-slate-900">任务与抓取状态</h1>
        <p className="mt-1.5 text-sm text-slate-600 font-medium">监控离线推断计算、Worker 节点运行心跳与异步后台 Jobs</p>
      </div>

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
              onClick={() => requeue.mutate(true)}
              className="primary-button text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-4 py-2 disabled:opacity-50"
            >
              <Play size={14} />
              {requeue.isPending && requeue.variables === true ? '正在入队...' : '补齐缺失预测'}
            </button>
            <button
              type="button"
              disabled={requeue.isPending}
              onClick={() => requeue.mutate(false)}
              className="quiet-button text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-4 py-2 disabled:opacity-50"
            >
              <RotateCcw size={14} />
              {requeue.isPending && requeue.variables === false ? '重算入队中...' : '全量重算当前模型'}
            </button>
            <div className="text-3xl sm:text-4xl font-extrabold tabular-nums text-[#5B4EFF] ml-1">{pct}%</div>
          </div>
        </div>

        <div className="h-3 overflow-hidden rounded-full bg-slate-200/60 border border-white/40">
          <div className="h-full rounded-full bg-gradient-to-r from-[#6C5CE7] to-[#5B4EFF] transition-all duration-500 shadow-[0_0_15px_rgba(91,78,255,0.4)]" style={{ width: `${pct}%` }} />
        </div>

        <div className="grid grid-cols-2 gap-3 text-xs font-bold text-slate-600 sm:grid-cols-4 pt-1">
          <div className="rounded-2xl border border-white/90 bg-white/70 backdrop-blur-md p-4 text-center shadow-xs">
            <div className="text-[0.68rem] text-slate-500 uppercase tracking-wider">成功完成</div>
            <div className="mt-1.5 text-xl font-extrabold text-[#5B4EFF]">{s?.predict_succeeded ?? '—'}</div>
          </div>
          <div className="rounded-2xl border border-white/90 bg-white/70 backdrop-blur-md p-4 text-center shadow-xs">
            <div className="text-[0.68rem] text-slate-500 uppercase tracking-wider">正在运行</div>
            <div className="mt-1.5 text-xl font-extrabold text-slate-900">{s?.predict_running ?? '—'}</div>
          </div>
          <div className="rounded-2xl border border-white/90 bg-white/70 backdrop-blur-md p-4 text-center shadow-xs">
            <div className="text-[0.68rem] text-slate-500 uppercase tracking-wider">排队等待</div>
            <div className="mt-1.5 text-xl font-extrabold text-slate-500">{s?.predict_pending ?? '—'}</div>
          </div>
          <div className="rounded-2xl border border-white/90 bg-white/70 backdrop-blur-md p-4 text-center shadow-xs">
            <div className="text-[0.68rem] text-slate-500 uppercase tracking-wider">预测失败</div>
            <div className="mt-1.5 text-xl font-extrabold text-rose-600">{s?.predict_failed ?? '—'}</div>
          </div>
        </div>

        {remaining === 0 && total > 0 && scored > 0 ? (
          <div className="flex items-center gap-2 rounded-2xl bg-[#5B4EFF]/15 p-4 text-xs font-bold text-[#5B4EFF] border border-[#5B4EFF]/30">
            <CheckCircle2 size={16} /> 当前队列已全部推断完成。新抓取内容将实时自动入队列处理。
          </div>
        ) : null}

        {total > 0 && scored === 0 && remaining === 0 ? (
          <div className="flex flex-wrap items-center gap-2 rounded-2xl bg-rose-500/10 p-4 text-xs font-bold text-rose-700 border border-rose-200">
            <AlertCircle size={16} /> 当前活跃模型尚无打分记录。可点击上方「补齐缺失预测」按钮，或在终端执行：
            <code className="font-mono text-slate-900 bg-white px-2.5 py-1 rounded-md border border-slate-200 shadow-xs">python -m platform_app.requeue_predictions</code>
          </div>
        ) : null}
      </section>

      <section className="glass-card p-6 md:p-8 space-y-4">
        <h2 className="text-lg font-extrabold text-slate-900 flex items-center gap-2.5">
          <Activity size={18} className="text-[#5B4EFF]" /> Worker 节点心跳 (Heartbeat)
        </h2>
        <div className="space-y-3">
          {(worker.data?.workers ?? []).map((row) => (
            <div key={row.worker_id} className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/90 bg-white/70 backdrop-blur-md p-4 text-xs font-semibold shadow-xs">
              <div className="flex items-center gap-3">
                <span className="h-2.5 w-2.5 rounded-full bg-[#5B4EFF] animate-pulse shadow-[0_0_10px_#5B4EFF]" />
                <span className="font-mono font-extrabold text-slate-900 text-sm">{row.worker_id}</span>
                <span className="rounded-full bg-[#5B4EFF]/15 px-3 py-0.5 text-xs font-bold text-[#5B4EFF]">模型 {row.model_version || '—'}</span>
              </div>
              <div className="text-slate-500 font-mono text-xs">{new Date(row.last_seen_at).toLocaleString('zh-CN')}</div>
            </div>
          ))}
          {!worker.isLoading && (worker.data?.workers.length ?? 0) === 0 ? (
            <div className="py-6 text-center text-xs font-medium text-slate-500">
              暂无 Worker 活跃节点。请在后端运行: <code className="font-mono text-slate-900 bg-white px-2 py-0.5 rounded border border-slate-200">python -m platform_app.worker</code>
            </div>
          ) : null}
        </div>
      </section>

      <section className="glass-card p-6 md:p-8 space-y-4">
        <div className="flex items-center justify-between border-b border-slate-200/80 pb-4">
          <h2 className="text-lg font-extrabold text-slate-900">最近后台 Job 调度历史</h2>
          <span className="text-xs text-slate-500 font-bold flex items-center gap-1.5">
            <RefreshCw size={13} className="animate-spin text-[#5B4EFF]" /> 每 5 秒自动刷新
          </span>
        </div>
        <div className="divide-y divide-slate-200/80">
          {(jobs.data ?? []).map((job) => (
            <div key={job.id} className="py-4 first:pt-0 last:pb-0">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-bold">
                <div className="flex items-center gap-2.5">
                  <span className="text-slate-900 font-extrabold text-sm">{job.job_type}</span>
                  <span className={`rounded-full px-3 py-0.5 text-[0.72rem] font-extrabold ${
                    job.status === 'succeeded' ? 'bg-[#5B4EFF] text-white shadow-xs' : 'bg-slate-200/80 text-slate-700'
                  }`}>
                    {job.status}
                  </span>
                  <span className="text-slate-400 font-mono text-[0.7rem]">重试: {job.attempts}</span>
                </div>
                <div className="text-slate-500 text-[0.7rem] font-mono">{new Date(job.created_at).toLocaleString('zh-CN')}</div>
              </div>
              {job.last_error ? (
                <div className="mt-3 rounded-2xl dark-card p-4 text-[0.75rem] font-mono text-rose-400 overflow-x-auto">
                  {job.last_error}
                </div>
              ) : null}
            </div>
          ))}
          {!jobs.isLoading && (jobs.data?.length ?? 0) === 0 ? (
            <div className="py-10 text-center text-xs font-medium text-slate-500">暂无 Job 记录。</div>
          ) : null}
        </div>
      </section>
    </div>
  )
}


