import { useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { trainingApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import { useToast } from '../components/Toast'
import { Sparkles, Upload, Download, Package, CheckCircle2 } from 'lucide-react'

export function TrainingPage() {
  const queryClient = useQueryClient()
  const { push } = useToast()
  const fileRef = useRef<HTMLInputElement>(null)
  const [version, setVersion] = useState('')

  const status = useQuery({ queryKey: ['training-status'], queryFn: trainingApi.status })
  const snapshots = useQuery({ queryKey: ['training-snapshots'], queryFn: trainingApi.snapshots })

  const createSnapshot = useMutation({
    mutationFn: trainingApi.createSnapshot,
    onSuccess: () => {
      push({ message: '训练快照已成功生成' })
      void queryClient.invalidateQueries({ queryKey: ['training-status'] })
      void queryClient.invalidateQueries({ queryKey: ['training-snapshots'] })
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '生成失败' }),
  })

  const importCandidate = useMutation({
    mutationFn: async (file: File) => trainingApi.importCandidate(file, version || undefined),
    onSuccess: (model) => {
      push({ message: `候选已成功导入：${model.version}` })
      void queryClient.invalidateQueries({ queryKey: ['models'] })
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '导入失败' }),
  })

  const s = status.data
  const progress = s ? Math.min(100, Math.round((s.labels_since_last_snapshot / Math.max(s.threshold, 1)) * 100)) : 0

  return (
    <div className="space-y-8 pb-16">
      <div className="border-b border-white/60 pb-5">
        <div className="eyebrow flex items-center gap-1.5 text-[#5B4EFF]">
          <Sparkles size={13} className="text-[#5B4EFF]" />
          TRAINING LIFECYCLE
        </div>
        <h1 className="page-heading mt-1 text-3xl md:text-4xl font-extrabold text-slate-900">训练生命周期管理</h1>
        <p className="mt-1.5 text-sm text-slate-600 font-medium">包含快照导出、样本打标签状态监测与 GPU 模型包上传导入</p>
      </div>

      {/* Grid comparing dark contrast card vs glass card matching reference design */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <section className="dark-card p-6 md:p-8 space-y-4 md:col-span-2 flex flex-col justify-between">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="text-xs font-bold text-indigo-300 uppercase tracking-widest">标注增量数据进度</div>
              <div className="mt-2 text-4xl font-extrabold text-white tracking-tight">
                {s ? `${s.labels_since_last_snapshot}` : '—'} 
                <span className="text-base font-semibold text-slate-400"> / {s ? s.threshold : '—'} 样本</span>
              </div>
            </div>
            <button
              type="button"
              className="primary-button text-xs font-bold inline-flex items-center gap-2 rounded-full px-5 py-2.5 disabled:opacity-50"
              disabled={createSnapshot.isPending}
              onClick={() => createSnapshot.mutate()}
            >
              <Package size={16} /> 立即生成训练快照
            </button>
          </div>

          <div className="space-y-3">
            <div className="h-3 overflow-hidden rounded-full bg-black/40 border border-white/10">
              <div className="h-full bg-gradient-to-r from-[#6C5CE7] to-[#5B4EFF] transition-all duration-500 rounded-full shadow-[0_0_15px_rgba(91,78,255,0.6)]" style={{ width: `${progress}%` }} />
            </div>

            {s?.ready_for_snapshot ? (
              <div className="flex items-center gap-2 rounded-2xl bg-[#5B4EFF]/20 p-3.5 text-xs font-bold text-indigo-200 border border-[#5B4EFF]/40 backdrop-blur-md">
                <CheckCircle2 size={16} className="text-[#5B4EFF]" /> 已达到生成阈值，可以手动生成快照或等待定时自动导出。
              </div>
            ) : null}
          </div>
        </section>

        <section className="glass-card p-6 md:p-8 space-y-4 flex flex-col justify-between">
          <div>
            <h2 className="text-base font-extrabold text-slate-900">导入 GPU 模型产物</h2>
            <p className="mt-1 text-xs text-slate-600 font-medium">支持上传标准 `candidate_*.zip` 包 (包含 best_model.pth)</p>
          </div>

          <div className="space-y-3 pt-1">
            <input
              className="min-h-12 w-full rounded-2xl border border-white/90 bg-white/80 px-4 text-xs font-semibold text-slate-900 outline-none focus:border-[#5B4EFF] focus:bg-white shadow-xs"
              placeholder="自定义版本号 (选填)"
              value={version}
              onChange={(e) => setVersion(e.target.value)}
            />
            <input
              ref={fileRef}
              type="file"
              accept=".zip"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0]
                if (file) importCandidate.mutate(file)
              }}
            />
            <button
              type="button"
              className="quiet-button w-full text-xs font-bold inline-flex items-center justify-center gap-2 rounded-full py-3"
              disabled={importCandidate.isPending}
              onClick={() => fileRef.current?.click()}
            >
              <Upload size={16} />
              {importCandidate.isPending ? '导入解析中...' : '选择并上传产物 ZIP'}
            </button>
          </div>
        </section>
      </div>

      <section className="space-y-4 pt-4">
        <h2 className="text-lg font-extrabold text-slate-900">已保存的训练快照</h2>
        <div className="space-y-4">
          {(snapshots.data ?? []).map((snap) => (
            <div key={snap.id} className="glass-card p-6 flex flex-wrap items-center justify-between gap-4">
              <div>
                <div className="font-extrabold text-sm text-slate-900 flex items-center gap-2.5">
                  <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#5B4EFF]/15 text-[#5B4EFF]">
                    <Package size={16} />
                  </div>
                  <span>快照 ID: {snap.id.slice(0, 12)}...</span>
                  <span className="rounded-full bg-slate-200/80 px-3 py-0.5 text-xs text-slate-700 font-bold">{snap.status}</span>
                </div>
                <div className="mt-3 flex flex-wrap gap-2.5 text-xs text-slate-600 font-semibold">
                  <span>共 {snap.sample_count} 样本</span>
                  <span>·</span>
                  <span className="text-rose-600">正向 {snap.positive_count}</span>
                  <span>·</span>
                  <span className="text-slate-800">负向 {snap.negative_count}</span>
                </div>
                <div className="mt-1.5 font-mono text-[0.68rem] text-slate-400">HASH: {snap.manifest_hash}</div>
              </div>
              <a
                className="quiet-button text-xs font-bold inline-flex items-center gap-2 rounded-full px-5 py-2.5"
                href={trainingApi.downloadUrl(snap.id)}
              >
                <Download size={14} /> 下载 ZIP
              </a>
            </div>
          ))}
          {!snapshots.isLoading && (snapshots.data?.length ?? 0) === 0 ? (
            <div className="glass-card py-16 text-center text-slate-500 font-medium">
              <p className="text-base font-bold text-slate-900">暂无历史训练快照</p>
              <p className="mt-2 text-xs">通过日常浏览积累足够标记数据后即可导出快照。</p>
            </div>
          ) : null}
        </div>
      </section>
    </div>
  )
}


