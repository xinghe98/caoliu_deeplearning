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
      <div className="border-b border-line/80 pb-5">
        <div className="eyebrow flex items-center gap-1.5">
          <Sparkles size={12} className="text-teal" />
          TRAINING LIFECYCLE
        </div>
        <h1 className="page-heading mt-1 text-3xl font-extrabold text-ink">训练生命周期管理</h1>
        <p className="mt-1.5 text-sm text-muted">包含快照导出、样本打标签状态监测与 GPU 模型包上传导入</p>
      </div>

      <section className="rounded-2xl border border-line/80 bg-panel p-6 shadow-subtle space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <div className="text-xs font-semibold text-muted uppercase tracking-wider">标注增量数据进度</div>
            <div className="mt-1.5 text-3xl font-extrabold text-ink tracking-tight">
              {s ? `${s.labels_since_last_snapshot}` : '—'} 
              <span className="text-base font-medium text-muted"> / {s ? s.threshold : '—'} 样本</span>
            </div>
          </div>
          <button
            type="button"
            className="primary-button text-xs font-semibold inline-flex items-center gap-2 disabled:opacity-50"
            disabled={createSnapshot.isPending}
            onClick={() => createSnapshot.mutate()}
          >
            <Package size={15} /> 立即生成训练快照
          </button>
        </div>

        <div className="h-2.5 overflow-hidden rounded-full bg-canvas border border-line/40">
          <div className="h-full bg-teal transition-all duration-300 rounded-full" style={{ width: `${progress}%` }} />
        </div>

        {s?.ready_for_snapshot ? (
          <div className="flex items-center gap-2 rounded-xl bg-teal-soft p-3 text-xs font-semibold text-teal border border-teal/20">
            <CheckCircle2 size={16} /> 已达到生成阈值，可以手动生成快照或等待定时自动导出。
          </div>
        ) : null}
      </section>

      <section className="rounded-2xl border border-line/80 bg-panel p-6 shadow-subtle space-y-4">
        <div>
          <h2 className="text-base font-bold text-ink">导入 GPU 模型产物</h2>
          <p className="mt-1 text-xs text-muted">支持上传标准 `candidate_*.zip` 包 (必须包含 best_model.pth 和 evaluation_report.json)</p>
        </div>

        <div className="flex flex-wrap items-center gap-3 pt-1">
          <input
            className="min-h-11 rounded-xl border border-line/80 bg-canvas px-4 text-xs font-medium outline-none focus:border-teal"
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
            className="quiet-button text-xs font-semibold inline-flex items-center gap-2"
            disabled={importCandidate.isPending}
            onClick={() => fileRef.current?.click()}
          >
            <Upload size={15} />
            {importCandidate.isPending ? '导入解析中...' : '选择并上传产物 ZIP'}
          </button>
        </div>
      </section>

      <section className="space-y-4">
        <h2 className="text-base font-bold text-ink">已保存的训练快照</h2>
        <div className="space-y-3">
          {(snapshots.data ?? []).map((snap) => (
            <div key={snap.id} className="rounded-2xl border border-line/80 bg-panel p-5 shadow-subtle flex flex-wrap items-center justify-between gap-4">
              <div>
                <div className="font-bold text-sm text-ink flex items-center gap-2">
                  <Package size={16} className="text-teal" />
                  <span>快照 ID: {snap.id.slice(0, 12)}...</span>
                  <span className="rounded-full bg-canvas px-2.5 py-0.5 text-xs text-muted border border-line/60 font-semibold">{snap.status}</span>
                </div>
                <div className="mt-2 flex flex-wrap gap-2 text-xs text-muted font-medium">
                  <span>共 {snap.sample_count} 样本</span>
                  <span>·</span>
                  <span className="text-like font-semibold">正向 {snap.positive_count}</span>
                  <span>·</span>
                  <span className="text-dislike font-semibold">负向 {snap.negative_count}</span>
                </div>
                <div className="mt-1 font-mono text-[0.68rem] text-muted/80">HASH: {snap.manifest_hash}</div>
              </div>
              <a
                className="quiet-button text-xs font-semibold inline-flex items-center gap-1.5"
                href={trainingApi.downloadUrl(snap.id)}
              >
                <Download size={14} /> 下载 ZIP
              </a>
            </div>
          ))}
          {!snapshots.isLoading && (snapshots.data?.length ?? 0) === 0 ? (
            <div className="rounded-2xl border border-line/80 bg-panel py-14 text-center text-muted shadow-subtle">
              <p className="text-base font-bold text-ink">暂无历史训练快照</p>
              <p className="mt-2 text-xs">通过日常浏览积累足够标记数据后即可导出快照。</p>
            </div>
          ) : null}
        </div>
      </section>
    </div>
  )
}

