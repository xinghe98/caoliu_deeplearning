import { useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Sparkles, Upload, Download, Package, CheckCircle2, Terminal, ArrowRight, Clock } from 'lucide-react'
import { trainingApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import type { ModelRead } from '../api/types'
import { useToast } from '../components/Toast'

function readCandidateMetric(model: ModelRead, key: string): string {
  const keys = key === 'brier' ? ['brier', 'brier_score'] : key === 'loss' ? ['loss', 'val_loss'] : [key]
  for (const k of keys) {
    const top = model.metrics?.[k]
    if (typeof top === 'number' && Number.isFinite(top)) return top.toFixed(4)
    const val = model.metrics?.validation?.[k]
    if (typeof val === 'number' && Number.isFinite(val)) return val.toFixed(4)
    const ext = model.metrics?.external_test?.[k]
    if (typeof ext === 'number' && Number.isFinite(ext)) return ext.toFixed(4)
  }
  return '—'
}

function formatSigned(value: number): string {
  const normalized = Object.is(value, -0) ? 0 : value
  return `${normalized >= 0 ? '+' : ''}${normalized.toFixed(3)}`
}

export function TrainingPage() {
  const queryClient = useQueryClient()
  const { push } = useToast()
  const fileRef = useRef<HTMLInputElement>(null)
  const [version, setVersion] = useState('')
  const [includeExternal, setIncludeExternal] = useState(false)
  const [isDraggingZip, setIsDraggingZip] = useState(false)
  const [importedModel, setImportedModel] = useState<ModelRead | null>(null)

  const status = useQuery({ queryKey: ['training-status'], queryFn: trainingApi.status })
  const snapshots = useQuery({ queryKey: ['training-snapshots'], queryFn: trainingApi.snapshots })

  const createSnapshot = useMutation({
    mutationFn: (opts: { include_external: boolean }) => trainingApi.createSnapshot(opts),
    onSuccess: () => {
      push({ message: '训练快照已成功生成' })
      void queryClient.invalidateQueries({ queryKey: ['training-status'] })
      void queryClient.invalidateQueries({ queryKey: ['training-snapshots'] })
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '生成失败' }),
  })

  const importCandidate = useMutation({
    mutationFn: async (file: File) => trainingApi.importCandidate(file, version.trim() || undefined),
    onSuccess: (model) => {
      setImportedModel(model)
      push({ message: `候选已成功导入：${model.version}` })
      void queryClient.invalidateQueries({ queryKey: ['models'] })
    },
    onError: (err) => push({ message: err instanceof HttpError ? err.detail : '导入失败' }),
  })

  const handleCandidateFile = (file: File | undefined | null) => {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.zip')) {
      push({ message: '请上传 .zip 格式的候选模型包' })
      return
    }
    importCandidate.mutate(file)
  }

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
        <p className="mt-1.5 text-sm text-slate-600 font-medium">
          v3 快照构建导出（自动过滤损坏图片）、多源数据集离线训练与校准候选包上传导入
        </p>
      </div>

      {/* Grid comparing dark contrast card vs glass card matching reference design */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <section className="dark-card p-6 md:p-8 space-y-5 md:col-span-2 flex flex-col justify-between">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="text-xs font-bold text-indigo-300 uppercase tracking-widest">标注增量数据进度</div>
              <div className="mt-2 text-4xl font-extrabold text-white tracking-tight">
                {s ? `${s.labels_since_last_snapshot}` : '—'}
                <span className="text-base font-semibold text-slate-400"> / {s ? s.threshold : '—'} 样本</span>
              </div>
            </div>
            <div className="flex flex-col sm:items-end gap-2.5">
              <label className="inline-flex items-center gap-2 cursor-pointer select-none text-xs font-semibold text-slate-300 hover:text-white transition-colors">
                <input
                  type="checkbox"
                  checked={includeExternal}
                  onChange={(e) => setIncludeExternal(e.target.checked)}
                  className="h-4 w-4 rounded border-white/30 accent-[#5B4EFF] cursor-pointer"
                />
                包含 external_test 外部评估集
              </label>
              <button
                type="button"
                className="primary-button text-xs font-bold inline-flex items-center gap-2 rounded-full px-5 py-2.5 disabled:opacity-50"
                disabled={createSnapshot.isPending}
                onClick={() => createSnapshot.mutate({ include_external: includeExternal })}
              >
                <Package size={16} />
                {createSnapshot.isPending ? '正在打包快照...' : '立即生成训练快照'}
              </button>
            </div>
          </div>

          <div className="space-y-3">
            <div className="h-3 overflow-hidden rounded-full bg-black/40 border border-white/10">
              <div
                className="h-full bg-gradient-to-r from-[#6C5CE7] to-[#5B4EFF] transition-all duration-500 rounded-full shadow-[0_0_15px_rgba(91,78,255,0.6)]"
                style={{ width: `${progress}%` }}
              />
            </div>

            {s?.ready_for_snapshot ? (
              <div className="flex items-center gap-2 rounded-2xl bg-[#5B4EFF]/20 p-3.5 text-xs font-bold text-indigo-200 border border-[#5B4EFF]/40 backdrop-blur-md">
                <CheckCircle2 size={16} className="text-[#5B4EFF]" /> 已达到生成阈值，可以手动生成快照或等待定时自动导出。
              </div>
            ) : null}

            <div className="rounded-2xl bg-white/6 border border-white/10 p-4 space-y-2 text-[0.72rem] text-slate-300">
              <div className="flex items-center gap-1.5 font-extrabold text-indigo-300">
                <Terminal size={13} /> GPU 离线 v3 训练与打包工作流
              </div>
              <div className="space-y-1 font-mono text-[0.68rem] text-slate-300 overflow-x-auto">
                <div>1. 合并历史包(可选): python merge_datasets.py --extra-dirs ./snapshots --output ./merged_dataset --zip ./merged_dataset.zip --overwrite</div>
                <div>2. 冻结主干校准训练: python train.py --package snapshot.zip --output-dir ./outputs/run1 --run-id run1</div>
                <div>3. 封装候选回传包: python pack_candidate.py --source-dir ./outputs/run1 --output candidate_run1.zip --run-id run1</div>
              </div>
            </div>
          </div>
        </section>

        <section className="glass-card p-6 md:p-8 space-y-4 flex flex-col justify-between">
          <div>
            <h2 className="text-base font-extrabold text-slate-900">导入 GPU 候选模型包</h2>
            <p className="mt-1 text-xs text-slate-600 font-medium leading-relaxed">
              支持拖拽或选择 <code className="font-mono text-slate-800">candidate_*.zip</code>（含{' '}
              <code className="font-mono text-slate-800">best_model.pth</code> v3 +{' '}
              <code className="font-mono text-slate-800">evaluation_report.json</code> + 可选筛噪诊断 CSV）
            </p>
          </div>

          <div className="space-y-3 pt-1">
            <input
              className="min-h-11 w-full rounded-2xl border border-white/90 bg-white/80 px-4 text-xs font-semibold text-slate-900 outline-none focus:border-[#5B4EFF] focus:bg-white shadow-xs"
              placeholder="自定义版本号 (选填，默认读取包内 manifest)"
              value={version}
              onChange={(e) => setVersion(e.target.value)}
            />
            <input
              ref={fileRef}
              type="file"
              accept=".zip,application/zip"
              className="hidden"
              onChange={(e) => {
                const file = e.currentTarget.files?.[0]
                e.currentTarget.value = ''
                handleCandidateFile(file)
              }}
            />
            <div
              onDragOver={(e) => {
                e.preventDefault()
                setIsDraggingZip(true)
              }}
              onDragLeave={() => setIsDraggingZip(false)}
              onDrop={(e) => {
                e.preventDefault()
                setIsDraggingZip(false)
                handleCandidateFile(e.dataTransfer.files?.[0])
              }}
              onClick={() => {
                if (!importCandidate.isPending) fileRef.current?.click()
              }}
              className={`cursor-pointer rounded-3xl border-2 border-dashed p-5 text-center transition-all ${
                isDraggingZip
                  ? 'border-[#5B4EFF] bg-[#5B4EFF]/10'
                  : 'border-slate-300/80 bg-white/60 hover:border-[#5B4EFF]/60 hover:bg-white/85'
              } ${importCandidate.isPending ? 'opacity-60 pointer-events-none' : ''}`}
            >
              <div className="mx-auto flex h-9 w-9 items-center justify-center rounded-full bg-[#5B4EFF]/12 text-[#5B4EFF]">
                <Upload size={16} />
              </div>
              <p className="mt-2 text-xs font-extrabold text-slate-900">
                {importCandidate.isPending ? '候选包上传与校验中...' : '拖拽 .zip 到此处，或点击上传'}
              </p>
              <p className="mt-0.5 text-[0.68rem] font-medium text-slate-500">支持同名文件重复覆盖重传</p>
            </div>
          </div>
        </section>
      </div>

      {importedModel ? (
        <section className="glass-card p-6 md:p-7 border-[#5B4EFF]/35 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#5B4EFF] text-white shadow-xs">
                <CheckCircle2 size={16} />
              </div>
              <div>
                <div className="text-xs font-bold text-[#5B4EFF]">最新导入候选模型</div>
                <h2 className="text-lg font-extrabold text-slate-900">
                  {importedModel.version}
                  {importedModel.format_version != null ? (
                    <span className="ml-2 rounded-full bg-[#EEECFF] px-2.5 py-0.5 text-xs font-extrabold text-[#5B4EFF]">
                      v{importedModel.format_version}
                    </span>
                  ) : null}
                </h2>
              </div>
            </div>
            <Link
              to="/models"
              className="primary-button text-xs font-bold inline-flex items-center gap-1.5 rounded-full px-5 py-2.5"
            >
              前往模型版本库对比并发布 <ArrowRight size={14} />
            </Link>
          </div>

          <div className="flex flex-wrap gap-2 text-xs font-bold">
            <span className="rounded-full bg-[#5B4EFF] px-3.5 py-1 text-white">
              PR-AUC {readCandidateMetric(importedModel, 'pr_auc')}
            </span>
            <span className="rounded-full bg-white px-3.5 py-1 text-slate-800 border border-slate-200/80">
              ROC-AUC {readCandidateMetric(importedModel, 'roc_auc')}
            </span>
            <span className="rounded-full bg-white px-3.5 py-1 text-slate-800 border border-slate-200/80">
              Val Loss {readCandidateMetric(importedModel, 'loss')}
            </span>
            <span className="rounded-full bg-white px-3.5 py-1 text-slate-700 border border-slate-200/80">
              阈值 {importedModel.decision_threshold.toFixed(3)}
            </span>
            <span className="rounded-full bg-white px-3.5 py-1 text-slate-700 border border-slate-200/80">
              Platt T={importedModel.temperature.toFixed(2)} / b=
              {formatSigned(
                typeof importedModel.calibration_bias === 'number'
                  ? importedModel.calibration_bias
                  : typeof importedModel.metrics?.calibration_bias === 'number'
                    ? importedModel.metrics.calibration_bias
                    : 0,
              )}
            </span>
            {importedModel.metrics?.noise_filter &&
            (typeof importedModel.metrics.noise_filter.removed_count === 'number' ||
              typeof importedModel.metrics.noise_filter.suspected_count === 'number') ? (
              <span className="rounded-full bg-[#EEECFF] px-3.5 py-1 text-[#5B4EFF] border border-[#5B4EFF]/25">
                OOF 筛除错标{' '}
                {importedModel.metrics.noise_filter.removed_count ??
                  importedModel.metrics.noise_filter.suspected_count}
              </span>
            ) : null}
          </div>
        </section>
      ) : null}

      <section className="space-y-4 pt-2">
        <h2 className="text-lg font-extrabold text-slate-900">已保存的训练快照</h2>
        <div className="space-y-4">
          {(snapshots.data ?? []).map((snap) => {
            const isReady = snap.status === 'ready'
            const splits = snap.split_summary ? Object.entries(snap.split_summary) : []
            return (
              <div key={snap.id} className="glass-card p-6 flex flex-wrap items-center justify-between gap-4">
                <div className="space-y-2">
                  <div className="font-extrabold text-sm text-slate-900 flex flex-wrap items-center gap-2.5">
                    <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#5B4EFF]/15 text-[#5B4EFF]">
                      <Package size={16} />
                    </div>
                    <span>快照 ID: {snap.id.slice(0, 12)}...</span>
                    <span
                      className={`rounded-full px-3 py-0.5 text-xs font-bold ${
                        isReady ? 'bg-[#EEECFF] text-[#5B4EFF]' : 'bg-amber-500/15 text-amber-800'
                      }`}
                    >
                      {snap.status}
                    </span>
                    <span className="inline-flex items-center gap-1 text-xs font-semibold text-slate-500">
                      <Clock size={12} />
                      {new Date(snap.created_at).toLocaleString('zh-CN')}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-2.5 text-xs text-slate-600 font-semibold">
                    <span>共 {snap.sample_count} 样本</span>
                    <span>·</span>
                    <span className="text-rose-600">正向 {snap.positive_count}</span>
                    <span>·</span>
                    <span className="text-slate-800">负向 {snap.negative_count}</span>
                    {splits.length > 0 ? (
                      <>
                        <span>·</span>
                        {splits.map(([splitName, count]) => (
                          <span
                            key={splitName}
                            className="rounded-full bg-white/85 px-2.5 py-0.5 text-[0.7rem] font-bold text-slate-700 border border-slate-200/80"
                          >
                            {splitName}: {count}
                          </span>
                        ))}
                      </>
                    ) : null}
                  </div>

                  <div className="font-mono text-[0.68rem] text-slate-400">HASH: {snap.manifest_hash}</div>
                </div>

                {isReady ? (
                  <a
                    className="quiet-button text-xs font-bold inline-flex items-center gap-2 rounded-full px-5 py-2.5"
                    href={trainingApi.downloadUrl(snap.id)}
                  >
                    <Download size={14} /> 下载 ZIP
                  </a>
                ) : (
                  <button
                    type="button"
                    disabled
                    className="quiet-button text-xs font-bold inline-flex items-center gap-2 rounded-full px-5 py-2.5 opacity-50 cursor-not-allowed"
                  >
                    <Download size={14} /> 快照构建中...
                  </button>
                )}
              </div>
            )
          })}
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


