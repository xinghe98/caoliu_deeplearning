import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertCircle,
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Download,
  ExternalLink,
  HardDrive,
  RefreshCw,
  Server,
  Settings,
  ShieldCheck,
  Terminal,
} from 'lucide-react'
import { copyText, HttpError } from '../api/client'
import { healthApi, xunleiApi } from '../api/endpoints'
import type { XunleiHealthRead } from '../api/types'
import { useToast } from '../components/Toast'
import { formatBytes } from '../components/content/XunleiPushPanel'

const STARTUP_COMMANDS = `# 启动后端 API 服务
python -m uvicorn platform_app.main:app --host 0.0.0.0 --port 8080

# 启动后台 Worker 预测进程
python -m platform_app.worker

# 前端开发构建 (Vite)
cd frontend
npm run dev

# 生产构建 (由 FastAPI 静态路由代理托管)
npm run build`

const ENV_VARS: Array<{ name: string; description: string }> = [
  {
    name: 'ALLOWED_MEDIA_ROOTS',
    description: '允许本地引用的绝对媒体根路径 (多个使用分号 `;` 分隔)',
  },
  {
    name: 'INGEST_API_KEY',
    description: '爬虫写入推送与采集 API 的认证密钥',
  },
  {
    name: 'TRAINING_LABEL_THRESHOLD',
    description: '自动导出训练包样本增量阈值 (默认: 200)',
  },
  {
    name: 'PLATFORM_DATA_DIR',
    description: 'SQLite 数据库与训练快照 zip 存储目录',
  },
  {
    name: 'DEFAULT_MODEL_PATH',
    description: '默认 v3 模型权重回退路径 (未手动发布线上模型时自动加载，默认 best_model.pth)',
  },
  {
    name: 'XUNLEI_URL',
    description: 'NAS 迅雷远程下载服务地址 (cnk3x/xunlei Web 端口，例如 http://192.168.1.10:2345)',
  },
  {
    name: 'XUNLEI_DOWNLOAD_PATH',
    description: '自定义迅雷默认下载目录（位于迅雷挂载根目录下的绝对或相对子路径，留空跟随迅雷根目录）',
  },
  {
    name: 'XUNLEI_MIN_VIDEO_MB',
    description: '磁力预解析判定主视频的最小体积阈值 (单位 MB，用于自动过滤片头广告与小片段)',
  },
]

function formatGB(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return '未知'
  return `${(bytes / (1024 ** 3)).toFixed(1)} GB`
}

function resolveDiskMetrics(status: XunleiHealthRead) {
  const rawLimit = status.limit_bytes != null && status.limit_bytes > 0 ? status.limit_bytes : null
  const rawUsage = status.usage_bytes != null && status.usage_bytes >= 0 ? status.usage_bytes : null
  const rawFree = status.free_bytes != null && status.free_bytes >= 0 ? status.free_bytes : null

  const totalBytes =
    rawLimit ?? (rawUsage != null && rawFree != null ? rawUsage + rawFree : null)
  const usedBytes =
    rawUsage ?? (totalBytes != null && rawFree != null ? Math.max(0, totalBytes - rawFree) : null)
  const freeBytes =
    rawFree ?? (totalBytes != null && usedBytes != null ? Math.max(0, totalBytes - usedBytes) : null)

  const usedPct =
    totalBytes != null && totalBytes > 0 && usedBytes != null
      ? Math.min(100, Math.max(0, Math.round((usedBytes / totalBytes) * 100)))
      : null

  return { totalBytes, usedBytes, freeBytes, usedPct }
}

function connectionBadge(status: XunleiHealthRead) {
  if (status.reachable && status.logged_in) {
    return {
      text: '在线 · 已登录',
      className: 'bg-emerald-500/15 text-emerald-700 border-emerald-300/80',
      dotClass: 'bg-emerald-500',
    }
  }
  if (status.reachable && !status.logged_in) {
    return {
      text: '需前往迅雷面板扫码登录',
      className: 'bg-amber-500/15 text-amber-800 border-amber-300/80',
      dotClass: 'bg-amber-500',
    }
  }
  return {
    text: status.configured ? '未连接' : '未连接（尚未配置）',
    className: 'bg-rose-500/12 text-rose-700 border-rose-200',
    dotClass: 'bg-rose-500',
  }
}

export function SettingsPage() {
  const queryClient = useQueryClient()
  const live = useQuery({ queryKey: ['health-live'], queryFn: healthApi.live })
  const ready = useQuery({ queryKey: ['health-ready'], queryFn: healthApi.ready })
  const xunlei = useQuery({ queryKey: ['xunlei-status'], queryFn: xunleiApi.status })
  const { push } = useToast()
  const [copied, setCopied] = useState(false)
  const copyTimerRef = useRef<number | null>(null)

  const syncMutation = useMutation({
    mutationFn: () => xunleiApi.sync(),
    onSuccess: (res) => {
      void queryClient.invalidateQueries({ queryKey: ['xunlei-status'] })
      void queryClient.invalidateQueries({ queryKey: ['contents'] })
      void queryClient.invalidateQueries({ queryKey: ['feed'] })
      const renameNote =
        res.renamed_count && res.renamed_count > 0
          ? `，自动重命名视频 ${res.renamed_count} 条`
          : ''
      const errNote = res.error_count > 0 ? `，异常 ${res.error_count} 条` : ''
      push({
        message: `已同步迅雷状态：完成 ${res.completed_count} 条，下载中 ${res.active_count} 条${renameNote}${errNote}`,
      })
    },
    onError: (err) => {
      push({ message: err instanceof HttpError ? err.detail : '同步迅雷任务状态失败' })
    },
  })

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current)
      }
    }
  }, [])

  const handleCopyCommands = async () => {
    try {
      await copyText(STARTUP_COMMANDS)
      setCopied(true)
      push({ message: '启动命令已复制到剪贴板', tone: 'success' })
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current)
      }
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 2000)
    } catch {
      push({ message: '复制失败，请手动选中复制命令', tone: 'error' })
    }
  }

  return (
    <div className="space-y-8 pb-16">
      <div className="border-b border-white/60 pb-5">
        <div className="eyebrow flex items-center gap-1.5 text-[#5B4EFF]">
          <Settings size={13} className="text-[#5B4EFF]" />
          SYSTEM DIAGNOSTICS
        </div>
        <h1 className="page-heading mt-1 text-3xl md:text-4xl font-extrabold text-slate-900">设置与系统健康</h1>
        <p className="mt-1.5 text-sm text-slate-600 font-medium">
          监控 FastAPI 服务连通性、NAS 迅雷远程下载状态与底层环境变量运维说明
        </p>
      </div>

      <section className="grid grid-cols-1 gap-5 sm:grid-cols-2">
        <HealthCard
          title="Live Check Probe"
          subtitle="FastAPI 进程存活探针 (/health/live)"
          value={live.data?.status}
          isLoading={live.isLoading}
          isError={live.isError}
          isFetching={live.isFetching}
          onRetry={() => void live.refetch()}
        />
        <HealthCard
          title="Ready Check Probe"
          subtitle="数据库与目录就绪探针 (/health/ready)"
          value={ready.data?.status}
          isLoading={ready.isLoading}
          isError={ready.isError}
          isFetching={ready.isFetching}
          onRetry={() => void ready.refetch()}
        />
      </section>

      {/* NAS 迅雷远程下载诊断面板 */}
      <section className="glass-card p-6 md:p-8 space-y-6">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200/80 pb-5">
          <div className="space-y-1">
            <h2 className="text-lg font-extrabold text-slate-900 flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#5B4EFF]/15 text-[#5B4EFF]">
                <Download size={18} />
              </div>
              <span>
                NAS 迅雷远程下载 (<code className="font-mono text-sm text-[#5B4EFF]">cnk3x/xunlei</code>)
              </span>
            </h2>
            <p className="text-xs text-slate-600 font-medium">
              诊断远程容器连通性、账号登录态、默认存储容量与下载队列进度
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {xunlei.data ? (
              (() => {
                const badge = connectionBadge(xunlei.data)
                return (
                  <span
                    className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-xs font-extrabold ${badge.className}`}
                  >
                    <span className={`h-2 w-2 rounded-full ${badge.dotClass}`} />
                    {badge.text}
                  </span>
                )
              })()
            ) : null}

            <button
              type="button"
              disabled={syncMutation.isPending || xunlei.isLoading}
              onClick={() => syncMutation.mutate()}
              className="quiet-button inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-xs font-bold disabled:cursor-not-allowed disabled:opacity-55"
            >
              <RefreshCw
                size={14}
                className={`text-[#5B4EFF] ${syncMutation.isPending ? 'animate-spin' : ''}`}
              />
              <span>{syncMutation.isPending ? '同步中…' : '立即同步任务状态'}</span>
            </button>
          </div>
        </div>

        {xunlei.isLoading ? (
          <div className="animate-pulse space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="h-18 rounded-2xl bg-white/75" />
              <div className="h-18 rounded-2xl bg-white/75" />
            </div>
            <div className="h-16 rounded-2xl bg-white/75" />
            <div className="grid grid-cols-3 gap-3">
              <div className="h-20 rounded-2xl bg-white/75" />
              <div className="h-20 rounded-2xl bg-white/75" />
              <div className="h-20 rounded-2xl bg-white/75" />
            </div>
          </div>
        ) : xunlei.isError || !xunlei.data ? (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-200 bg-rose-500/10 p-4 text-xs font-bold text-rose-700"
          >
            <div className="flex items-center gap-2">
              <AlertTriangle size={16} className="shrink-0 text-rose-500" />
              <span>
                {xunlei.error instanceof HttpError
                  ? xunlei.error.detail
                  : '无法读取迅雷诊断状态，请检查后端服务是否已启动。'}
              </span>
            </div>
            <button
              type="button"
              onClick={() => void xunlei.refetch()}
              className="quiet-button rounded-full px-4 py-1.5 text-xs font-bold"
            >
              重试检测
            </button>
          </div>
        ) : (
          <XunleiDiagnosticContent status={xunlei.data} />
        )}
      </section>

      <section className="glass-card p-6 md:p-8 space-y-6 text-sm text-slate-600">
        <div>
          <h2 className="text-lg font-extrabold text-slate-900 flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#5B4EFF]/15 text-[#5B4EFF]">
              <Server size={18} />
            </div>
            后端环境变量说明
          </h2>
          <ul className="mt-4 space-y-2.5 text-xs font-semibold">
            {ENV_VARS.map((item) => (
              <li
                key={item.name}
                className="flex flex-col items-start gap-1.5 sm:flex-row sm:items-center sm:gap-3 rounded-2xl border border-white/90 bg-white/80 backdrop-blur-md p-3.5 shadow-xs"
              >
                <code className="shrink-0 font-mono font-extrabold text-[#5B4EFF] bg-[#5B4EFF]/10 px-2.5 py-1 rounded-full">
                  {item.name}
                </code>
                <span className="text-slate-700 leading-relaxed">{item.description}</span>
              </li>
            ))}
          </ul>
        </div>

        <div>
          <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
            <h2 className="text-lg font-extrabold text-slate-900 flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#5B4EFF]/15 text-[#5B4EFF]">
                <Terminal size={18} />
              </div>
              启动命令参考
            </h2>
            <button
              type="button"
              onClick={() => void handleCopyCommands()}
              className="quiet-button inline-flex min-h-9 items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-bold"
            >
              {copied ? <Check size={14} className="text-emerald-600" /> : <Copy size={14} className="text-[#5B4EFF]" />}
              <span>{copied ? '已复制' : '一键复制'}</span>
            </button>
          </div>
          <pre className="mt-4 overflow-x-auto rounded-3xl dark-card p-5 text-xs font-mono text-indigo-200 leading-relaxed shadow-xl">
            {STARTUP_COMMANDS}
          </pre>
        </div>

        <p className="text-xs text-slate-500 font-medium pt-3 border-t border-slate-200/80">
          注意：媒体文件为本地路径原地索引，平台内部不独立复制全量资源文件，请保持爬虫数据目录所在路径持久可读。
        </p>
      </section>
    </div>
  )
}

function XunleiDiagnosticContent({ status }: { status: XunleiHealthRead }) {
  const disk = resolveDiskMetrics(status)
  const canOpenUrl = /^https?:\/\//i.test(status.url)

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
        <div className="rounded-2xl border border-white/90 bg-white/80 p-4 shadow-xs space-y-1">
          <div className="text-[0.7rem] font-bold uppercase tracking-wider text-slate-500">
            服务地址与版本
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
            <code className="font-mono text-xs sm:text-sm font-extrabold text-slate-900 break-all">
              {status.url || '尚未配置 XUNLEI_URL'}
            </code>
            {canOpenUrl ? (
              <a
                href={status.url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 rounded-full bg-[#5B4EFF]/10 px-2.5 py-1 text-[0.7rem] font-bold text-[#5B4EFF] hover:bg-[#5B4EFF] hover:text-white transition-colors"
              >
                打开面板 <ExternalLink size={11} />
              </a>
            ) : null}
          </div>
          {(status.version || status.runner_phase) ? (
            <p className="text-[0.7rem] text-slate-500 font-medium">
              {status.version ? `版本 ${status.version}` : ''}
              {status.version && status.runner_phase ? ' · ' : ''}
              {status.runner_phase ? `运行阶段 ${status.runner_phase}` : ''}
            </p>
          ) : null}
        </div>

        <div className="rounded-2xl border border-white/90 bg-white/80 p-4 shadow-xs space-y-1">
          <div className="text-[0.7rem] font-bold uppercase tracking-wider text-slate-500">
            默认下载路径
          </div>
          <div className="pt-0.5">
            <code className="font-mono text-xs sm:text-sm font-extrabold text-slate-900 break-all">
              {status.default_download_path || '待连接迅雷读取'}
            </code>
          </div>
          <p className="text-[0.7rem] text-slate-500 font-medium">
            推送任务时默认在此目录下按清洗标题创建归档文件夹
          </p>
        </div>
      </div>

      {/* 磁盘容量进度条 */}
      <div className="rounded-2xl border border-white/90 bg-white/80 p-4 shadow-xs space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-bold">
          <span className="inline-flex items-center gap-1.5 text-slate-800">
            <HardDrive size={14} className="text-[#5B4EFF]" />
            NAS 下载目录磁盘容量
          </span>
          <span className="tabular-nums text-slate-700">
            {disk.totalBytes != null ? (
              <>
                已用 <strong className="text-slate-900">{formatGB(disk.usedBytes)}</strong> / 总计{' '}
                <strong className="text-slate-900">{formatGB(disk.totalBytes)}</strong> · 剩余{' '}
                <strong className="text-emerald-700">{formatGB(disk.freeBytes)}</strong>
              </>
            ) : disk.freeBytes != null ? (
              <>
                剩余可用 <strong className="text-emerald-700">{formatBytes(disk.freeBytes)}</strong>
              </>
            ) : (
              <span className="text-slate-400">连接并登录迅雷后显示磁盘空间</span>
            )}
          </span>
        </div>

        <div className="h-2.5 overflow-hidden rounded-full bg-slate-200/75 border border-white/60">
          {disk.usedPct != null ? (
            <div
              className={`h-full rounded-full transition-all duration-300 ${
                disk.usedPct >= 90
                  ? 'bg-rose-500'
                  : disk.usedPct >= 75
                    ? 'bg-amber-500'
                    : 'bg-[#5B4EFF]'
              }`}
              style={{ width: `${disk.usedPct}%` }}
            />
          ) : disk.freeBytes != null ? (
            <div className="h-full w-1/4 rounded-full bg-emerald-500/75" />
          ) : null}
        </div>
      </div>

      {/* 任务统计 */}
      <div className="grid grid-cols-3 gap-3 sm:gap-4">
        <div className="rounded-2xl border border-white/90 bg-white/80 p-3.5 sm:p-4 shadow-xs">
          <div className="text-[0.68rem] sm:text-xs font-bold text-slate-500">下载中</div>
          <div className="mt-1 text-xl sm:text-2xl font-extrabold text-[#5B4EFF] tabular-nums">
            {status.active_tasks_count}
          </div>
        </div>
        <div className="rounded-2xl border border-white/90 bg-white/80 p-3.5 sm:p-4 shadow-xs">
          <div className="text-[0.68rem] sm:text-xs font-bold text-slate-500 flex items-center gap-1">
            <span>已完成</span>
            <CheckCircle2 size={12} className="text-emerald-600" />
          </div>
          <div className="mt-1 text-xl sm:text-2xl font-extrabold text-emerald-700 tabular-nums">
            {status.completed_tasks_count}
          </div>
        </div>
        <div className="rounded-2xl border border-white/90 bg-white/80 p-3.5 sm:p-4 shadow-xs">
          <div className="text-[0.68rem] sm:text-xs font-bold text-slate-500">异常任务</div>
          <div
            className={`mt-1 text-xl sm:text-2xl font-extrabold tabular-nums ${
              status.error_tasks_count > 0 ? 'text-rose-600' : 'text-slate-800'
            }`}
          >
            {status.error_tasks_count}
          </div>
        </div>
      </div>

      {status.detail ? (
        <p className="rounded-2xl border border-slate-200/80 bg-white/65 px-4 py-2.5 text-xs font-medium text-slate-600 leading-relaxed">
          状态说明：{status.detail}
        </p>
      ) : null}
    </div>
  )
}

type HealthCardProps = {
  title: string
  subtitle: string
  value?: string
  isLoading: boolean
  isError: boolean
  isFetching: boolean
  onRetry: () => void
}

function HealthCard({ title, subtitle, value, isLoading, isError, isFetching, onRetry }: HealthCardProps) {
  const isHealthy = !isLoading && !isError && (value === 'ok' || value === 'ready')
  const state: 'loading' | 'healthy' | 'error' = isLoading ? 'loading' : isHealthy ? 'healthy' : 'error'

  return (
    <div className="glass-card p-6 flex items-center justify-between gap-4">
      <div className="min-w-0">
        <div className="text-xs font-bold text-slate-500 uppercase tracking-wider">{title}</div>
        <div className="mt-0.5 text-xs font-medium text-slate-500">{subtitle}</div>

        {state === 'loading' ? (
          <div className="mt-2.5 text-xl font-extrabold text-slate-500 flex items-center gap-2">
            <span>检测中…</span>
          </div>
        ) : state === 'healthy' ? (
          <div className="mt-2.5 text-2xl font-extrabold text-slate-900 flex items-center gap-2">
            <span>{value}</span>
            <ShieldCheck size={20} className="text-[#5B4EFF]" />
            <span className="rounded-full bg-[#EEECFF] px-2.5 py-0.5 text-xs font-bold text-[#5B4EFF]">正常</span>
          </div>
        ) : (
          <div className="mt-2.5 flex flex-wrap items-center gap-2.5">
            <span className="inline-flex items-center gap-1.5 text-lg font-extrabold text-rose-600">
              <AlertCircle size={19} className="shrink-0 text-rose-500" />
              {value && value !== 'error' ? `异常 (${value})` : '连接异常'}
            </span>
            <button
              type="button"
              onClick={onRetry}
              disabled={isFetching}
              className="quiet-button inline-flex min-h-9 items-center gap-1.5 rounded-full px-3 py-1 text-xs font-bold"
            >
              <RefreshCw size={13} className={isFetching ? 'animate-spin' : ''} />
              重试
            </button>
          </div>
        )}
      </div>

      <span
        aria-hidden="true"
        className={`h-3.5 w-3.5 shrink-0 rounded-full ${
          state === 'loading'
            ? 'bg-slate-400 animate-pulse'
            : state === 'healthy'
              ? 'bg-[#5B4EFF] shadow-[0_0_12px_rgba(91,78,255,0.65)]'
              : 'bg-rose-500 shadow-[0_0_10px_rgba(244,63,94,0.45)]'
        }`}
      />
    </div>
  )
}


