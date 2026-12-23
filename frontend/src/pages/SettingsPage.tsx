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
      className: 'bg-jade/12 text-jade',
      dotClass: 'bg-jade',
    }
  }
  if (status.reachable && !status.logged_in) {
    return {
      text: '需前往迅雷面板扫码登录',
      className: 'bg-warn/12 text-warn',
      dotClass: 'bg-warn',
    }
  }
  return {
    text: status.configured ? '未连接' : '未连接（尚未配置）',
    className: 'bg-danger/12 text-danger',
    dotClass: 'bg-danger',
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
    <div className="space-y-6 pb-8 sm:space-y-8">
      <header className="border-b border-line pb-4 sm:pb-5">
        <h1 className="text-xl font-semibold tracking-tight text-ink sm:text-2xl">设置与系统健康</h1>
        <p className="mt-1 text-xs text-muted sm:text-sm">
          监控 FastAPI 服务连通性、NAS 迅雷远程下载状态与底层环境变量运维说明
        </p>
      </header>

      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 sm:gap-4">
        <HealthCard
          title="存活探针"
          subtitle="FastAPI 进程存活探针 (/health/live)"
          value={live.data?.status}
          isLoading={live.isLoading}
          isError={live.isError}
          isFetching={live.isFetching}
          onRetry={() => void live.refetch()}
        />
        <HealthCard
          title="就绪探针"
          subtitle="数据库与目录就绪探针 (/health/ready)"
          value={ready.data?.status}
          isLoading={ready.isLoading}
          isError={ready.isError}
          isFetching={ready.isFetching}
          onRetry={() => void ready.refetch()}
        />
      </section>

      {/* NAS 迅雷远程下载诊断面板 */}
      <section className="ui-panel space-y-5 p-4 sm:p-6">
        <div className="flex flex-col gap-3 border-b border-line pb-4 sm:flex-row sm:items-start sm:justify-between">
          <div className="min-w-0 space-y-1">
            <h2 className="flex flex-wrap items-center gap-2 text-base font-semibold text-ink">
              <Download size={18} className="shrink-0 text-accent" />
              <span>NAS 迅雷远程下载</span>
              <code className="font-mono text-xs font-normal text-subtle">cnk3x/xunlei</code>
            </h2>
            <p className="text-xs leading-relaxed text-muted">
              诊断远程容器连通性、账号登录态、默认存储容量与下载队列进度
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {xunlei.data ? (
              (() => {
                const badge = connectionBadge(xunlei.data)
                return (
                  <span className={`ui-badge ${badge.className}`}>
                    <span className={`h-2 w-2 shrink-0 rounded-full ${badge.dotClass}`} />
                    {badge.text}
                  </span>
                )
              })()
            ) : null}

            <button
              type="button"
              disabled={syncMutation.isPending || xunlei.isLoading}
              onClick={() => syncMutation.mutate()}
              className="ui-btn-secondary shrink-0 text-xs"
            >
              <RefreshCw
                size={14}
                className={`text-accent ${syncMutation.isPending ? 'animate-spin' : ''}`}
              />
              <span>{syncMutation.isPending ? '同步中…' : '立即同步任务状态'}</span>
            </button>
          </div>
        </div>

        {xunlei.isLoading ? (
          <div aria-busy="true" aria-label="正在加载迅雷诊断状态" className="animate-pulse space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="h-16 rounded-xl bg-elevated" />
              <div className="h-16 rounded-xl bg-elevated" />
            </div>
            <div className="h-12 rounded-xl bg-elevated" />
            <div className="grid grid-cols-3 gap-3">
              <div className="h-16 rounded-xl bg-elevated" />
              <div className="h-16 rounded-xl bg-elevated" />
              <div className="h-16 rounded-xl bg-elevated" />
            </div>
          </div>
        ) : xunlei.isError || !xunlei.data ? (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-danger/40 bg-danger/10 p-4 text-xs text-danger"
          >
            <div className="flex min-w-0 items-center gap-2">
              <AlertTriangle size={16} className="shrink-0" />
              <span className="min-w-0 break-words font-medium">
                {xunlei.error instanceof HttpError
                  ? xunlei.error.detail
                  : '无法读取迅雷诊断状态，请检查后端服务是否已启动。'}
              </span>
            </div>
            <button
              type="button"
              onClick={() => void xunlei.refetch()}
              className="ui-btn-secondary shrink-0 text-xs"
            >
              重试检测
            </button>
          </div>
        ) : (
          <XunleiDiagnosticContent status={xunlei.data} />
        )}
      </section>

      <section className="ui-panel space-y-6 p-4 sm:p-6">
        <div className="space-y-4">
          <h2 className="flex items-center gap-2 text-base font-semibold text-ink">
            <Server size={18} className="shrink-0 text-accent" />
            <span>后端环境变量说明</span>
          </h2>
          <ul className="divide-y divide-line border-y border-line">
            {ENV_VARS.map((item) => (
              <li
                key={item.name}
                className="flex flex-col items-start gap-1.5 py-3 sm:flex-row sm:items-baseline sm:gap-4"
              >
                <code className="shrink-0 font-mono text-xs font-semibold break-all text-accent">
                  {item.name}
                </code>
                <span className="min-w-0 text-xs leading-relaxed text-muted sm:text-sm">
                  {item.description}
                </span>
              </li>
            ))}
          </ul>
        </div>

        <div className="space-y-3 border-t border-line pt-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-base font-semibold text-ink">
              <Terminal size={18} className="shrink-0 text-accent" />
              <span>启动命令参考</span>
            </h2>
            <button
              type="button"
              onClick={() => void handleCopyCommands()}
              className="ui-btn-secondary shrink-0 text-xs"
            >
              {copied ? <Check size={14} className="text-jade" /> : <Copy size={14} className="text-accent" />}
              <span>{copied ? '已复制' : '一键复制'}</span>
            </button>
          </div>
          <pre className="mt-1 max-w-full overflow-x-auto rounded-xl border border-line bg-canvas p-3.5 font-mono text-xs leading-relaxed text-ink">
            {STARTUP_COMMANDS}
          </pre>
        </div>

        <p className="border-t border-line pt-4 text-xs leading-relaxed text-subtle">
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
      <dl className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div className="min-w-0">
          <dt className="text-xs font-medium text-muted">服务地址与版本</dt>
          <dd className="mt-1.5 space-y-1.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <code className="block min-w-0 font-mono text-xs break-all text-ink sm:text-sm">
                {status.url || '尚未配置 XUNLEI_URL'}
              </code>
              {canOpenUrl ? (
                <a
                  href={status.url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex min-h-9 shrink-0 items-center gap-1 rounded-lg bg-accent/12 px-2.5 text-xs font-medium text-accent transition-colors hover:bg-accent/20"
                >
                  打开面板 <ExternalLink size={12} />
                </a>
              ) : null}
            </div>
            {status.version || status.runner_phase ? (
              <p className="text-xs text-subtle">
                {status.version ? `版本 ${status.version}` : ''}
                {status.version && status.runner_phase ? ' · ' : ''}
                {status.runner_phase ? `运行阶段 ${status.runner_phase}` : ''}
              </p>
            ) : null}
          </dd>
        </div>

        <div className="min-w-0">
          <dt className="text-xs font-medium text-muted">默认下载路径</dt>
          <dd className="mt-1.5 space-y-1.5">
            <code className="block font-mono text-xs break-all text-ink sm:text-sm">
              {status.default_download_path || '待连接迅雷读取'}
            </code>
            <p className="text-xs text-subtle">
              推送任务时默认在此目录下按清洗标题创建归档文件夹
            </p>
          </dd>
        </div>
      </dl>

      {/* 磁盘容量进度条 */}
      <div className="space-y-2.5 border-t border-line pt-4">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="inline-flex items-center gap-1.5 font-medium text-ink">
            <HardDrive size={14} className="shrink-0 text-accent" />
            NAS 下载目录磁盘容量
          </span>
          <span className="tabular-nums text-muted">
            {disk.totalBytes != null ? (
              <>
                已用 <strong className="font-semibold text-ink">{formatGB(disk.usedBytes)}</strong> / 总计{' '}
                <strong className="font-semibold text-ink">{formatGB(disk.totalBytes)}</strong> · 剩余{' '}
                <strong className="font-semibold text-jade">{formatGB(disk.freeBytes)}</strong>
              </>
            ) : disk.freeBytes != null ? (
              <>
                剩余可用 <strong className="font-semibold text-jade">{formatBytes(disk.freeBytes)}</strong>
              </>
            ) : (
              <span className="text-subtle">连接并登录迅雷后显示磁盘空间</span>
            )}
          </span>
        </div>

        {disk.usedPct != null ? (
          <div
            className="ui-progress"
            role="progressbar"
            aria-valuenow={disk.usedPct}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label="NAS 下载目录磁盘使用率"
          >
            <div
              className={`ui-progress-fill ${
                disk.usedPct >= 90
                  ? 'bg-danger'
                  : disk.usedPct >= 75
                    ? 'bg-warn'
                    : 'bg-jade'
              }`}
              style={{ transform: `scaleX(${disk.usedPct / 100})` }}
            />
          </div>
        ) : disk.freeBytes != null ? (
          <div className="ui-progress">
            <div
              className="ui-progress-fill bg-jade"
              style={{ transform: 'scaleX(0.25)' }}
            />
          </div>
        ) : (
          <div className="ui-progress" />
        )}
      </div>

      {/* 任务统计 */}
      <div className="grid grid-cols-3 divide-x divide-line rounded-xl border border-line py-3">
        <div className="min-w-0 px-2 text-center">
          <div className="text-xs text-muted">下载中</div>
          <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-ink sm:text-2xl">
            {status.active_tasks_count}
          </div>
        </div>
        <div className="min-w-0 px-2 text-center">
          <div className="inline-flex items-center justify-center gap-1 text-xs text-muted">
            <span>已完成</span>
            <CheckCircle2 size={12} className="shrink-0 text-jade" />
          </div>
          <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-jade sm:text-2xl">
            {status.completed_tasks_count}
          </div>
        </div>
        <div className="min-w-0 px-2 text-center">
          <div className="text-xs text-muted">异常任务</div>
          <div
            className={`mt-1 font-mono text-xl font-semibold tabular-nums sm:text-2xl ${
              status.error_tasks_count > 0 ? 'text-danger' : 'text-ink'
            }`}
          >
            {status.error_tasks_count}
          </div>
        </div>
      </div>

      {status.detail ? (
        <p className="text-xs leading-relaxed break-words text-muted">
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
    <div className="ui-panel flex min-w-0 items-center justify-between gap-3 p-4 sm:p-5">
      <div className="min-w-0">
        <div className="text-sm font-semibold text-ink">{title}</div>
        <div className="mt-0.5 text-xs text-subtle break-words">{subtitle}</div>

        {state === 'loading' ? (
          <div className="mt-2.5 text-sm font-medium text-muted">检测中…</div>
        ) : state === 'healthy' ? (
          <div className="mt-2.5 flex flex-wrap items-center gap-2">
            <span className="font-mono text-lg font-semibold text-ink">{value}</span>
            <ShieldCheck size={17} className="shrink-0 text-jade" />
            <span className="ui-badge bg-jade/12 text-jade">正常</span>
          </div>
        ) : (
          <div className="mt-2.5 flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 text-sm font-medium text-danger">
              <AlertCircle size={16} className="shrink-0" />
              <span>{value && value !== 'error' ? `异常 (${value})` : '连接异常'}</span>
            </span>
            <button
              type="button"
              onClick={onRetry}
              disabled={isFetching}
              className="ui-btn-secondary h-11 px-3 text-xs"
            >
              <RefreshCw size={13} className={isFetching ? 'animate-spin' : ''} />
              重试
            </button>
          </div>
        )}
      </div>

      <span
        aria-hidden="true"
        className={`h-2 w-2 shrink-0 rounded-full ${
          state === 'loading'
            ? 'bg-subtle animate-pulse'
            : state === 'healthy'
              ? 'bg-jade'
              : 'bg-danger'
        }`}
      />
    </div>
  )
}
