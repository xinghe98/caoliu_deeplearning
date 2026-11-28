import { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { AlertCircle, Check, Copy, RefreshCw, Server, Settings, ShieldCheck, Terminal } from 'lucide-react'
import { copyText } from '../api/client'
import { healthApi } from '../api/endpoints'
import { useToast } from '../components/Toast'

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
]

export function SettingsPage() {
  const live = useQuery({ queryKey: ['health-live'], queryFn: healthApi.live })
  const ready = useQuery({ queryKey: ['health-ready'], queryFn: healthApi.ready })
  const { push } = useToast()
  const [copied, setCopied] = useState(false)
  const copyTimerRef = useRef<number | null>(null)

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
        <p className="mt-1.5 text-sm text-slate-600 font-medium">监控 FastAPI 服务连通性与底层环境变量运维说明</p>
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


