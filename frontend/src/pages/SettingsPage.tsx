import { useQuery } from '@tanstack/react-query'
import { healthApi } from '../api/endpoints'
import { Settings, ShieldCheck, Terminal, Server } from 'lucide-react'

export function SettingsPage() {
  const live = useQuery({ queryKey: ['health-live'], queryFn: healthApi.live })
  const ready = useQuery({ queryKey: ['health-ready'], queryFn: healthApi.ready })

  return (
    <div className="space-y-8 pb-16">
      <div className="border-b border-line/80 pb-5">
        <div className="eyebrow flex items-center gap-1.5">
          <Settings size={12} className="text-teal" />
          SYSTEM DIAGNOSTICS
        </div>
        <h1 className="page-heading mt-1 text-3xl font-extrabold text-ink">设置与系统健康</h1>
        <p className="mt-1.5 text-sm text-muted">监控 FastAPI 服务连通性与底层环境变量运维说明</p>
      </div>

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <HealthCard title="Live Check Probe" value={live.data?.status ?? (live.isError ? 'error' : '...')} />
        <HealthCard title="Ready Check Probe" value={ready.data?.status ?? (ready.isError ? 'error' : '...')} />
      </section>

      <section className="rounded-2xl border border-line/80 bg-panel p-6 shadow-subtle space-y-5 text-sm text-muted">
        <div>
          <h2 className="text-base font-bold text-ink flex items-center gap-2">
            <Server size={17} className="text-teal" /> 后端环境变量说明
          </h2>
          <ul className="mt-3 space-y-2 text-xs">
            <li className="flex items-center gap-2 rounded-xl bg-canvas p-2.5 border border-line/60">
              <code className="font-mono font-bold text-teal">ALLOWED_MEDIA_ROOTS</code>
              <span>允许本地引用的绝对媒体根路径 (多个使用分号 `;` 分隔)</span>
            </li>
            <li className="flex items-center gap-2 rounded-xl bg-canvas p-2.5 border border-line/60">
              <code className="font-mono font-bold text-teal">INGEST_API_KEY</code>
              <span>爬虫写入推送与采集 API 的认证密匙</span>
            </li>
            <li className="flex items-center gap-2 rounded-xl bg-canvas p-2.5 border border-line/60">
              <code className="font-mono font-bold text-teal">TRAINING_LABEL_THRESHOLD</code>
              <span>自动导出训练包样本增量阈值 (默认: 200)</span>
            </li>
            <li className="flex items-center gap-2 rounded-xl bg-canvas p-2.5 border border-line/60">
              <code className="font-mono font-bold text-teal">PLATFORM_DATA_DIR</code>
              <span>SQLite 数据库与训练快照 zip 存储目录</span>
            </li>
          </ul>
        </div>

        <div>
          <h2 className="text-base font-bold text-ink flex items-center gap-2 pt-2">
            <Terminal size={17} className="text-teal" /> 启动命令参考
          </h2>
          <pre className="mt-3 overflow-x-auto rounded-xl border border-line/80 bg-slate-950 p-4 text-xs font-mono text-slate-200 leading-relaxed shadow-sm">
{`# 启动后端 API 服务
python -m uvicorn platform_app.main:app --host 0.0.0.0 --port 8080

# 启动后台 Worker 预测进程
python -m platform_app.worker

# 前端开发构建 (Vite)
cd frontend
npm run dev

# 生产构建 (由 FastAPI 静态路由代理托管)
npm run build`}
          </pre>
        </div>

        <p className="text-xs text-muted/80 pt-2 border-t border-line/60">
          注意：媒体文件为本地路径原地索引，平台内部不独立复制全量资源文件，请保持爬虫数据目录所在路径持久可读。
        </p>
      </section>
    </div>
  )
}

function HealthCard({ title, value }: { title: string; value: string }) {
  const isOk = value === 'ok'
  return (
    <div className="rounded-2xl border border-line/80 bg-panel p-5 shadow-subtle flex items-center justify-between">
      <div>
        <div className="text-xs font-semibold text-muted uppercase">{title}</div>
        <div className="mt-1 text-xl font-extrabold text-ink flex items-center gap-2">
          <span>{value}</span>
          {isOk && <ShieldCheck size={18} className="text-teal" />}
        </div>
      </div>
      <span className={`h-3 w-3 rounded-full ${isOk ? 'bg-teal animate-pulse' : 'bg-like'}`} />
    </div>
  )
}

