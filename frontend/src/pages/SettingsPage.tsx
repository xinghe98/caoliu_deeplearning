import { useQuery } from '@tanstack/react-query'
import { healthApi } from '../api/endpoints'
import { Settings, ShieldCheck, Terminal, Server } from 'lucide-react'

export function SettingsPage() {
  const live = useQuery({ queryKey: ['health-live'], queryFn: healthApi.live })
  const ready = useQuery({ queryKey: ['health-ready'], queryFn: healthApi.ready })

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
        <HealthCard title="Live Check Probe" value={live.data?.status ?? (live.isError ? 'error' : '...')} />
        <HealthCard title="Ready Check Probe" value={ready.data?.status ?? (ready.isError ? 'error' : '...')} />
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
            <li className="flex items-center gap-3 rounded-2xl border border-white/90 bg-white/80 backdrop-blur-md p-3.5 shadow-xs">
              <code className="font-mono font-extrabold text-[#5B4EFF] bg-[#5B4EFF]/10 px-2.5 py-1 rounded-full">ALLOWED_MEDIA_ROOTS</code>
              <span className="text-slate-700">允许本地引用的绝对媒体根路径 (多个使用分号 `;` 分隔)</span>
            </li>
            <li className="flex items-center gap-3 rounded-2xl border border-white/90 bg-white/80 backdrop-blur-md p-3.5 shadow-xs">
              <code className="font-mono font-extrabold text-[#5B4EFF] bg-[#5B4EFF]/10 px-2.5 py-1 rounded-full">INGEST_API_KEY</code>
              <span className="text-slate-700">爬虫写入推送与采集 API 的认证密匙</span>
            </li>
            <li className="flex items-center gap-3 rounded-2xl border border-white/90 bg-white/80 backdrop-blur-md p-3.5 shadow-xs">
              <code className="font-mono font-extrabold text-[#5B4EFF] bg-[#5B4EFF]/10 px-2.5 py-1 rounded-full">TRAINING_LABEL_THRESHOLD</code>
              <span className="text-slate-700">自动导出训练包样本增量阈值 (默认: 200)</span>
            </li>
            <li className="flex items-center gap-3 rounded-2xl border border-white/90 bg-white/80 backdrop-blur-md p-3.5 shadow-xs">
              <code className="font-mono font-extrabold text-[#5B4EFF] bg-[#5B4EFF]/10 px-2.5 py-1 rounded-full">PLATFORM_DATA_DIR</code>
              <span className="text-slate-700">SQLite 数据库与训练快照 zip 存储目录</span>
            </li>
          </ul>
        </div>

        <div>
          <h2 className="text-lg font-extrabold text-slate-900 flex items-center gap-2.5 pt-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#5B4EFF]/15 text-[#5B4EFF]">
              <Terminal size={18} />
            </div>
            启动命令参考
          </h2>
          <pre className="mt-4 overflow-x-auto rounded-3xl dark-card p-5 text-xs font-mono text-indigo-200 leading-relaxed shadow-xl">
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

        <p className="text-xs text-slate-500 font-medium pt-3 border-t border-slate-200/80">
          注意：媒体文件为本地路径原地索引，平台内部不独立复制全量资源文件，请保持爬虫数据目录所在路径持久可读。
        </p>
      </section>
    </div>
  )
}

function HealthCard({ title, value }: { title: string; value: string }) {
  const isOk = value === 'ok'
  return (
    <div className="glass-card p-6 flex items-center justify-between">
      <div>
        <div className="text-xs font-bold text-slate-500 uppercase tracking-wider">{title}</div>
        <div className="mt-1.5 text-2xl font-extrabold text-slate-900 flex items-center gap-2">
          <span>{value}</span>
          {isOk && <ShieldCheck size={20} className="text-[#5B4EFF]" />}
        </div>
      </div>
      <span className={`h-3.5 w-3.5 rounded-full ${isOk ? 'bg-[#5B4EFF] animate-pulse shadow-[0_0_12px_#5B4EFF]' : 'bg-rose-500'}`} />
    </div>
  )
}


