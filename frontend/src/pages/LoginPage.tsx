import { useState, type FormEvent } from 'react'
import { Navigate } from 'react-router-dom'
import { HttpError } from '../api/client'
import { useAuth } from '../hooks/useAuth'
import { ArrowRight, Eye, EyeOff, Lock, Sparkles, User as UserIcon } from 'lucide-react'

export function LoginPage() {
  const { user, loading, login, setup } = useAuth()
  const [mode, setMode] = useState<'login' | 'setup'>('login')
  const [username, setUsername] = useState('owner')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)

  if (!loading && user) return <Navigate to="/review" replace />

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    setSubmitting(true)
    setError('')
    try {
      if (mode === 'setup') await setup(username, password)
      else await login(username, password)
    } catch (err) {
      if (err instanceof HttpError && err.status === 409 && mode === 'setup') {
        setError('管理员已被初始化，请直接使用账号登录')
        setMode('login')
      } else if (err instanceof HttpError) {
        setError(err.detail)
      } else {
        setError('登录认证失败')
      }
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="grid min-h-screen place-items-center px-4 py-12 relative overflow-hidden">
      {/* Background ambient purple lighting flares */}
      <div className="pointer-events-none absolute -top-40 -left-40 h-[500px] w-[500px] rounded-full bg-[#5B4EFF]/20 blur-[120px]" />
      <div className="pointer-events-none absolute -bottom-40 -right-40 h-[500px] w-[500px] rounded-full bg-purple-500/20 blur-[120px]" />
      <div className="pointer-events-none absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 h-[400px] w-[400px] rounded-full bg-indigo-400/15 blur-[100px]" />

      <form
        onSubmit={onSubmit}
        className="w-full max-w-md rounded-[2.5rem] glass-card p-8 shadow-2xl sm:p-10 relative z-10 border border-white/90 bg-white/75 backdrop-blur-2xl"
      >
        <div className="flex items-center gap-3.5 mb-6">
          <div className="flex h-12 w-12 items-center justify-center rounded-full bg-gradient-to-br from-[#6C5CE7] to-[#5B4EFF] text-white shadow-[0_6px_18px_rgba(91,78,255,0.4)]">
            <Sparkles size={22} className="text-white" />
          </div>
          <div>
            <div className="text-[0.65rem] font-bold uppercase tracking-widest text-[#5B4EFF]">PREFERENCE</div>
            <div className="text-sm font-extrabold text-slate-900">偏好筛选平台</div>
          </div>
        </div>

        <h1 className="page-heading text-2xl md:text-3xl font-extrabold text-slate-900 tracking-tight">
          {mode === 'setup' ? '初始化管理员账户' : '登录访问平台'}
        </h1>
        <p className="mt-2 text-xs leading-relaxed text-slate-600 font-medium">
          用于局域网内的偏好沉淀、沉浸式打标与 AI 模型推荐服务。
        </p>

        <div className="mt-8 space-y-4">
          <div>
            <label htmlFor="login-username" className="mb-2 flex items-center gap-1.5 text-xs font-bold text-slate-600">
              <UserIcon size={14} className="text-[#5B4EFF]" /> 用户名
            </label>
            <input
              id="login-username"
              className="min-h-12 w-full rounded-2xl border border-white/90 bg-white/80 px-4 py-3 text-sm text-slate-900 outline-none transition-all placeholder:text-slate-400 focus:border-[#5B4EFF] focus:bg-white focus:ring-4 focus:ring-[#5B4EFF]/15 font-medium shadow-xs"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              autoComplete="username"
              required
            />
          </div>

          <div>
            <label htmlFor="login-password" className="mb-2 flex items-center gap-1.5 text-xs font-bold text-slate-600">
              <Lock size={14} className="text-[#5B4EFF]" /> 密码 {mode === 'setup' && '(最少 12 位)'}
            </label>
            <div className="relative">
              <input
                id="login-password"
                type={showPassword ? 'text' : 'password'}
                className="min-h-12 w-full rounded-2xl border border-white/90 bg-white/80 py-3 pr-12 pl-4 text-sm text-slate-900 outline-none transition-all placeholder:text-slate-400 focus:border-[#5B4EFF] focus:bg-white focus:ring-4 focus:ring-[#5B4EFF]/15 font-medium shadow-xs"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                autoComplete={mode === 'setup' ? 'new-password' : 'current-password'}
                minLength={mode === 'setup' ? 12 : 1}
                required
              />
              <button
                type="button"
                aria-label={showPassword ? '隐藏密码' : '显示密码'}
                aria-pressed={showPassword}
                onClick={() => setShowPassword((visible) => !visible)}
                className="absolute top-1/2 right-2 -translate-y-1/2 grid min-h-9 min-w-9 h-9 w-9 place-items-center rounded-xl text-slate-400 hover:bg-slate-100 hover:text-slate-700 transition-colors cursor-pointer"
              >
                {showPassword ? <EyeOff size={17} /> : <Eye size={17} />}
              </button>
            </div>
          </div>
        </div>

        {error ? (
          <p role="alert" className="mt-4 rounded-2xl border border-rose-200 bg-rose-500/10 p-3.5 text-xs font-bold text-rose-600">
            {error}
          </p>
        ) : null}

        <button
          type="submit"
          disabled={submitting}
          className="primary-button mt-7 w-full inline-flex items-center justify-center gap-2.5 text-sm font-bold rounded-full py-3.5"
        >
          <span>{submitting ? '提交验证中...' : mode === 'setup' ? '完成初始化并登录' : '立即登录'}</span>
          {!submitting && <ArrowRight size={18} />}
        </button>

        <button
          type="button"
          className="mt-4 inline-flex min-h-10 w-full items-center justify-center rounded-full px-4 text-center text-xs font-bold text-slate-600 hover:text-[#5B4EFF] transition-colors cursor-pointer"
          onClick={() => {
            setError('')
            setMode((current) => (current === 'login' ? 'setup' : 'login'))
          }}
        >
          {mode === 'login' ? '首次使用？点击初始化管理员' : '已有初始化账户？返回常规登录'}
        </button>
      </form>
    </div>
  )
}


