import { useState, type FormEvent } from 'react'
import { Navigate } from 'react-router-dom'
import { HttpError } from '../api/client'
import { useAuth } from '../hooks/useAuth'
import { Sparkles, Lock, User as UserIcon, ArrowRight } from 'lucide-react'

export function LoginPage() {
  const { user, loading, login, setup } = useAuth()
  const [mode, setMode] = useState<'login' | 'setup'>('login')
  const [username, setUsername] = useState('owner')
  const [password, setPassword] = useState('')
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
    <div className="grid min-h-screen place-items-center bg-canvas px-4 py-12 relative overflow-hidden">
      {/* Background ambient lighting */}
      <div className="pointer-events-none absolute -top-40 -left-40 h-96 w-96 rounded-full bg-teal/10 blur-3xl" />
      <div className="pointer-events-none absolute -bottom-40 -right-40 h-96 w-96 rounded-full bg-like/10 blur-3xl" />

      <form 
        onSubmit={onSubmit} 
        className="w-full max-w-md rounded-3xl border border-line/80 glass-panel p-8 shadow-elevated transition-all duration-300 sm:p-10 relative z-10"
      >
        <div className="flex items-center gap-3 mb-4">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-ink text-panel shadow-sm">
            <Sparkles size={20} className="text-teal-soft" />
          </div>
          <div>
            <div className="eyebrow text-[0.68rem] tracking-wider">Preference Archive</div>
            <div className="text-xs font-bold text-teal">个人偏好处理平台</div>
          </div>
        </div>

        <h1 className="page-heading text-2xl font-extrabold text-ink">
          {mode === 'setup' ? '初始化管理员账户' : '登录访问平台'}
        </h1>
        <p className="mt-2 text-xs leading-relaxed text-muted">
          用于局域网内的偏好沉淀、沉浸式打标与 AI 模型推荐服务。
        </p>

        <div className="mt-6 space-y-4">
          <label className="block text-xs font-semibold text-ink">
            <span className="mb-1.5 flex items-center gap-1.5 text-muted">
              <UserIcon size={14} className="text-teal" /> 用户名
            </span>
            <input
              className="min-h-12 w-full rounded-xl border border-line/80 bg-canvas px-4 py-3 text-sm text-ink outline-none transition-all placeholder:text-muted/60 focus:border-teal focus:ring-2 focus:ring-teal/20"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              autoComplete="username"
              required
            />
          </label>

          <label className="block text-xs font-semibold text-ink">
            <span className="mb-1.5 flex items-center gap-1.5 text-muted">
              <Lock size={14} className="text-teal" /> 密 码 {mode === 'setup' && '(最少 12 位)'}
            </span>
            <input
              type="password"
              className="min-h-12 w-full rounded-xl border border-line/80 bg-canvas px-4 py-3 text-sm text-ink outline-none transition-all placeholder:text-muted/60 focus:border-teal focus:ring-2 focus:ring-teal/20"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete={mode === 'setup' ? 'new-password' : 'current-password'}
              minLength={mode === 'setup' ? 12 : 1}
              required
            />
          </label>
        </div>

        {error ? (
          <p role="alert" className="mt-4 rounded-xl border border-like/20 bg-like-soft p-3 text-xs font-semibold text-like">
            {error}
          </p>
        ) : null}

        <button
          type="submit"
          disabled={submitting}
          className="primary-button mt-6 w-full inline-flex items-center justify-center gap-2 text-sm font-semibold disabled:opacity-60 cursor-pointer"
        >
          <span>{submitting ? '提交验证中...' : mode === 'setup' ? '完成初始化并登录' : '立即登录'}</span>
          {!submitting && <ArrowRight size={16} />}
        </button>

        <button
          type="button"
          className="mt-4 w-full text-center text-xs font-semibold text-muted hover:text-teal transition-colors cursor-pointer"
          onClick={() => setMode((current) => (current === 'login' ? 'setup' : 'login'))}
        >
          {mode === 'login' ? '首次使用？点击初始化管理员' : '已有初始化账户？返回常规登录'}
        </button>
      </form>
    </div>
  )
}

