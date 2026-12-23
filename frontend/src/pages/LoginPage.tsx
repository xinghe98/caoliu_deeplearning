import { useState, type FormEvent } from 'react'
import { Navigate } from 'react-router-dom'
import { HttpError } from '../api/client'
import { useAuth } from '../hooks/useAuth'
import { Aperture, ArrowRight, Eye, EyeOff, Lock, User as UserIcon } from 'lucide-react'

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
    <div className="grid min-h-dvh place-items-center bg-canvas px-4 py-10 sm:py-16">
      <div className="w-full max-w-sm">
        <div className="mb-6 flex items-center gap-3 px-1">
          <span className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-accent text-accent-ink">
            <Aperture size={22} strokeWidth={2.2} />
          </span>
          <div className="min-w-0">
            <div className="text-base font-semibold tracking-tight text-ink">偏好筛选平台</div>
            <div className="text-xs text-subtle">个人偏好索引</div>
          </div>
        </div>

        <form onSubmit={onSubmit} className="ui-panel p-5 sm:p-7">
          <h1 className="text-xl font-semibold tracking-tight text-ink">
            {mode === 'setup' ? '初始化管理员账户' : '登录访问平台'}
          </h1>
          <p className="mt-1.5 text-xs leading-relaxed text-muted">
            用于局域网内的偏好沉淀、沉浸式打标与模型推荐服务。
          </p>

          <div className="mt-6 space-y-4">
            <div>
              <label
                htmlFor="login-username"
                className="mb-2 flex items-center gap-1.5 text-xs font-medium text-muted"
              >
                <UserIcon size={13} className="text-subtle" />
                <span>用户名</span>
              </label>
              <input
                id="login-username"
                className="ui-input min-h-12"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                autoComplete="username"
                required
              />
            </div>

            <div>
              <label
                htmlFor="login-password"
                className="mb-2 flex items-center gap-1.5 text-xs font-medium text-muted"
              >
                <Lock size={13} className="text-subtle" />
                <span>密码 {mode === 'setup' && '(最少 12 位)'}</span>
              </label>
              <div className="relative">
                <input
                  id="login-password"
                  type={showPassword ? 'text' : 'password'}
                  className="ui-input min-h-12 pr-12"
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
                  className="absolute right-1.5 top-1/2 grid h-11 w-11 -translate-y-1/2 place-items-center rounded-lg text-subtle transition-colors hover:text-ink cursor-pointer"
                >
                  {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                </button>
              </div>
            </div>
          </div>

          {error ? (
            <p
              role="alert"
              className="mt-4 rounded-xl border border-danger/40 bg-danger/10 px-3.5 py-2.5 text-xs font-medium leading-relaxed break-words text-danger"
            >
              {error}
            </p>
          ) : null}

          <button
            type="submit"
            disabled={submitting}
            className="ui-btn-primary mt-6 min-h-12 w-full"
          >
            <span>{submitting ? '提交验证中...' : mode === 'setup' ? '完成初始化并登录' : '立即登录'}</span>
            {!submitting && <ArrowRight size={17} />}
          </button>

          <button
            type="button"
            className="ui-btn-ghost mt-2 w-full text-xs"
            onClick={() => {
              setError('')
              setMode((current) => (current === 'login' ? 'setup' : 'login'))
            }}
          >
            {mode === 'login' ? '首次使用？点击初始化管理员' : '已有初始化账户？返回常规登录'}
          </button>
        </form>
      </div>
    </div>
  )
}
