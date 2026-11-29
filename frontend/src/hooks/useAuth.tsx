import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import { authApi } from '../api/endpoints'
import { HttpError } from '../api/client'
import type { SessionRead } from '../api/types'

type AuthState = {
  user: SessionRead | null
  loading: boolean
  needsSetup: boolean
  refresh: () => Promise<void>
  login: (username: string, password: string) => Promise<void>
  setup: (username: string, password: string) => Promise<void>
  logout: () => Promise<void>
}

const AuthContext = createContext<AuthState | null>(null)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<SessionRead | null>(null)
  const [loading, setLoading] = useState(true)
  const [needsSetup, setNeedsSetup] = useState(false)

  const refresh = useCallback(async () => {
    try {
      const session = await authApi.session()
      setUser(session)
      setNeedsSetup(false)
    } catch (error) {
      setUser(null)
      if (error instanceof HttpError && error.status === 401) {
        // Unknown whether setup is needed until login/setup fails with 409/other.
        setNeedsSetup(false)
      }
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  useEffect(() => {
    const handleUnauthorized = () => {
      setUser(null)
      setNeedsSetup(false)
      setLoading(false)
    }
    window.addEventListener('auth:unauthorized', handleUnauthorized)
    return () => window.removeEventListener('auth:unauthorized', handleUnauthorized)
  }, [])

  const login = useCallback(async (username: string, password: string) => {
    const session = await authApi.login(username, password)
    setUser(session)
    setNeedsSetup(false)
  }, [])

  const setup = useCallback(async (username: string, password: string) => {
    const session = await authApi.setup(username, password)
    setUser(session)
    setNeedsSetup(false)
  }, [])

  const logout = useCallback(async () => {
    try {
      await authApi.logout()
    } finally {
      setUser(null)
    }
  }, [])

  const value = useMemo(
    () => ({ user, loading, needsSetup, refresh, login, setup, logout }),
    [user, loading, needsSetup, refresh, login, setup, logout],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth() {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth must be used within AuthProvider')
  return ctx
}

export function RequireAuth({ children }: { children: ReactNode }) {
  const { user, loading } = useAuth()
  const navigate = useNavigate()

  useEffect(() => {
    if (!loading && !user) navigate('/login', { replace: true })
  }, [loading, user, navigate])

  if (loading) {
    return (
      <div className="grid min-h-screen place-items-center px-4" role="status" aria-live="polite">
        <div className="glass-card flex w-full max-w-xs flex-col items-center gap-3.5 px-8 py-7 text-center">
          <span
            aria-hidden="true"
            className="inline-block h-8 w-8 animate-spin rounded-full border-3 border-[#5B4EFF]/20 border-t-[#5B4EFF]"
          />
          <div className="space-y-1">
            <p className="text-sm font-bold text-slate-900">正在检查登录状态…</p>
            <p className="text-xs font-medium text-slate-500">正在同步本地会话信息</p>
          </div>
        </div>
      </div>
    )
  }
  if (!user) return null
  return children
}
