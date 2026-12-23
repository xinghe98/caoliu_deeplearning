import { NavLink, Outlet, useLocation } from 'react-router-dom'
import {
  Activity,
  Aperture,
  Clapperboard,
  Database,
  History,
  Images,
  LogOut,
  Menu,
  Package,
  Settings,
  UserRound,
  X,
} from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { useAuth } from '../hooks/useAuth'

const nav = [
  { to: '/review', label: '待筛选', icon: Clapperboard },
  { to: '/library', label: '内容库', icon: Images },
  { to: '/labels', label: '标签', icon: History },
  { to: '/training', label: '训练', icon: Package },
  { to: '/models', label: '模型', icon: Database },
  { to: '/crawler', label: '任务', icon: Activity },
  { to: '/settings', label: '设置', icon: Settings },
]

function BrandMark() {
  return (
    <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-accent text-accent-ink">
      <Aperture size={19} strokeWidth={2.2} />
    </span>
  )
}

export function AppLayout() {
  const { user, logout } = useAuth()
  const [menuOpen, setMenuOpen] = useState(false)
  const location = useLocation()
  const menuButtonRef = useRef<HTMLButtonElement | null>(null)
  const closeButtonRef = useRef<HTMLButtonElement | null>(null)
  const dialogRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    setMenuOpen(false)
  }, [location.pathname])

  useEffect(() => {
    if (!menuOpen) return
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    closeButtonRef.current?.focus()

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault()
        setMenuOpen(false)
        return
      }
      if (event.key === 'Tab' && dialogRef.current) {
        const focusables = dialogRef.current.querySelectorAll<HTMLElement>(
          'a[href], button:not(:disabled)',
        )
        if (focusables.length === 0) return
        const first = focusables[0]
        const last = focusables[focusables.length - 1]
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault()
          last.focus()
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault()
          first.focus()
        }
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => {
      document.body.style.overflow = previousOverflow
      window.removeEventListener('keydown', onKeyDown)
      menuButtonRef.current?.focus()
    }
  }, [menuOpen])

  const currentNav = nav.find((item) => location.pathname.startsWith(item.to))
  const pageLabel =
    location.pathname.startsWith('/library/') && location.pathname !== '/library'
      ? '内容详情'
      : (currentNav?.label ?? '导航')

  return (
    <div className="min-h-dvh bg-canvas text-ink">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-[80] focus:rounded-lg focus:bg-accent focus:px-4 focus:py-2.5 focus:text-sm focus:font-semibold focus:text-accent-ink"
      >
        跳到主要内容
      </a>

      {/* Desktop sidebar */}
      <aside className="hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:flex lg:w-60 lg:flex-col lg:border-r lg:border-line lg:bg-surface">
        <div className="flex h-16 shrink-0 items-center border-b border-line px-5">
          <NavLink to="/review" className="flex min-w-0 items-center gap-3">
            <BrandMark />
            <span className="min-w-0">
              <span className="block truncate text-[15px] font-semibold tracking-tight text-ink">
                偏好筛选平台
              </span>
              <span className="block text-[11px] text-subtle">个人偏好索引</span>
            </span>
          </NavLink>
        </div>

        <nav aria-label="主导航" className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
          {nav.map((item) => {
            const Icon = item.icon
            return (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  [
                    'flex min-h-11 items-center gap-3 rounded-xl px-3 text-sm font-medium transition-colors duration-150',
                    isActive
                      ? 'bg-accent font-semibold text-accent-ink'
                      : 'text-muted hover:bg-elevated hover:text-ink',
                  ].join(' ')
                }
              >
                <Icon size={18} className="shrink-0" strokeWidth={1.9} />
                <span className="truncate">{item.label}</span>
              </NavLink>
            )
          })}
        </nav>

        <div className="border-t border-line p-3">
          <div className="flex items-center justify-between gap-2 px-1">
            <div className="flex min-w-0 items-center gap-2.5">
              <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-elevated text-muted">
                <UserRound size={16} />
              </span>
              <span className="min-w-0 truncate text-xs font-medium text-ink">
                {user?.username}
              </span>
            </div>
            <button
              type="button"
              onClick={() => void logout()}
              className="ui-btn-ghost h-11 w-11 shrink-0 px-0"
              title="退出登录"
              aria-label="退出登录"
            >
              <LogOut size={16} />
            </button>
          </div>
        </div>
      </aside>

      {/* Mobile / tablet compact header */}
      <header className="sticky top-0 z-30 border-b border-line bg-canvas/95 pt-[env(safe-area-inset-top,0px)] backdrop-blur-sm lg:hidden">
        <div className="flex h-14 items-center justify-between gap-2 px-3 sm:px-5">
          <NavLink to="/review" className="flex min-h-11 min-w-0 items-center gap-2.5">
            <BrandMark />
            <span className="truncate text-[15px] font-semibold tracking-tight text-ink">
              偏好筛选平台
            </span>
          </NavLink>

          <button
            ref={menuButtonRef}
            type="button"
            aria-expanded={menuOpen}
            aria-controls="mobile-nav-sheet"
            aria-label={`打开导航菜单，当前位于${pageLabel}`}
            onClick={() => setMenuOpen((open) => !open)}
            className="flex min-h-11 shrink-0 items-center gap-2 rounded-xl border border-line-strong bg-surface px-3 text-xs font-medium text-ink transition-colors hover:bg-elevated"
          >
            <span>{pageLabel}</span>
            <Menu size={16} className="text-muted" />
          </button>
        </div>
      </header>

      <main
        id="main-content"
        className="min-w-0 lg:pl-60"
      >
        <div className="mx-auto w-full max-w-[1440px] px-3 py-4 sm:px-5 sm:py-6 lg:px-9 lg:py-8">
          <Outlet />
        </div>
      </main>

      {menuOpen && typeof document !== 'undefined'
        ? createPortal(
            <div className="fixed inset-0 z-[60] lg:hidden">
              <div
                aria-hidden="true"
                className="absolute inset-0 bg-canvas/80 animate-in"
                onClick={() => setMenuOpen(false)}
              />
              <div
                id="mobile-nav-sheet"
                ref={dialogRef}
                role="dialog"
                aria-modal="true"
                aria-label="主导航"
                className="absolute inset-x-0 bottom-0 max-h-[85dvh] overflow-y-auto rounded-t-2xl border-t border-line-strong bg-surface px-4 pt-2.5 pb-[max(1rem,env(safe-area-inset-bottom,0px))] animate-in slide-in-from-bottom-4"
              >
                <div aria-hidden="true" className="mx-auto mb-2 h-1 w-10 rounded-full bg-line-strong" />
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-subtle">全部页面</span>
                  <button
                    ref={closeButtonRef}
                    type="button"
                    aria-label="关闭导航菜单"
                    onClick={() => setMenuOpen(false)}
                    className="ui-btn-ghost h-11 w-11 px-0"
                  >
                    <X size={18} />
                  </button>
                </div>

                <nav aria-label="移动端主导航" className="mt-1 grid grid-cols-2 gap-2">
                  {nav.map((item) => {
                    const Icon = item.icon
                    return (
                      <NavLink
                        key={item.to}
                        to={item.to}
                        onClick={() => setMenuOpen(false)}
                        className={({ isActive }) =>
                          [
                            'flex min-h-12 items-center gap-2.5 rounded-xl border px-3.5 text-sm font-medium transition-colors',
                            isActive
                              ? 'border-accent bg-accent font-semibold text-accent-ink'
                              : 'border-line bg-canvas text-ink hover:bg-elevated',
                          ].join(' ')
                        }
                      >
                        <Icon size={18} className="shrink-0" strokeWidth={1.9} />
                        <span className="truncate">{item.label}</span>
                      </NavLink>
                    )
                  })}
                </nav>

                <div className="mt-4 flex items-center justify-between gap-3 border-t border-line pt-3">
                  <div className="flex min-w-0 items-center gap-2 text-xs text-muted">
                    <UserRound size={15} className="shrink-0" />
                    <span className="truncate text-ink">{user?.username}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      setMenuOpen(false)
                      void logout()
                    }}
                    className="ui-btn-secondary shrink-0"
                  >
                    <LogOut size={15} />
                    退出登录
                  </button>
                </div>
              </div>
            </div>,
            document.body,
          )
        : null}
    </div>
  )
}
