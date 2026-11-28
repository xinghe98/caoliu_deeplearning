import { NavLink, Outlet, useLocation } from 'react-router-dom'
import {
  BookmarkCheck,
  Clapperboard,
  Database,
  History,
  Library,
  LogOut,
  Menu,
  Settings,
  Sparkles,
  User as UserIcon,
  X,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { useAuth } from '../hooks/useAuth'

const nav = [
  { to: '/review', label: '待筛选', icon: Clapperboard },
  { to: '/library', label: '内容库', icon: Library },
  { to: '/labels', label: '标签', icon: History },
  { to: '/training', label: '训练', icon: Sparkles },
  { to: '/models', label: '模型', icon: Database },
  { to: '/crawler', label: '任务', icon: BookmarkCheck },
  { to: '/settings', label: '设置', icon: Settings },
]

export function AppLayout() {
  const { user, logout } = useAuth()
  const [menuOpen, setMenuOpen] = useState(false)
  const location = useLocation()

  useEffect(() => {
    setMenuOpen(false)
  }, [location.pathname])

  useEffect(() => {
    if (!menuOpen) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setMenuOpen(false)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [menuOpen])

  return (
    <div className="min-h-screen flex flex-col">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:absolute focus:top-3 focus:left-3 focus:z-50 focus:rounded-full focus:bg-[#5B4EFF] focus:px-4 focus:py-2 focus:text-white"
      >
        跳到主要内容
      </a>

      {menuOpen ? (
        <div
          aria-hidden="true"
          className="fixed inset-0 z-30 bg-slate-900/15 backdrop-blur-[2px] lg:hidden animate-in fade-in"
          onClick={() => setMenuOpen(false)}
        />
      ) : null}

      <header className="sticky top-2 sm:top-3 z-40 px-2 sm:px-4 md:px-6 lg:px-8">
        <div className="page-shell">
          <div className="relative rounded-full bg-white/75 backdrop-blur-2xl border border-white/85 shadow-[0_8px_25px_-5px_rgba(91,78,255,0.12)] px-3 sm:px-4 py-2 sm:py-2.5 flex items-center justify-between gap-2 sm:gap-3 transition-all duration-200">
            <NavLink
              to="/review"
              className="group shrink-0 leading-none flex items-center gap-2 sm:gap-3 pl-1 sm:pl-2"
              onClick={() => setMenuOpen(false)}
            >
              <div className="flex h-8 w-8 sm:h-9 sm:w-9 items-center justify-center rounded-full bg-gradient-to-br from-[#6C5CE7] to-[#5B4EFF] text-white shadow-[0_4px_12px_rgba(91,78,255,0.35)] transition-transform duration-200 group-hover:scale-105">
                <Sparkles size={16} className="text-white sm:hidden" />
                <Sparkles size={18} className="text-white hidden sm:block" />
              </div>
              <div>
                <div className="text-[0.6rem] sm:text-[0.65rem] font-bold uppercase tracking-widest text-[#6C5CE7]">PREFERENCE</div>
                <div className="text-sm sm:text-base font-extrabold tracking-tight text-slate-900 group-hover:text-[#5B4EFF] transition-colors">
                  偏好筛选平台
                </div>
              </div>
            </NavLink>

            <button
              type="button"
              className="quiet-button inline-flex min-h-10 items-center gap-1.5 rounded-full px-3.5 py-2 text-xs sm:text-sm lg:hidden"
              aria-expanded={menuOpen}
              aria-controls="main-nav"
              aria-label={menuOpen ? '关闭导航菜单' : '打开导航菜单'}
              onClick={() => setMenuOpen((open) => !open)}
            >
              {menuOpen ? <X size={16} /> : <Menu size={16} />} 菜单
            </button>

            <nav
              id="main-nav"
              aria-label="主导航"
              className={`${
                menuOpen ? 'flex animate-in fade-in slide-in-from-top-2' : 'hidden'
              } absolute top-[calc(100%+0.5rem)] right-0 left-0 flex-col gap-1 rounded-3xl border border-white/90 bg-white/95 backdrop-blur-2xl p-4 shadow-2xl lg:static lg:flex lg:flex-row lg:items-center lg:gap-1 xl:gap-1.5 lg:border-0 lg:bg-transparent lg:p-0 lg:shadow-none`}
            >
              {nav.map((item) => {
                const Icon = item.icon
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    className={({ isActive }) =>
                      [
                        'relative inline-flex min-h-11 lg:min-h-9 items-center gap-2 whitespace-nowrap rounded-full px-4 lg:px-3 xl:px-4 py-2.5 lg:py-2 text-sm font-semibold transition-all duration-200',
                        isActive
                          ? 'bg-[#5B4EFF] text-white shadow-[0_6px_18px_rgba(91,78,255,0.38)]'
                          : 'text-slate-600 hover:bg-white/80 hover:text-slate-900',
                      ].join(' ')
                    }
                    onClick={() => setMenuOpen(false)}
                  >
                    <Icon size={16} className="shrink-0" />
                    {item.label}
                  </NavLink>
                )
              })}

              <span
                aria-hidden="true"
                className="my-2 block h-px bg-slate-200/70 lg:my-0 lg:mx-1.5 xl:mx-2 lg:h-5 lg:w-px lg:bg-slate-300/60"
              />

              <div className="flex items-center justify-between gap-2 pl-1">
                <span className="inline-flex min-w-0 items-center gap-2 rounded-full border border-slate-200/80 lg:border-white/90 bg-slate-50/90 lg:bg-white/80 px-3 py-1.5 text-xs font-semibold text-slate-700 shadow-xs">
                  <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-[#EEECFF] text-[#5B4EFF]">
                    <UserIcon size={13} />
                  </span>
                  <span className="max-w-[9rem] truncate">{user?.username}</span>
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setMenuOpen(false)
                    void logout()
                  }}
                  className="inline-flex min-h-10 lg:min-h-9 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-3.5 lg:px-3 py-2 text-xs font-semibold text-slate-600 hover:bg-rose-50 hover:text-rose-600 transition-all cursor-pointer border border-transparent hover:border-rose-200/60"
                  title="退出登录"
                >
                  <LogOut size={15} />
                  <span>退出</span>
                </button>
              </div>
            </nav>
          </div>
        </div>
      </header>

      <main id="main-content" className="page-shell flex-1 min-w-0 px-3 py-4 sm:px-4 sm:py-6 md:px-6 lg:px-8 md:py-8">
        <Outlet />
      </main>
    </div>
  )
}



