import { NavLink, Outlet } from 'react-router-dom'
import {
  BookmarkCheck,
  Clapperboard,
  Database,
  History,
  Library,
  LogOut,
  Settings,
  Sparkles, Menu, X, User as UserIcon,
} from 'lucide-react'
import { useState } from 'react'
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

  return (
    <div className="min-h-screen flex flex-col">
      <a href="#main-content" className="sr-only focus:not-sr-only focus:absolute focus:top-3 focus:left-3 focus:z-50 focus:rounded-lg focus:bg-ink focus:px-3 focus:py-2 focus:text-panel">跳到主要内容</a>
      <header className="sticky top-0 z-30 border-b border-line/80 glass-panel shadow-subtle transition-all duration-200">
        <div className="page-shell flex min-h-16 items-center justify-between gap-4 px-4 lg:px-8">
          <NavLink to="/review" className="group shrink-0 leading-none flex items-center gap-2.5" onClick={() => setMenuOpen(false)}>
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-ink text-panel transition-transform duration-200 group-hover:scale-105">
              <Sparkles size={16} className="text-teal-soft" />
            </div>
            <div>
              <div className="eyebrow text-[0.68rem] tracking-wider">Preference Archive</div>
              <div className="mt-0.5 text-base font-bold tracking-[-0.03em] text-ink group-hover:text-teal transition-colors">偏好平台</div>
            </div>
          </NavLink>
          
          <button 
            type="button" 
            className="quiet-button inline-flex items-center gap-2 md:hidden" 
            aria-expanded={menuOpen} 
            aria-controls="main-nav" 
            onClick={() => setMenuOpen((open) => !open)}
          >
            {menuOpen ? <X size={18} /> : <Menu size={18} />} 导航
          </button>
          
          <nav 
            id="main-nav" 
            className={`${menuOpen ? 'flex animate-in fade-in slide-in-from-top-2 duration-150' : 'hidden'} absolute top-full right-0 left-0 flex-col border-b border-line bg-panel p-4 shadow-elevated md:static md:flex md:flex-row md:items-center md:gap-1 md:border-0 md:bg-transparent md:p-0 md:shadow-none`}
          >
            {nav.map((item) => {
              const Icon = item.icon
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  className={({ isActive }) =>
                    [
                      'relative inline-flex min-h-10 items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition-all duration-150',
                      isActive 
                        ? 'bg-teal-soft text-teal shadow-xs font-semibold' 
                        : 'text-muted hover:bg-canvas/80 hover:text-ink',
                    ].join(' ')
                  }
                  onClick={() => setMenuOpen(false)}
                >
                  <Icon size={16} />
                  {item.label}
                </NavLink>
              )
            })}
            <div className="my-2 border-t border-line/80 md:my-0 md:mx-3 md:h-5 md:border-t-0 md:border-l" />
            <div className="flex items-center justify-between gap-2">
              <span className="hidden md:inline-flex items-center gap-1.5 rounded-full border border-line bg-canvas px-3 py-1 text-xs text-muted font-medium">
                <UserIcon size={13} className="text-teal" />
                {user?.username}
              </span>
              <button 
                type="button" 
                onClick={() => void logout()} 
                className="inline-flex min-h-10 items-center gap-1.5 rounded-lg px-3 py-2 text-sm font-medium text-muted hover:bg-like-soft hover:text-like transition-colors cursor-pointer"
                title="退出登录"
              >
                <LogOut size={16} /> 
                <span className="md:hidden">退出 ({user?.username})</span>
              </button>
            </div>
          </nav>
        </div>
      </header>
      <main id="main-content" className="page-shell flex-1 min-w-0 px-4 py-6 md:px-8 md:py-8">
        <Outlet />
      </main>
    </div>
  )
}

