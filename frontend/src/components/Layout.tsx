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
      <a href="#main-content" className="sr-only focus:not-sr-only focus:absolute focus:top-3 focus:left-3 focus:z-50 focus:rounded-full focus:bg-[#5B4EFF] focus:px-4 focus:py-2 focus:text-white">跳到主要内容</a>
      <header className="sticky top-2 sm:top-3 z-40 px-2 sm:px-4 md:px-8">
        <div className="page-shell">
          <div className="rounded-full bg-white/75 backdrop-blur-2xl border border-white/85 shadow-[0_8px_25px_-5px_rgba(91,78,255,0.12)] px-3 sm:px-4 py-2 sm:py-2.5 flex items-center justify-between gap-2 sm:gap-4 transition-all duration-200">
            <NavLink to="/review" className="group shrink-0 leading-none flex items-center gap-2 sm:gap-3 pl-1 sm:pl-2" onClick={() => setMenuOpen(false)}>
              <div className="flex h-8 w-8 sm:h-9 sm:w-9 items-center justify-center rounded-full bg-gradient-to-br from-[#6C5CE7] to-[#5B4EFF] text-white shadow-[0_4px_12px_rgba(91,78,255,0.35)] transition-transform duration-200 group-hover:scale-110">
                <Sparkles size={16} className="text-white sm:hidden animate-pulse" />
                <Sparkles size={18} className="text-white hidden sm:block animate-pulse" />
              </div>
              <div>
                <div className="text-[0.6rem] sm:text-[0.65rem] font-bold uppercase tracking-widest text-[#6C5CE7]">PREFERENCE</div>
                <div className="text-sm sm:text-base font-extrabold tracking-tight text-slate-900 group-hover:text-[#5B4EFF] transition-colors">偏好筛选平台</div>
              </div>
            </NavLink>
            
            <button 
              type="button" 
              className="quiet-button inline-flex items-center gap-1.5 text-xs sm:text-sm md:hidden rounded-full px-3 py-1.5 min-h-[36px]" 
              aria-expanded={menuOpen} 
              aria-controls="main-nav" 
              onClick={() => setMenuOpen((open) => !open)}
            >
              {menuOpen ? <X size={16} /> : <Menu size={16} />} 菜单
            </button>
            
            <nav 
              id="main-nav" 
              className={`${menuOpen ? 'flex animate-in fade-in slide-in-from-top-2 duration-150' : 'hidden'} absolute top-14 right-2 left-2 flex-col rounded-3xl border border-white/90 bg-white/95 backdrop-blur-2xl p-4 shadow-2xl md:static md:flex md:flex-row md:items-center md:gap-1.5 md:border-0 md:bg-transparent md:p-0 md:shadow-none`}
            >
              {nav.map((item) => {
                const Icon = item.icon
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    className={({ isActive }) =>
                      [
                        'relative inline-flex min-h-9 items-center gap-2 rounded-full px-4 py-2 text-sm font-semibold transition-all duration-200',
                        isActive 
                          ? 'bg-[#5B4EFF] text-white shadow-[0_6px_18px_rgba(91,78,255,0.38)] scale-[1.02]' 
                          : 'text-slate-600 hover:bg-white/80 hover:text-slate-900 hover:scale-[1.01]',
                      ].join(' ')
                    }
                    onClick={() => setMenuOpen(false)}
                  >
                    <Icon size={16} />
                    {item.label}
                  </NavLink>
                )
              })}
              
              <div className="my-2 border-t border-slate-200/60 md:my-0 md:mx-2 md:h-5 md:border-t-0 md:border-l md:border-slate-300/60" />
              
              <div className="flex items-center justify-between gap-2 pl-1">
                <span className="hidden md:inline-flex items-center gap-2 rounded-full border border-white/90 bg-white/80 px-3.5 py-1.5 text-xs font-semibold text-slate-700 shadow-xs">
                  <span className="flex h-6 w-6 items-center justify-center rounded-full bg-[#EEECFF] text-[#5B4EFF]">
                    <UserIcon size={13} />
                  </span>
                  {user?.username}
                </span>
                <button 
                  type="button" 
                  onClick={() => void logout()} 
                  className="inline-flex min-h-9 items-center gap-1.5 rounded-full px-3.5 py-2 text-xs font-semibold text-slate-600 hover:bg-rose-50 hover:text-rose-600 transition-all cursor-pointer border border-transparent hover:border-rose-200/60"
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
      
      <main id="main-content" className="page-shell flex-1 min-w-0 px-3 py-4 sm:px-4 sm:py-6 md:px-8 md:py-8">
        <Outlet />
      </main>
    </div>
  )
}



