import type { ReactNode } from 'react'

type ActionButtonProps = {
  tone: 'like' | 'dislike' | 'skip' | 'watched' | 'unwatched'
  label: string
  icon: ReactNode
  onClick: () => void
  disabled?: boolean
}

export function ActionButton({ tone, label, icon, onClick, disabled }: ActionButtonProps) {
  const styles = {
    like: 'bg-gradient-to-r from-rose-500 to-pink-600 text-white shadow-[0_8px_20px_rgba(244,63,94,0.35)] hover:from-rose-600 hover:to-pink-700 hover:shadow-[0_12px_24px_rgba(244,63,94,0.45)] hover:scale-[1.02] active:scale-[0.98]',
    dislike: 'bg-gradient-to-r from-slate-900 to-[#141326] text-white shadow-[0_8px_20px_rgba(15,23,42,0.3)] border border-white/10 hover:bg-slate-800 hover:shadow-[0_12px_24px_rgba(15,23,42,0.4)] hover:scale-[1.02] active:scale-[0.98]',
    skip: 'bg-white/80 backdrop-blur-md text-slate-700 border border-white/90 shadow-[0_4px_14px_rgba(0,0,0,0.04)] hover:bg-white hover:text-slate-900 hover:shadow-[0_8px_20px_rgba(91,78,255,0.12)] hover:border-[#5B4EFF]/40 hover:scale-[1.02] active:scale-[0.98]',
    watched: 'bg-gradient-to-r from-[#6C5CE7] to-[#5B4EFF] text-white shadow-[0_8px_20px_rgba(91,78,255,0.38)] hover:from-[#7C6CF7] hover:to-[#483AE7] hover:shadow-[0_12px_24px_rgba(91,78,255,0.48)] hover:scale-[1.02] active:scale-[0.98]',
    unwatched: 'bg-amber-500/10 text-amber-800 border border-amber-500/30 backdrop-blur-md hover:bg-amber-500 hover:text-white hover:shadow-[0_8px_20px_rgba(245,158,11,0.3)] hover:scale-[1.02] active:scale-[0.98]',
  }[tone]

  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      className={`group inline-flex min-h-11 flex-1 items-center justify-center gap-2.5 rounded-full px-5 py-2.5 text-sm font-bold transition-all duration-200 cursor-pointer disabled:cursor-not-allowed disabled:opacity-50 ${styles}`}
    >
      <span className="shrink-0 transition-transform duration-200 group-hover:scale-125">{icon}</span>
      <span>{label}</span>
    </button>
  )
}


