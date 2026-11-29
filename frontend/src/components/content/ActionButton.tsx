import { Check } from 'lucide-react'
import type { ReactNode } from 'react'

type ActionButtonProps = {
  tone: 'like' | 'dislike' | 'skip' | 'watched' | 'unwatched'
  label: string
  icon: ReactNode
  onClick: () => void
  disabled?: boolean
  active?: boolean
}

export function ActionButton({ tone, label, icon, onClick, disabled, active }: ActionButtonProps) {
  const styles = {
    like: 'bg-gradient-to-r from-rose-500 to-pink-600 text-white shadow-[0_4px_14px_rgba(244,63,94,0.35)] sm:shadow-[0_8px_20px_rgba(244,63,94,0.35)] [@media(hover:hover)]:enabled:hover:from-rose-600 [@media(hover:hover)]:enabled:hover:to-pink-700 [@media(hover:hover)]:enabled:hover:scale-[1.02] enabled:active:scale-[0.98]',
    dislike: 'bg-gradient-to-r from-slate-900 to-[#141326] text-white shadow-sm border border-white/10 [@media(hover:hover)]:enabled:hover:bg-slate-800 [@media(hover:hover)]:enabled:hover:scale-[1.02] enabled:active:scale-[0.98]',
    skip: 'bg-white/80 backdrop-blur-md text-slate-700 border border-white/90 shadow-xs [@media(hover:hover)]:enabled:hover:bg-white [@media(hover:hover)]:enabled:hover:text-slate-900 [@media(hover:hover)]:enabled:hover:border-[#5B4EFF]/40 [@media(hover:hover)]:enabled:hover:scale-[1.02] enabled:active:scale-[0.98]',
    watched: 'bg-gradient-to-r from-[#6C5CE7] to-[#5B4EFF] text-white shadow-[0_4px_14px_rgba(91,78,255,0.38)] sm:shadow-[0_8px_20px_rgba(91,78,255,0.38)] [@media(hover:hover)]:enabled:hover:from-[#7C6CF7] [@media(hover:hover)]:enabled:hover:to-[#483AE7] [@media(hover:hover)]:enabled:hover:scale-[1.02] enabled:active:scale-[0.98]',
    unwatched: 'bg-amber-500/10 text-amber-800 border border-amber-500/30 backdrop-blur-md [@media(hover:hover)]:enabled:hover:bg-amber-500 [@media(hover:hover)]:enabled:hover:text-white [@media(hover:hover)]:enabled:hover:scale-[1.02] enabled:active:scale-[0.98]',
  }[tone]

  const activeRing = active
    ? {
        like: 'ring-2 ring-inset ring-white/90',
        dislike: 'ring-2 ring-inset ring-white/80',
        skip: 'ring-2 ring-inset ring-[#5B4EFF]',
        watched: 'ring-2 ring-inset ring-white/90',
        unwatched: 'ring-2 ring-inset ring-amber-500',
      }[tone]
    : ''

  return (
    <button
      type="button"
      disabled={disabled}
      aria-pressed={active}
      onClick={onClick}
      className={`group inline-flex min-h-11 flex-1 items-center justify-center gap-1 sm:gap-2 rounded-full px-2 sm:px-5 py-2 sm:py-2.5 text-xs sm:text-sm font-bold transition duration-200 cursor-pointer disabled:cursor-not-allowed disabled:opacity-50 ${styles} ${activeRing}`}
    >
      <span className={`shrink-0 transition-transform duration-200 ${disabled ? '' : '[@media(hover:hover)]:group-hover:scale-110 sm:[@media(hover:hover)]:group-hover:scale-120'}`}>{icon}</span>
      <span className="truncate">{label}</span>
      {active && (tone === 'like' || tone === 'dislike') ? (
        <span
          aria-hidden="true"
          className="hidden sm:inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-white/25 text-white"
        >
          <Check size={11} strokeWidth={3} />
        </span>
      ) : null}
    </button>
  )
}



