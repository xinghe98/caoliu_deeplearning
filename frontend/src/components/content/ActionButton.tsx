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
    like: 'bg-like text-panel shadow-sm hover:bg-[oklch(49%_0.22_24)] hover:shadow-md hover:shadow-like/20 active:scale-[0.98]',
    dislike: 'bg-dislike text-panel shadow-sm hover:bg-ink hover:shadow-md active:scale-[0.98]',
    skip: 'border border-line bg-panel text-ink shadow-xs hover:bg-canvas hover:border-line/80 active:scale-[0.98]',
    watched: 'border border-teal/40 bg-teal text-panel shadow-sm hover:bg-[oklch(40%_0.14_265)] hover:shadow-teal/20 active:scale-[0.98]',
    unwatched: 'border border-unwatched/50 bg-unwatched-soft text-[oklch(42%_0.12_85)] hover:bg-unwatched hover:text-panel active:scale-[0.98]',
  }[tone]

  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      className={`inline-flex min-h-12 flex-1 items-center justify-center gap-2.5 rounded-xl px-4 py-3 text-sm font-semibold transition-all duration-150 cursor-pointer disabled:cursor-not-allowed disabled:opacity-50 ${styles}`}
    >
      <span className="shrink-0 transition-transform duration-150 group-hover:scale-110">{icon}</span>
      <span>{label}</span>
    </button>
  )
}

