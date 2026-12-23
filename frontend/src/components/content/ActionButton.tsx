import { Check } from 'lucide-react'
import type { ReactNode } from 'react'

type ActionButtonProps = {
  tone: 'like' | 'dislike' | 'skip' | 'watched' | 'unwatched'
  label: string
  icon: ReactNode
  onClick: () => void
  disabled?: boolean
  active?: boolean
  /** Vertical icon-over-label layout for the mobile bottom dock */
  stacked?: boolean
}

const TONE_CLASSES: Record<ActionButtonProps['tone'], string> = {
  like: 'bg-accent text-accent-ink border-accent hover:bg-accent-hover hover:border-accent-hover',
  dislike: 'bg-elevated text-ink border-line-strong hover:bg-overlay',
  skip: 'bg-surface text-muted border-line hover:bg-elevated hover:text-ink',
  watched: 'bg-jade/15 text-jade border-jade/40 hover:bg-jade/20',
  unwatched: 'bg-surface text-muted border-line hover:bg-elevated hover:text-ink',
}

const ACTIVE_RING: Record<ActionButtonProps['tone'], string> = {
  like: 'ring-2 ring-inset ring-accent-ink/35',
  dislike: 'bg-ink text-canvas border-ink hover:bg-ink',
  skip: 'ring-2 ring-inset ring-line-strong text-ink',
  watched: 'ring-1 ring-inset ring-jade/60',
  unwatched: 'ring-1 ring-inset ring-line-strong',
}

export function ActionButton({
  tone,
  label,
  icon,
  onClick,
  disabled,
  active,
  stacked = false,
}: ActionButtonProps) {
  const activeRing = active ? ACTIVE_RING[tone] : ''

  return (
    <button
      type="button"
      disabled={disabled}
      aria-pressed={active}
      onClick={onClick}
      className={[
        'inline-flex min-w-0 w-full cursor-pointer items-center justify-center overflow-hidden rounded-xl border transition-all duration-150 select-none',
        'disabled:cursor-not-allowed disabled:opacity-45 disabled:transform-none active:scale-[0.98]',
        stacked
          ? 'min-h-13 flex-col gap-1 px-1 py-2 text-[11px] font-medium leading-none'
          : 'min-h-11 flex-row gap-2 px-3 py-2.5 text-sm font-semibold',
        TONE_CLASSES[tone],
        activeRing,
      ]
        .filter(Boolean)
        .join(' ')}
    >
      <span className="shrink-0">{icon}</span>
      <span className="min-w-0 truncate">{label}</span>
      {active && !stacked && (tone === 'like' || tone === 'dislike') ? (
        <Check
          size={13}
          strokeWidth={3}
          aria-hidden="true"
          className="ml-0.5 hidden shrink-0 sm:inline"
        />
      ) : null}
    </button>
  )
}
