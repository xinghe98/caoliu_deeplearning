import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import { AlertCircle, AlertTriangle, CheckCircle2, Info, X } from 'lucide-react'

export type ToastTone = 'success' | 'error' | 'info' | 'warning'

type Toast = {
  id: string
  message: string
  tone?: ToastTone
  actionLabel?: string
  onAction?: () => void
}

type ToastState = {
  push: (toast: Omit<Toast, 'id'>, ttlMs?: number) => void
  dismiss: (id: string) => void
}

const ToastContext = createContext<ToastState | null>(null)

const ERROR_TOAST_PATTERN = /失败|错误|无法|无效|缺失|超过|不能为空|不支持/
const WARNING_TOAST_PATTERN = /没有磁力|最多上传|截取|请选择/

function inferToastTone(message: string): ToastTone {
  if (ERROR_TOAST_PATTERN.test(message)) return 'error'
  if (WARNING_TOAST_PATTERN.test(message)) return 'warning'
  return 'success'
}

const TONE_STYLES: Record<
  ToastTone,
  {
    icon: typeof CheckCircle2
    iconClass: string
    borderClass: string
    actionClass: string
  }
> = {
  success: {
    icon: CheckCircle2,
    iconClass: 'text-jade',
    borderClass: 'border-line-strong',
    actionClass: 'bg-accent text-accent-ink hover:bg-accent-hover',
  },
  error: {
    icon: AlertCircle,
    iconClass: 'text-danger',
    borderClass: 'border-danger/50',
    actionClass: 'bg-danger text-accent-ink',
  },
  warning: {
    icon: AlertTriangle,
    iconClass: 'text-warn',
    borderClass: 'border-warn/45',
    actionClass: 'bg-accent text-accent-ink hover:bg-accent-hover',
  },
  info: {
    icon: Info,
    iconClass: 'text-model',
    borderClass: 'border-model/40',
    actionClass: 'bg-accent text-accent-ink hover:bg-accent-hover',
  },
}

function createToastId() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  return `toast-${Date.now()}-${Math.random().toString(36).slice(2, 12)}`
}

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([])
  const timersRef = useRef<Map<string, number>>(new Map())

  const clearTimer = useCallback((id: string) => {
    const timer = timersRef.current.get(id)
    if (timer !== undefined) {
      window.clearTimeout(timer)
      timersRef.current.delete(id)
    }
  }, [])

  useEffect(() => {
    const timers = timersRef.current
    return () => {
      for (const timer of timers.values()) {
        window.clearTimeout(timer)
      }
      timers.clear()
    }
  }, [])

  const dismiss = useCallback(
    (id: string) => {
      clearTimer(id)
      setItems((current) => current.filter((item) => item.id !== id))
    },
    [clearTimer],
  )

  const push = useCallback(
    (toast: Omit<Toast, 'id'>, ttlMs = 5000) => {
      const id = createToastId()
      const resolvedTone = toast.tone ?? inferToastTone(toast.message)
      setItems((current) => [...current.slice(-3), { ...toast, tone: resolvedTone, id }])
      if (ttlMs > 0) {
        const timerId = window.setTimeout(() => dismiss(id), ttlMs)
        timersRef.current.set(id, timerId)
      }
    },
    [dismiss],
  )

  const value = useMemo(() => ({ push, dismiss }), [push, dismiss])

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div
        className="pointer-events-none fixed inset-x-0 top-[max(0.75rem,env(safe-area-inset-top,0px))] z-[70] flex flex-col items-center gap-2 px-3 sm:inset-x-auto sm:right-6 sm:top-auto sm:bottom-6 sm:w-[26rem] sm:items-end sm:px-0"
        role="status"
        aria-live="polite"
      >
        {items.map((item) => {
          const resolvedTone = item.tone ?? inferToastTone(item.message)
          const style = TONE_STYLES[resolvedTone]
          const ToneIcon = style.icon
          return (
            <div
              key={item.id}
              role={resolvedTone === 'error' ? 'alert' : undefined}
              className={`pointer-events-auto flex w-full max-w-md items-center gap-2.5 rounded-xl border bg-elevated py-2 pr-1.5 pl-3.5 text-sm shadow-[0_12px_32px_rgba(0,0,0,0.38)] animate-in slide-in-from-top-2 ${style.borderClass}`}
            >
              <ToneIcon size={18} className={`shrink-0 ${style.iconClass}`} />
              <span className="min-w-0 flex-1 leading-snug font-medium break-words text-ink">
                {item.message}
              </span>
              {item.actionLabel && item.onAction ? (
                <button
                  type="button"
                  className={`inline-flex min-h-10 shrink-0 items-center rounded-lg px-3 text-xs font-semibold transition-colors cursor-pointer ${style.actionClass}`}
                  onClick={() => {
                    item.onAction?.()
                    dismiss(item.id)
                  }}
                >
                  {item.actionLabel}
                </button>
              ) : null}
              <button
                type="button"
                aria-label="关闭通知"
                className="grid h-10 w-10 shrink-0 place-items-center rounded-lg text-subtle transition-colors hover:bg-surface hover:text-ink cursor-pointer"
                onClick={() => dismiss(item.id)}
              >
                <X size={16} />
              </button>
            </div>
          )
        })}
      </div>
    </ToastContext.Provider>
  )
}

export function useToast() {
  const ctx = useContext(ToastContext)
  if (!ctx) throw new Error('useToast must be used within ToastProvider')
  return ctx
}
