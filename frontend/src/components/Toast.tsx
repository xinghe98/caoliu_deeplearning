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
    badgeClass: string
    pillClass: string
    actionClass: string
  }
> = {
  success: {
    icon: CheckCircle2,
    badgeClass: 'bg-emerald-600 text-white',
    pillClass: 'border-emerald-200/80 bg-white/92 shadow-[0_15px_35px_-5px_rgba(16,185,129,0.2)]',
    actionClass: 'bg-[#5B4EFF] hover:bg-[#483AE7]',
  },
  error: {
    icon: AlertCircle,
    badgeClass: 'bg-rose-600 text-white',
    pillClass: 'border-rose-200/90 bg-white/95 shadow-[0_15px_35px_-5px_rgba(244,63,94,0.24)]',
    actionClass: 'bg-rose-600 hover:bg-rose-700',
  },
  warning: {
    icon: AlertTriangle,
    badgeClass: 'bg-amber-500 text-white',
    pillClass: 'border-amber-200/90 bg-white/95 shadow-[0_15px_35px_-5px_rgba(245,158,11,0.24)]',
    actionClass: 'bg-amber-600 hover:bg-amber-700',
  },
  info: {
    icon: Info,
    badgeClass: 'bg-[#5B4EFF] text-white',
    pillClass: 'border-white/90 bg-white/90 shadow-[0_15px_35px_-5px_rgba(91,78,255,0.25)]',
    actionClass: 'bg-[#5B4EFF] hover:bg-[#483AE7]',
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
      setItems((current) => [...current, { ...toast, tone: resolvedTone, id }])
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
        className="pointer-events-none fixed inset-x-0 bottom-[calc(5.25rem+env(safe-area-inset-bottom,0px))] z-50 flex flex-col items-center gap-2.5 px-4 md:bottom-8"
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
              className={`pointer-events-auto flex max-w-md items-center gap-3 rounded-full border backdrop-blur-2xl pl-4 pr-2.5 py-2.5 text-sm transition-all animate-in fade-in slide-in-from-bottom-4 ${style.pillClass}`}
            >
              <div className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-full shadow-xs ${style.badgeClass}`}>
                <ToneIcon size={16} />
              </div>
              <span className="font-bold text-slate-900 leading-snug">{item.message}</span>
              {item.actionLabel && item.onAction ? (
                <button
                  type="button"
                  className={`ml-1 inline-flex min-h-8 shrink-0 items-center rounded-full px-3.5 py-1 text-xs font-bold text-white transition-colors shadow-xs cursor-pointer ${style.actionClass}`}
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
                className="ml-auto grid min-h-9 min-w-9 h-9 w-9 shrink-0 place-items-center rounded-full text-slate-400 hover:bg-slate-100 hover:text-slate-900 transition-colors cursor-pointer"
                onClick={() => dismiss(item.id)}
              >
                <X size={15} />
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


