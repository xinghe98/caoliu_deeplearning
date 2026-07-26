import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from 'react'
import { CheckCircle2, X } from 'lucide-react'

type Toast = {
  id: string
  message: string
  actionLabel?: string
  onAction?: () => void
}

type ToastState = {
  push: (toast: Omit<Toast, 'id'>, ttlMs?: number) => void
  dismiss: (id: string) => void
}

const ToastContext = createContext<ToastState | null>(null)

function createToastId() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  return `toast-${Date.now()}-${Math.random().toString(36).slice(2, 12)}`
}

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([])

  const dismiss = useCallback((id: string) => {
    setItems((current) => current.filter((item) => item.id !== id))
  }, [])

  const push = useCallback((toast: Omit<Toast, 'id'>, ttlMs = 5000) => {
    const id = createToastId()
    setItems((current) => [...current, { ...toast, id }])
    if (ttlMs > 0) {
      window.setTimeout(() => dismiss(id), ttlMs)
    }
  }, [dismiss])

  const value = useMemo(() => ({ push, dismiss }), [push, dismiss])

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="pointer-events-none fixed inset-x-0 bottom-20 z-50 flex flex-col items-center gap-2 px-4 md:bottom-8" role="status" aria-live="polite">
        {items.map((item) => (
          <div
            key={item.id}
            className="pointer-events-auto flex max-w-md items-center gap-3 rounded-2xl border border-line/80 glass-panel px-4 py-3 text-sm shadow-elevated transition-all animate-in fade-in slide-in-from-bottom-3 duration-200"
          >
            <CheckCircle2 size={18} className="shrink-0 text-teal" />
            <span className="font-medium text-ink">{item.message}</span>
            {item.actionLabel && item.onAction ? (
              <button
                type="button"
                className="ml-1 shrink-0 rounded-lg bg-teal-soft px-2.5 py-1 text-xs font-semibold text-teal hover:bg-teal hover:text-panel transition-colors"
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
              className="ml-auto grid h-7 w-7 place-items-center rounded-lg text-muted hover:bg-canvas hover:text-ink transition-colors cursor-pointer" 
              onClick={() => dismiss(item.id)}
            >
              <X size={15} />
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  )
}

export function useToast() {
  const ctx = useContext(ToastContext)
  if (!ctx) throw new Error('useToast must be used within ToastProvider')
  return ctx
}

