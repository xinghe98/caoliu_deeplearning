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
      <div className="pointer-events-none fixed inset-x-0 bottom-20 z-50 flex flex-col items-center gap-2.5 px-4 md:bottom-8" role="status" aria-live="polite">
        {items.map((item) => (
          <div
            key={item.id}
            className="pointer-events-auto flex max-w-md items-center gap-3 rounded-full border border-white/90 bg-white/85 backdrop-blur-2xl px-5 py-3.5 text-sm shadow-[0_15px_35px_-5px_rgba(91,78,255,0.25)] transition-all animate-in fade-in slide-in-from-bottom-4 duration-250"
          >
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-[#5B4EFF] text-white shadow-xs">
              <CheckCircle2 size={16} />
            </div>
            <span className="font-bold text-slate-900">{item.message}</span>
            {item.actionLabel && item.onAction ? (
              <button
                type="button"
                className="ml-1 shrink-0 rounded-full bg-[#5B4EFF] px-3.5 py-1 text-xs font-bold text-white hover:bg-[#483AE7] transition-colors shadow-xs"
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
              className="ml-auto grid h-7 w-7 place-items-center rounded-full text-slate-400 hover:bg-slate-100 hover:text-slate-900 transition-colors cursor-pointer" 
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


