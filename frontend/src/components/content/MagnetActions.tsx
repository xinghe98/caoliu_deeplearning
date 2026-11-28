import { Copy, ExternalLink, Globe, Magnet } from 'lucide-react'
import type { ContentRead } from '../../api/types'

type MagnetActionsProps = {
  item: ContentRead
  onCopy: () => void
  onOpen: () => void
  onOpenSource?: () => void
}

export function MagnetActions({ item, onCopy, onOpen, onOpenSource }: MagnetActionsProps) {
  const hasMagnet = Boolean(item.magnet_uri?.trim())
  const sourceUrl = item.source_url?.trim() ?? ''
  const hasSourceUrl = sourceUrl.startsWith('http://') || sourceUrl.startsWith('https://')

  return (
    <div className="mt-4 sm:mt-6 dark-card p-3.5 sm:p-5 transition-all duration-200">
      <div className="flex items-center justify-between gap-2 mb-2.5 sm:mb-3">
        <div className="flex items-center gap-2">
          <div className="flex h-6 w-6 sm:h-7 sm:w-7 items-center justify-center rounded-full bg-[#5B4EFF]/20 text-[#5B4EFF] border border-[#5B4EFF]/40">
            <Magnet size={13} className="text-[#5B4EFF]" />
          </div>
          <span className="text-[0.7rem] sm:text-xs font-bold text-slate-300 tracking-wider uppercase">磁力与来源</span>
        </div>
        <span className="text-[0.65rem] sm:text-[0.68rem] font-semibold text-slate-400 bg-white/10 px-2 py-0.5 rounded-full border border-white/10">
          {hasMagnet ? 'Magnet URI' : '无磁力链接'}
        </span>
      </div>

      <div className="rounded-xl sm:rounded-2xl border border-white/10 bg-black/40 p-2.5 sm:p-3.5 backdrop-blur-md">
        <code
          className={`block break-all font-mono text-[0.68rem] sm:text-xs leading-relaxed font-medium max-h-24 overflow-y-auto ${
            hasMagnet ? 'select-all text-indigo-200' : 'text-slate-500'
          }`}
        >
          {hasMagnet ? item.magnet_uri : '当前内容暂无磁力链接'}
        </code>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={!hasMagnet}
          className="quiet-button inline-flex min-h-10 sm:min-h-11 flex-1 min-w-[8.5rem] items-center justify-center gap-1.5 px-3 py-2 text-[0.72rem] sm:text-xs font-bold border border-white/20 bg-white/10 text-white enabled:hover:bg-white enabled:hover:text-slate-900 shadow-none rounded-full whitespace-nowrap disabled:opacity-45 disabled:cursor-not-allowed"
          onClick={onCopy}
        >
          <Copy size={13} className="shrink-0" /> 复制磁力 (M)
        </button>
        <button
          type="button"
          disabled={!hasMagnet}
          className="quiet-button inline-flex min-h-10 sm:min-h-11 flex-1 min-w-[8.5rem] items-center justify-center gap-1.5 px-3 py-2 text-[0.72rem] sm:text-xs font-bold border border-[#5B4EFF]/50 bg-[#5B4EFF]/20 text-indigo-200 enabled:hover:bg-[#5B4EFF] enabled:hover:text-white shadow-none rounded-full whitespace-nowrap disabled:opacity-45 disabled:cursor-not-allowed"
          onClick={onOpen}
        >
          <ExternalLink size={13} className="shrink-0" /> 打开客户端
        </button>
        {hasSourceUrl ? (
          <a
            href={sourceUrl}
            target="_blank"
            rel="noopener noreferrer"
            onClick={(event) => {
              if (onOpenSource) {
                event.preventDefault()
                onOpenSource()
              }
            }}
            className="quiet-button inline-flex min-h-10 sm:min-h-11 flex-1 min-w-[8.5rem] items-center justify-center gap-1.5 px-3 py-2 text-[0.72rem] sm:text-xs font-bold border border-white/20 bg-white/10 text-slate-200 hover:bg-white hover:text-slate-900 shadow-none rounded-full whitespace-nowrap"
          >
            <Globe size={13} className="shrink-0" /> 打开源站原帖
          </a>
        ) : null}
      </div>
    </div>
  )
}


