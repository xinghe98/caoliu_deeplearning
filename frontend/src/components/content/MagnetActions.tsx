import { Copy, ExternalLink, Magnet } from 'lucide-react'
import type { ContentRead } from '../../api/types'

type MagnetActionsProps = {
  item: ContentRead
  onCopy: () => void
  onOpen: () => void
}

export function MagnetActions({ item, onCopy, onOpen }: MagnetActionsProps) {
  return (
    <div className="mt-6 dark-card p-5 transition-all duration-200">
      <div className="flex items-center justify-between gap-2 mb-3">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-full bg-[#5B4EFF]/20 text-[#5B4EFF] border border-[#5B4EFF]/40">
            <Magnet size={14} className="text-[#5B4EFF]" />
          </div>
          <span className="text-xs font-bold text-slate-300 tracking-wider uppercase">磁力下载资源</span>
        </div>
        <span className="text-[0.68rem] font-medium text-slate-400 bg-white/10 px-2.5 py-0.5 rounded-full border border-white/10">
          Magnet URI
        </span>
      </div>
      
      <div className="rounded-2xl border border-white/10 bg-black/40 p-3.5 backdrop-blur-md">
        <code className="block select-all break-all font-mono text-xs leading-relaxed text-indigo-200 font-medium">
          {item.magnet_uri || '无磁力链接'}
        </code>
      </div>
      
      <div className="mt-3.5 flex flex-wrap items-center gap-2.5">
        <button
          type="button"
          className="quiet-button inline-flex shrink-0 items-center gap-2 px-4 py-2 text-xs font-bold border border-white/20 bg-white/10 text-white hover:bg-white hover:text-slate-900 shadow-none"
          onClick={onCopy}
        >
          <Copy size={14} /> 复制磁力链接 (M)
        </button>
        <button
          type="button"
          className="quiet-button inline-flex shrink-0 items-center gap-2 px-4 py-2 text-xs font-bold border border-[#5B4EFF]/50 bg-[#5B4EFF]/20 text-indigo-200 hover:bg-[#5B4EFF] hover:text-white shadow-none"
          onClick={onOpen}
        >
          <ExternalLink size={14} /> 打开 BT 客户端
        </button>
      </div>
    </div>
  )
}

