import { Copy, ExternalLink, Magnet } from 'lucide-react'
import type { ContentRead } from '../../api/types'

type MagnetActionsProps = {
  item: ContentRead
  onCopy: () => void
  onOpen: () => void
}

export function MagnetActions({ item, onCopy, onOpen }: MagnetActionsProps) {
  return (
    <div className="mt-6 border-t border-line/80 pt-4">
      <div className="flex items-center gap-2 mb-2">
        <Magnet size={14} className="text-teal" />
        <span className="text-xs font-semibold text-muted tracking-wider uppercase">磁力资源</span>
      </div>
      <div className="rounded-xl border border-line/80 bg-canvas/70 p-3">
        <code className="block select-all break-all font-mono text-xs leading-relaxed text-muted font-medium">
          {item.magnet_uri || '无磁力链接'}
        </code>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          className="quiet-button inline-flex shrink-0 items-center gap-1.5 px-3.5 py-2 text-xs font-medium"
          onClick={onCopy}
        >
          <Copy size={14} /> 复制磁力链接 (M)
        </button>
        <button
          type="button"
          className="quiet-button inline-flex shrink-0 items-center gap-1.5 px-3.5 py-2 text-xs font-medium"
          onClick={onOpen}
        >
          <ExternalLink size={14} /> 打开客户端
        </button>
      </div>
    </div>
  )
}
