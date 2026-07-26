import { ChevronLeft, ChevronRight, Maximize2, Image as ImageIcon } from 'lucide-react'
import { useState } from 'react'
import type { MediaRead } from '../../api/types'
import { AuthImage } from '../AuthImage'

type ContentImageGalleryProps = {
  contentId: string
  title: string
  media: MediaRead[]
  imageIndex: number
  onImageIndexChange: (index: number) => void
}

export function ContentImageGallery({
  contentId,
  title,
  media,
  imageIndex,
  onImageIndexChange,
}: ContentImageGalleryProps) {
  const [fullscreen, setFullscreen] = useState(false)

  const currentMedia = media[imageIndex]

  return (
    <>
      <div className="relative w-full bg-slate-950/95 overflow-hidden group">
        {media.length > 0 ? (
          media.map((item, i) => (
            <div
              key={item.id}
              aria-hidden={i !== imageIndex}
              className={[
                'flex w-full items-center justify-center transition-all duration-300',
                i === imageIndex
                  ? 'relative z-10 opacity-100 scale-100'
                  : 'pointer-events-none absolute inset-0 z-0 opacity-0 scale-95',
              ].join(' ')}
            >
              <AuthImage
                contentId={contentId}
                mediaId={item.id}
                alt={title}
                lazy={false}
                className="mx-auto max-h-[70vh] w-full"
                imgClassName="mx-auto max-h-[70vh] w-full object-contain drop-shadow-md select-none"
              />
            </div>
          ))
        ) : (
          <div className="grid h-80 place-items-center text-muted/60 bg-canvas">
            <div className="text-center">
              <ImageIcon className="mx-auto mb-2 text-muted/40" size={32} />
              <p className="text-sm">无预览图片</p>
            </div>
          </div>
        )}

        {/* Counter Badge */}
        {media.length > 0 && (
          <div className="absolute top-4 right-4 z-20 flex items-center gap-2">
            <span className="rounded-full bg-slate-900/70 backdrop-blur-md border border-white/10 px-3 py-1 text-xs font-semibold text-white/90 shadow-sm">
              {imageIndex + 1} / {media.length}
            </span>
            {currentMedia && (
              <button
                type="button"
                onClick={() => setFullscreen(true)}
                className="grid h-7 w-7 place-items-center rounded-full bg-slate-900/70 backdrop-blur-md border border-white/10 text-white/90 hover:bg-white hover:text-slate-900 transition-colors cursor-pointer"
                title="全屏放大"
              >
                <Maximize2 size={13} />
              </button>
            )}
          </div>
        )}

        {/* Arrow Navigation */}
        {media.length > 1 ? (
          <>
            <button
              type="button"
              className="absolute top-1/2 left-4 z-20 grid h-10 w-10 -translate-y-1/2 cursor-pointer place-items-center rounded-full bg-panel/90 text-ink shadow-md backdrop-blur-md opacity-80 group-hover:opacity-100 transition-all duration-200 hover:scale-110 hover:bg-panel"
              onClick={() => onImageIndexChange(Math.max(0, imageIndex - 1))}
              aria-label="上一张"
            >
              <ChevronLeft size={20} />
            </button>
            <button
              type="button"
              className="absolute top-1/2 right-4 z-20 grid h-10 w-10 -translate-y-1/2 cursor-pointer place-items-center rounded-full bg-panel/90 text-ink shadow-md backdrop-blur-md opacity-80 group-hover:opacity-100 transition-all duration-200 hover:scale-110 hover:bg-panel"
              onClick={() => onImageIndexChange(Math.min(media.length - 1, imageIndex + 1))}
              aria-label="下一张"
            >
              <ChevronRight size={20} />
            </button>
          </>
        ) : null}
      </div>

      {/* Thumbnail Bar */}
      {media.length > 1 ? (
        <div className="flex gap-2.5 overflow-x-auto border-b border-line bg-canvas/40 p-3 scrollbar-none">
          {media.map((item, i) => (
            <button
              key={item.id}
              type="button"
              onClick={() => onImageIndexChange(i)}
              className={[
                'relative h-16 w-16 shrink-0 cursor-pointer overflow-hidden rounded-xl border-2 transition-all duration-200',
                i === imageIndex 
                  ? 'border-teal shadow-xs scale-105 ring-2 ring-teal/20' 
                  : 'border-line/60 opacity-60 hover:opacity-100 hover:border-line',
              ].join(' ')}
            >
              <AuthImage contentId={contentId} mediaId={item.id} lazy={false} className="h-full w-full object-cover" />
            </button>
          ))}
        </div>
      ) : null}

      {/* Fullscreen Overlay Modal */}
      {fullscreen && currentMedia && (
        <div 
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/95 backdrop-blur-lg p-4 animate-in fade-in duration-200"
          onClick={() => setFullscreen(false)}
        >
          <div className="relative max-h-full max-w-full">
            <button
              type="button"
              className="absolute -top-12 right-0 text-white/80 hover:text-white font-medium text-sm bg-white/10 px-3 py-1 rounded-lg backdrop-blur-md"
              onClick={() => setFullscreen(false)}
            >
              关闭 (Esc)
            </button>
            <AuthImage
              contentId={contentId}
              mediaId={currentMedia.id}
              alt={title}
              lazy={false}
              className="max-h-[90vh] max-w-[95vw]"
              imgClassName="max-h-[90vh] max-w-[95vw] object-contain rounded-lg shadow-2xl"
            />
          </div>
        </div>
      )}
    </>
  )
}

