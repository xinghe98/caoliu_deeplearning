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
      <div className="relative w-full bg-[#0D0C1D] overflow-hidden group">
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
                className="mx-auto max-h-[50vh] sm:max-h-[65vh] md:max-h-[70vh] w-full"
                imgClassName="mx-auto max-h-[50vh] sm:max-h-[65vh] md:max-h-[70vh] w-full object-contain drop-shadow-2xl select-none"
              />
            </div>
          ))
        ) : (
          <div className="grid h-56 sm:h-80 place-items-center text-slate-400 bg-[#131127]">
            <div className="text-center">
              <ImageIcon className="mx-auto mb-2 text-slate-500" size={28} />
              <p className="text-xs sm:text-sm font-medium">无预览图片</p>
            </div>
          </div>
        )}

        {/* Counter Badge */}
        {media.length > 0 && (
          <div className="absolute top-2.5 right-2.5 sm:top-4 sm:right-4 z-20 flex items-center gap-1.5 sm:gap-2">
            <span className="rounded-full bg-black/60 backdrop-blur-xl border border-white/20 px-2.5 py-0.5 sm:px-3.5 sm:py-1 text-[0.7rem] sm:text-xs font-bold text-white shadow-lg">
              {imageIndex + 1} / {media.length}
            </span>
            {currentMedia && (
              <button
                type="button"
                onClick={() => setFullscreen(true)}
                className="grid h-6 w-6 sm:h-8 sm:w-8 place-items-center rounded-full bg-black/60 backdrop-blur-xl border border-white/20 text-white hover:bg-white hover:text-slate-900 transition-all cursor-pointer shadow-lg hover:scale-110"
                title="全屏放大"
              >
                <Maximize2 size={12} className="sm:hidden" />
                <Maximize2 size={14} className="hidden sm:block" />
              </button>
            )}
          </div>
        )}

        {/* Arrow Navigation */}
        {media.length > 1 ? (
          <>
            <button
              type="button"
              className="absolute top-1/2 left-2 sm:left-4 z-20 grid h-8 w-8 sm:h-11 sm:w-11 -translate-y-1/2 cursor-pointer place-items-center rounded-full bg-white/80 text-slate-900 shadow-2xl backdrop-blur-2xl opacity-90 sm:opacity-80 group-hover:opacity-100 transition-all duration-200 hover:scale-110 hover:bg-white"
              onClick={() => onImageIndexChange(Math.max(0, imageIndex - 1))}
              aria-label="上一张"
            >
              <ChevronLeft size={18} className="sm:hidden" />
              <ChevronLeft size={22} className="hidden sm:block" />
            </button>
            <button
              type="button"
              className="absolute top-1/2 right-2 sm:right-4 z-20 grid h-8 w-8 sm:h-11 sm:w-11 -translate-y-1/2 cursor-pointer place-items-center rounded-full bg-white/80 text-slate-900 shadow-2xl backdrop-blur-2xl opacity-90 sm:opacity-80 group-hover:opacity-100 transition-all duration-200 hover:scale-110 hover:bg-white"
              onClick={() => onImageIndexChange(Math.min(media.length - 1, imageIndex + 1))}
              aria-label="下一张"
            >
              <ChevronRight size={18} className="sm:hidden" />
              <ChevronRight size={22} className="hidden sm:block" />
            </button>
          </>
        ) : null}
      </div>

      {/* Thumbnail Bar */}
      {media.length > 1 ? (
        <div className="flex gap-2 sm:gap-3 overflow-x-auto border-b border-white/10 bg-[#090814] p-2.5 sm:p-3.5 scrollbar-none">
          {media.map((item, i) => (
            <button
              key={item.id}
              type="button"
              onClick={() => onImageIndexChange(i)}
              className={[
                'relative h-12 w-12 sm:h-16 sm:w-16 shrink-0 cursor-pointer overflow-hidden rounded-xl sm:rounded-2xl border-2 transition-all duration-200',
                i === imageIndex 
                  ? 'border-[#5B4EFF] shadow-[0_0_15px_rgba(91,78,255,0.6)] scale-105 ring-2 ring-[#5B4EFF]/40' 
                  : 'border-white/10 opacity-50 hover:opacity-100 hover:border-white/30',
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
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/90 backdrop-blur-2xl p-4 animate-in fade-in duration-200"
          onClick={() => setFullscreen(false)}
        >
          <div className="relative max-h-full max-w-full">
            <button
              type="button"
              className="absolute -top-12 right-0 text-white hover:text-white font-bold text-xs bg-white/20 px-4 py-1.5 rounded-full backdrop-blur-xl border border-white/20"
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
              imgClassName="max-h-[90vh] max-w-[95vw] object-contain rounded-2xl shadow-2xl"
            />
          </div>
        </div>
      )}
    </>
  )
}



