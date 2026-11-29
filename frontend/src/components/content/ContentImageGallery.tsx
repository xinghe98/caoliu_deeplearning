import { ChevronLeft, ChevronRight, Maximize2, Image as ImageIcon, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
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
  const touchStartRef = useRef<{ x: number; y: number } | null>(null)

  const safeIndex = Math.min(Math.max(0, imageIndex), Math.max(0, media.length - 1))
  const currentMedia = media[safeIndex]
  const isFirst = safeIndex === 0
  const isLast = safeIndex >= media.length - 1
  const hasDimensions = Boolean(
    currentMedia?.width && currentMedia?.height && currentMedia.width > 0 && currentMedia.height > 0,
  )
  const stageAspectStyle = hasDimensions
    ? { aspectRatio: `${currentMedia!.width} / ${currentMedia!.height}` }
    : undefined

  useEffect(() => {
    setFullscreen(false)
  }, [contentId])

  useEffect(() => {
    if (!fullscreen) return
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'

    function onKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        event.preventDefault()
        event.stopPropagation()
        setFullscreen(false)
      }
    }

    window.addEventListener('keydown', onKeyDown)
    return () => {
      document.body.style.overflow = previousOverflow
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [fullscreen])

  function handleTouchStart(event: React.TouchEvent<HTMLDivElement>) {
    if (media.length <= 1 || event.touches.length !== 1) {
      touchStartRef.current = null
      return
    }
    const touch = event.touches[0]
    touchStartRef.current = { x: touch.clientX, y: touch.clientY }
  }

  function handleTouchEnd(event: React.TouchEvent<HTMLDivElement>) {
    const start = touchStartRef.current
    touchStartRef.current = null
    if (!start || media.length <= 1 || event.changedTouches.length === 0) return
    const touch = event.changedTouches[0]
    const deltaX = touch.clientX - start.x
    const deltaY = touch.clientY - start.y
    if (Math.abs(deltaX) > 45 && Math.abs(deltaX) > Math.abs(deltaY) * 1.2) {
      if (deltaX < 0 && safeIndex < media.length - 1) {
        onImageIndexChange(safeIndex + 1)
      } else if (deltaX > 0 && safeIndex > 0) {
        onImageIndexChange(safeIndex - 1)
      }
    }
  }

  return (
    <>
      <div
        style={stageAspectStyle}
        className={[
          'relative w-full bg-[#0D0C1D] overflow-hidden group',
          media.length > 0
            ? hasDimensions
              ? 'min-h-[13rem] max-h-[52svh] sm:max-h-[65vh] md:max-h-[70vh]'
              : 'min-h-[15rem] max-h-[52svh] sm:max-h-[65vh] md:max-h-[70vh]'
            : '',
        ].filter(Boolean).join(' ')}
        onTouchStart={handleTouchStart}
        onTouchEnd={handleTouchEnd}
      >
        {media.length > 0 ? (
          media.map((item, i) => {
            const isActive = i === safeIndex
            const isNear = Math.abs(i - safeIndex) <= 1
            return (
              <div
                key={item.id}
                aria-hidden={!isActive}
                className={[
                  'flex w-full items-center justify-center transition-opacity duration-200',
                  isActive
                    ? hasDimensions
                      ? 'absolute inset-0 z-10 opacity-100'
                      : 'relative z-10 min-h-[15rem] max-h-[52svh] sm:max-h-[65vh] md:max-h-[70vh] opacity-100'
                    : 'pointer-events-none absolute inset-0 z-0 opacity-0',
                ].join(' ')}
              >
                {isNear ? (
                  <AuthImage
                    contentId={contentId}
                    mediaId={item.id}
                    alt={title}
                    lazy={false}
                    className={
                      hasDimensions
                        ? 'h-full w-full'
                        : 'mx-auto min-h-[15rem] max-h-[52svh] sm:max-h-[65vh] md:max-h-[70vh] w-full'
                    }
                    imgClassName={
                      hasDimensions
                        ? 'mx-auto h-full w-full object-contain drop-shadow-2xl select-none'
                        : 'mx-auto max-h-[52svh] sm:max-h-[65vh] md:max-h-[70vh] w-full object-contain drop-shadow-2xl select-none'
                    }
                  />
                ) : null}
              </div>
            )
          })
        ) : (
          <div className="grid h-56 sm:h-80 place-items-center text-slate-400 bg-[#131127]">
            <div className="text-center">
              <ImageIcon className="mx-auto mb-2 text-slate-500" size={28} />
              <p className="text-xs sm:text-sm font-medium">无预览图片</p>
            </div>
          </div>
        )}

        {/* Counter Badge & Fullscreen Trigger */}
        {media.length > 0 && (
          <div className="absolute top-2.5 right-2.5 sm:top-4 sm:right-4 z-20 flex items-center gap-1.5 sm:gap-2">
            <span className="rounded-full bg-black/60 backdrop-blur-xl border border-white/20 px-2.5 py-1 sm:px-3.5 sm:py-1 text-[0.7rem] sm:text-xs font-bold text-white shadow-lg tabular-nums">
              {safeIndex + 1} / {media.length}
            </span>
            {currentMedia && (
              <button
                type="button"
                onClick={() => setFullscreen(true)}
                aria-label="全屏放大"
                title="全屏放大"
                className="grid h-9 w-9 sm:h-10 sm:w-10 place-items-center rounded-full bg-black/60 backdrop-blur-xl border border-white/20 text-white [@media(hover:hover)]:hover:bg-white [@media(hover:hover)]:hover:text-slate-900 transition duration-200 cursor-pointer shadow-lg [@media(hover:hover)]:hover:scale-105"
              >
                <Maximize2 size={15} />
              </button>
            )}
          </div>
        )}

        {/* Arrow Navigation */}
        {media.length > 1 ? (
          <>
            <button
              type="button"
              disabled={isFirst}
              className={`absolute top-1/2 left-2 sm:left-4 z-20 grid h-10 w-10 sm:h-11 sm:w-11 -translate-y-1/2 place-items-center rounded-full bg-white/85 text-slate-900 shadow-2xl backdrop-blur-2xl transition duration-200 ${
                isFirst
                  ? 'opacity-35 cursor-not-allowed'
                  : 'cursor-pointer opacity-90 sm:opacity-80 [@media(hover:hover)]:group-hover:opacity-100 [@media(hover:hover)]:hover:scale-105 [@media(hover:hover)]:hover:bg-white'
              }`}
              onClick={() => onImageIndexChange(Math.max(0, safeIndex - 1))}
              aria-label="上一张"
            >
              <ChevronLeft size={20} />
            </button>
            <button
              type="button"
              disabled={isLast}
              className={`absolute top-1/2 right-2 sm:right-4 z-20 grid h-10 w-10 sm:h-11 sm:w-11 -translate-y-1/2 place-items-center rounded-full bg-white/85 text-slate-900 shadow-2xl backdrop-blur-2xl transition duration-200 ${
                isLast
                  ? 'opacity-35 cursor-not-allowed'
                  : 'cursor-pointer opacity-90 sm:opacity-80 [@media(hover:hover)]:group-hover:opacity-100 [@media(hover:hover)]:hover:scale-105 [@media(hover:hover)]:hover:bg-white'
              }`}
              onClick={() => onImageIndexChange(Math.min(media.length - 1, safeIndex + 1))}
              aria-label="下一张"
            >
              <ChevronRight size={20} />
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
              aria-label={`查看第 ${i + 1} 张图片`}
              aria-current={i === safeIndex ? 'true' : undefined}
              onClick={() => onImageIndexChange(i)}
              className={[
                'relative h-12 w-12 sm:h-16 sm:w-16 shrink-0 cursor-pointer overflow-hidden rounded-xl sm:rounded-2xl border-2 transition duration-200',
                i === safeIndex
                  ? 'border-[#5B4EFF] shadow-[0_0_15px_rgba(91,78,255,0.6)] scale-105 ring-2 ring-[#5B4EFF]/40'
                  : 'border-white/10 opacity-50 [@media(hover:hover)]:hover:opacity-100 [@media(hover:hover)]:hover:border-white/30',
              ].join(' ')}
            >
              <AuthImage contentId={contentId} mediaId={item.id} lazy={true} className="h-full w-full object-cover" />
            </button>
          ))}
        </div>
      ) : null}

      {/* Fullscreen Overlay Modal */}
      {fullscreen && currentMedia && typeof document !== 'undefined'
        ? createPortal(
            <div
              role="dialog"
              aria-modal="true"
              aria-label="全屏预览"
              data-fullscreen-gallery="true"
              className="fixed inset-0 z-50 flex items-center justify-center bg-black/92 backdrop-blur-2xl p-4 sm:p-8 animate-in fade-in duration-200"
              onClick={() => setFullscreen(false)}
              onTouchStart={handleTouchStart}
              onTouchEnd={handleTouchEnd}
            >
              {/* Top Bar */}
              <div className="fixed top-[max(1rem,env(safe-area-inset-top))] right-4 left-4 z-50 flex items-center justify-between gap-3 pointer-events-none">
                <span className="pointer-events-auto rounded-full bg-white/15 backdrop-blur-xl border border-white/20 px-3.5 py-1.5 text-xs font-bold text-white tabular-nums">
                  {safeIndex + 1} / {media.length}
                </span>
                <button
                  type="button"
                  className="pointer-events-auto inline-flex min-h-10 items-center gap-1.5 text-white [@media(hover:hover)]:hover:bg-white [@media(hover:hover)]:hover:text-slate-900 font-bold text-xs bg-white/15 px-4 py-2 rounded-full backdrop-blur-xl border border-white/25 transition-colors cursor-pointer"
                  onClick={(event) => {
                    event.stopPropagation()
                    setFullscreen(false)
                  }}
                >
                  <X size={15} /> 关闭 (Esc)
                </button>
              </div>

              {media.length > 1 ? (
                <>
                  <button
                    type="button"
                    disabled={isFirst}
                    aria-label="上一张"
                    onClick={(event) => {
                      event.stopPropagation()
                      if (!isFirst) onImageIndexChange(safeIndex - 1)
                    }}
                    className={`fixed top-1/2 left-3 sm:left-6 z-50 grid h-11 w-11 -translate-y-1/2 place-items-center rounded-full bg-white/85 text-slate-900 shadow-2xl backdrop-blur-2xl transition duration-200 ${
                      isFirst ? 'opacity-35 cursor-not-allowed' : 'cursor-pointer [@media(hover:hover)]:hover:scale-105 [@media(hover:hover)]:hover:bg-white'
                    }`}
                  >
                    <ChevronLeft size={22} />
                  </button>
                  <button
                    type="button"
                    disabled={isLast}
                    aria-label="下一张"
                    onClick={(event) => {
                      event.stopPropagation()
                      if (!isLast) onImageIndexChange(safeIndex + 1)
                    }}
                    className={`fixed top-1/2 right-3 sm:right-6 z-50 grid h-11 w-11 -translate-y-1/2 place-items-center rounded-full bg-white/85 text-slate-900 shadow-2xl backdrop-blur-2xl transition duration-200 ${
                      isLast ? 'opacity-35 cursor-not-allowed' : 'cursor-pointer [@media(hover:hover)]:hover:scale-105 [@media(hover:hover)]:hover:bg-white'
                    }`}
                  >
                    <ChevronRight size={22} />
                  </button>
                </>
              ) : null}

              <div
                className="relative max-h-full max-w-full"
                onClick={(event) => event.stopPropagation()}
              >
                <AuthImage
                  contentId={contentId}
                  mediaId={currentMedia.id}
                  alt={title}
                  lazy={false}
                  className="max-h-[88dvh] max-w-[92vw]"
                  imgClassName="max-h-[88dvh] max-w-[92vw] object-contain rounded-2xl shadow-2xl select-none"
                />
              </div>
            </div>,
            document.body,
          )
        : null}
    </>
  )
}



