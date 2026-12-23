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
  const thumbStripRef = useRef<HTMLDivElement | null>(null)
  const thumbRefs = useRef<Array<HTMLButtonElement | null>>([])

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
    if (media.length <= 1) return
    const strip = thumbStripRef.current
    const btn = thumbRefs.current[safeIndex]
    if (!strip || !btn) return
    const targetLeft = btn.offsetLeft - strip.clientWidth / 2 + btn.offsetWidth / 2
    const reduced =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches
    strip.scrollTo({
      left: Math.max(0, targetLeft),
      behavior: reduced ? 'auto' : 'smooth',
    })
  }, [safeIndex, media.length])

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
          'group relative w-full overflow-hidden bg-matte',
          media.length > 0
            ? hasDimensions
              ? 'min-h-[14rem] max-h-[56svh] sm:max-h-[64vh] lg:max-h-[68vh]'
              : 'min-h-[15rem] max-h-[56svh] sm:max-h-[64vh] lg:max-h-[68vh]'
            : '',
        ]
          .filter(Boolean)
          .join(' ')}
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
                      : 'relative z-10 min-h-[15rem] max-h-[56svh] opacity-100 sm:max-h-[64vh] lg:max-h-[68vh]'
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
                        ? 'h-full w-full bg-transparent'
                        : 'mx-auto min-h-[15rem] max-h-[56svh] w-full bg-transparent sm:max-h-[64vh] lg:max-h-[68vh]'
                    }
                    imgClassName={
                      hasDimensions
                        ? 'mx-auto h-full w-full object-contain select-none'
                        : 'mx-auto max-h-[56svh] w-full object-contain select-none sm:max-h-[64vh] lg:max-h-[68vh]'
                    }
                  />
                ) : null}
              </div>
            )
          })
        ) : (
          <div className="grid h-56 place-items-center bg-matte text-subtle sm:h-80">
            <div className="text-center">
              <ImageIcon className="mx-auto mb-2 text-subtle" size={28} />
              <p className="text-xs font-medium sm:text-sm">无预览图片</p>
            </div>
          </div>
        )}

        {media.length > 0 && (
          <div className="absolute top-2.5 right-2.5 z-20 flex items-center gap-2 sm:top-3 sm:right-3">
            <span className="rounded-lg border border-line bg-matte/90 px-2.5 py-1.5 font-mono text-xs font-medium tabular-nums text-ink">
              {safeIndex + 1} / {media.length}
            </span>
            {currentMedia && (
              <button
                type="button"
                onClick={() => setFullscreen(true)}
                aria-label="全屏放大"
                title="全屏放大"
                className="grid h-11 w-11 place-items-center rounded-lg border border-line bg-matte/90 text-ink transition-colors duration-150 hover:bg-elevated cursor-pointer"
              >
                <Maximize2 size={16} />
              </button>
            )}
          </div>
        )}

        {media.length > 1 ? (
          <>
            <button
              type="button"
              disabled={isFirst}
              className={`absolute top-1/2 left-2 z-20 grid h-11 w-11 -translate-y-1/2 place-items-center rounded-full border border-line bg-matte/90 text-ink transition-colors duration-150 sm:left-3 ${
                isFirst
                  ? 'cursor-not-allowed opacity-30'
                  : 'cursor-pointer opacity-90 hover:bg-elevated hover:opacity-100'
              }`}
              onClick={() => onImageIndexChange(Math.max(0, safeIndex - 1))}
              aria-label="上一张"
            >
              <ChevronLeft size={20} />
            </button>
            <button
              type="button"
              disabled={isLast}
              className={`absolute top-1/2 right-2 z-20 grid h-11 w-11 -translate-y-1/2 place-items-center rounded-full border border-line bg-matte/90 text-ink transition-colors duration-150 sm:right-3 ${
                isLast
                  ? 'cursor-not-allowed opacity-30'
                  : 'cursor-pointer opacity-90 hover:bg-elevated hover:opacity-100'
              }`}
              onClick={() => onImageIndexChange(Math.min(media.length - 1, safeIndex + 1))}
              aria-label="下一张"
            >
              <ChevronRight size={20} />
            </button>
          </>
        ) : null}
      </div>

      {media.length > 1 ? (
        <div
          ref={thumbStripRef}
          className="flex gap-2 overflow-x-auto border-t border-line bg-surface p-2.5 scrollbar-none sm:p-3"
        >
          {media.map((item, i) => (
            <button
              key={item.id}
              ref={(el) => {
                thumbRefs.current[i] = el
              }}
              type="button"
              aria-label={`查看第 ${i + 1} 张图片`}
              aria-current={i === safeIndex ? 'true' : undefined}
              onClick={() => onImageIndexChange(i)}
              className={[
                'relative h-12 w-12 shrink-0 cursor-pointer overflow-hidden rounded-lg border transition-opacity duration-150 sm:h-14 sm:w-14',
                i === safeIndex
                  ? 'border-accent opacity-100 ring-2 ring-accent/40'
                  : 'border-line opacity-45 hover:opacity-90',
              ].join(' ')}
            >
              <AuthImage contentId={contentId} mediaId={item.id} lazy={true} className="h-full w-full" />
            </button>
          ))}
        </div>
      ) : null}

      {fullscreen && currentMedia && typeof document !== 'undefined'
        ? createPortal(
            <div
              role="dialog"
              aria-modal="true"
              aria-label="全屏预览"
              data-fullscreen-gallery="true"
              className="fixed inset-0 z-50 flex items-center justify-center bg-matte/97 p-3 animate-in sm:p-8"
              onClick={() => setFullscreen(false)}
              onTouchStart={handleTouchStart}
              onTouchEnd={handleTouchEnd}
            >
              <div className="pointer-events-none fixed inset-x-3 top-[max(0.75rem,env(safe-area-inset-top,0px))] z-50 flex items-center justify-between gap-3 sm:inset-x-6">
                <span className="pointer-events-auto rounded-lg border border-line bg-surface px-3 py-1.5 font-mono text-xs font-medium tabular-nums text-ink">
                  {safeIndex + 1} / {media.length}
                </span>
                <button
                  type="button"
                  aria-label="关闭全屏预览"
                  className="ui-btn-secondary pointer-events-auto min-h-11"
                  onClick={(event) => {
                    event.stopPropagation()
                    setFullscreen(false)
                  }}
                >
                  <X size={16} />
                  <span>关闭</span>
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
                    className={`fixed top-1/2 left-3 z-50 grid h-11 w-11 -translate-y-1/2 place-items-center rounded-full border border-line bg-surface text-ink transition-colors sm:left-6 ${
                      isFirst
                        ? 'cursor-not-allowed opacity-30'
                        : 'cursor-pointer hover:bg-elevated'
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
                    className={`fixed top-1/2 right-3 z-50 grid h-11 w-11 -translate-y-1/2 place-items-center rounded-full border border-line bg-surface text-ink transition-colors sm:right-6 ${
                      isLast
                        ? 'cursor-not-allowed opacity-30'
                        : 'cursor-pointer hover:bg-elevated'
                    }`}
                  >
                    <ChevronRight size={22} />
                  </button>
                </>
              ) : null}

              <div className="relative max-h-full max-w-full" onClick={(event) => event.stopPropagation()}>
                <AuthImage
                  contentId={contentId}
                  mediaId={currentMedia.id}
                  alt={title}
                  lazy={false}
                  className="max-h-[82dvh] max-w-[94vw] bg-transparent"
                  imgClassName="max-h-[82dvh] max-w-[94vw] object-contain select-none"
                />
              </div>
            </div>,
            document.body,
          )
        : null}
    </>
  )
}
