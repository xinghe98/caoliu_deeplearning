import type { ContentRead } from '../../api/types'
import { ContentBody } from './ContentBody'
import { ContentImageGallery } from './ContentImageGallery'

type ContentArticleProps = {
  item: ContentRead
  activeLabel?: number | null
  imageIndex: number
  onImageIndexChange: (index: number) => void
  busy: boolean
  error: string
  onLike: () => void
  onDislike: () => void
  onSkip: () => void
  onWatched: () => void
  onCopyMagnet: () => void
  onOpenMagnet: () => void
  onOpenSource?: () => void
  xunleiOpen?: boolean
  onToggleXunlei?: () => void
  onCloseXunlei?: () => void
}

export function ContentArticle({
  item,
  activeLabel,
  imageIndex,
  onImageIndexChange,
  busy,
  error,
  onLike,
  onDislike,
  onSkip,
  onWatched,
  onCopyMagnet,
  onOpenMagnet,
  onOpenSource,
  xunleiOpen,
  onToggleXunlei,
  onCloseXunlei,
}: ContentArticleProps) {
  const media = item.media ?? []

  return (
    <article className="overflow-hidden rounded-2xl sm:rounded-3xl md:rounded-[2.25rem] glass-card transition-shadow duration-200">
      <ContentImageGallery
        contentId={item.id}
        title={item.title_clean}
        media={media}
        imageIndex={imageIndex}
        onImageIndexChange={onImageIndexChange}
      />
      <ContentBody
        item={item}
        activeLabel={activeLabel}
        busy={busy}
        error={error}
        onLike={onLike}
        onDislike={onDislike}
        onSkip={onSkip}
        onWatched={onWatched}
        onCopyMagnet={onCopyMagnet}
        onOpenMagnet={onOpenMagnet}
        onOpenSource={onOpenSource}
        xunleiOpen={xunleiOpen}
        onToggleXunlei={onToggleXunlei}
        onCloseXunlei={onCloseXunlei}
      />
    </article>
  )
}



