import { locales, type Lang } from './book'

export default function NewBadge({ lang }: { lang: Lang }) {
  const label = locales[lang].latest
  return (
    <small className="new-badge" role="img" aria-label={label} title={label}>
      💡 NEW
    </small>
  )
}
