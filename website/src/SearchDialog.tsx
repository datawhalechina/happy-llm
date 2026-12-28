import { useState, useEffect, useRef } from 'react'
import { ArrowRight, Search, X } from 'lucide-react'
import { locales, href, chapters, type Hit, type Lang, type Page } from './book'

const cache = new Map<Lang, Hit[]>()
export default function SearchDialog({ lang, close }: { lang: Lang; close: () => void }) {
  const t = locales[lang]
  const dialog = useRef<HTMLDialogElement>(null)
  const [query, setQuery] = useState('')
  const [index, setIndex] = useState(cache.get(lang))
  const [active, setActive] = useState(0)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    dialog.current?.showModal()
    if (index) return
    fetch('./site/content/' + lang + '/search.json')
      .then((r) => r.json())
      .then((data) => {
        setIndex(data)
        cache.set(lang, data)
      })
      .catch(() => setFailed(true))
  }, [])
  useEffect(() => {
    dialog.current?.querySelector('[aria-selected=true]')?.scrollIntoView({ block: 'nearest' })
  }, [active])
  const term = query.trim().toLocaleLowerCase()
  const quick: Page[] = ['setup', 'preface', ...chapters]
  const results: Hit[] = term
    ? (index ?? [])
        .map((hit) => {
          const heading = hit.id ? hit.title : t.titles[hit.page]
          const pos = hit.text.toLocaleLowerCase().indexOf(term)
          const priority = heading.toLocaleLowerCase().includes(term) ? 2 : pos >= 0 ? 1 : 0
          return {
            ...hit,
            priority,
            title: heading,
            text: (pos > 42 ? '…' : '') + hit.text.slice(Math.max(0, pos - 42), Math.max(0, pos) + 110),
          }
        })
        .filter((hit) => hit.priority > 0)
        .sort((a, b) => b.priority - a.priority)
        .slice(0, 32)
    : quick.map((page) => ({ page, id: '', title: t.titles[page], text: '' }))
  return (
    <dialog
      ref={dialog}
      className="search-panel"
      aria-label={t.search}
      onCancel={close}
      onClick={(e) => {
        if (e.target === dialog.current) close()
      }}
    >
      <div>
        <div className="input-bar">
          <Search />
          <input
            autoFocus
            type="text"
            role="combobox"
            autoComplete="off"
            aria-expanded="true"
            aria-controls="matches"
            aria-activedescendant={results.length ? 'hit-' + active : undefined}
            aria-label={t.search}
            placeholder={t.searchHint}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value)
              setActive(0)
              dialog.current?.querySelector('ul')?.scrollTo(0, 0)
            }}
            onKeyDown={(e) => {
              if (!results.length || e.nativeEvent.isComposing) return
              if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                e.preventDefault()
                setActive((active + (e.key === 'ArrowDown' ? 1 : -1) + results.length) % results.length)
              }
              if (e.key === 'Enter') {
                const hit = results[active]
                location.hash = href(lang, hit.page, hit.id)
                close()
              }
            }}
          />
          <button onClick={close} aria-label={t.close}>
            <X />
          </button>
        </div>
        <div className="result-count">
          {!term
            ? t.suggestions
            : failed
              ? t.failed
              : !index
                ? t.loading
                : results.length
                  ? t.results
                  : t.empty}
        </div>
        <ul id="matches" role="listbox">
          {results.map((hit, i) => (
            <li role="option" id={'hit-' + i} key={i} aria-selected={i === active}>
              <a href={href(lang, hit.page, hit.id)} onClick={close}>
                <div>
                  {hit.id && <small>{t.titles[hit.page]}</small>}
                  <strong>{hit.title}</strong>
                  {hit.text && <p>{hit.text}</p>}
                </div>
                <ArrowRight className="forward" size={16} />
              </a>
            </li>
          ))}
        </ul>
      </div>
    </dialog>
  )
}
