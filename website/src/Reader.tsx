import { memo, useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  BookOpen,
  ChevronDown,
  ChevronsUp,
  List,
  Minus,
  Plus,
  X,
} from 'lucide-react'
import { ids, chapters, latestChapter, href, locales, type Page, type BookPage, type Lang, type Route } from './book'
import NewBadge from './NewBadge'
import 'katex/dist/katex.min.css'
import 'highlight.js/styles/github-adaptive.css'

const Prose = memo(function Prose({ html, lang }: { html: string; lang: Lang }) {
  const ref = useRef<HTMLDivElement>(null)
  const dialog = useRef<HTMLDialogElement>(null)
  const t = locales[lang]
  useLayoutEffect(() => {
    const node = ref.current!
    for (const pre of node.querySelectorAll('pre')) {
      const button = document.createElement('button')
      button.textContent = t.copy
      button.onclick = async () => {
        try {
          await navigator.clipboard.writeText(pre.querySelector('code')!.textContent || '')
          button.textContent = t.copied
        } catch {
          button.textContent = t.copyError
        }
        setTimeout(() => {
          button.textContent = t.copy
        }, 1800)
      }
      const wrapper = document.createElement('div')
      wrapper.className = 'snippet'
      wrapper.dir = 'ltr'
      const header = document.createElement('div')
      header.textContent = pre.dataset.lang || 'text'
      header.append(button)
      pre.replaceWith(wrapper)
      wrapper.append(header, pre)
    }
    for (const image of node.querySelectorAll('img')) {
      image.tabIndex = 0
      image.title = t.enlarge
      image.onclick = () => {
        const preview = dialog.current!.querySelector('img')!
        preview.src = image.src
        preview.alt = image.alt
        dialog.current?.showModal()
      }
      image.onkeydown = (e) => {
        if (e.key === 'Enter') image.click()
      }
    }
    for (const table of node.querySelectorAll('table')) {
      const wrapper = document.createElement('div')
      wrapper.className = 'table-scroll'
      table.replaceWith(wrapper)
      wrapper.append(table)
    }
  }, [html, t])
  return (
    <>
      <div className="prose" ref={ref} dangerouslySetInnerHTML={{ __html: html }} />
      <dialog ref={dialog} className="zoom" onClick={() => dialog.current?.close()}>
        <button aria-label={t.close}>
          <X />
        </button>
        <img alt="" />
      </dialog>
    </>
  )
})

function scrollBehavior(): ScrollBehavior {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'
}

// Keep the last complete chapter on screen until its replacement is ready.
// The reader is keyed by language, so this cache only holds one edition.
function useChapter(lang: Lang, page: Page) {
  const cache = useRef(new Map<Page, BookPage>())
  const [chapter, setChapter] = useState<{ page: Page; book?: BookPage; error?: boolean }>({ page })
  const [attempt, setAttempt] = useState(0)
  useLayoutEffect(() => {
    const cached = cache.current.get(page)
    if (cached) {
      setChapter({ page, book: cached })
      return
    }
    const abort = new AbortController()
    fetch('./site/content/' + lang + '/' + page + '.json', { signal: abort.signal })
      .then((response) => {
        if (!response.ok) throw new Error(response.statusText)
        return response.json()
      })
      .then((book: BookPage) => {
        if (abort.signal.aborted) return
        cache.current.set(page, book)
        setChapter({ page, book })
      })
      .catch(() => {
        if (!abort.signal.aborted) setChapter({ page, error: true })
      })
    return () => abort.abort()
  }, [lang, page, attempt])
  function retry() {
    setChapter({ page })
    setAttempt((value) => value + 1)
  }
  return { ...chapter, retry }
}

export default function Reader({ route, page: requestedPage }: { route: Route; page: Page }) {
  const { lang, section } = route
  const t = locales[lang]
  const { page, book, error, retry } = useChapter(lang, requestedPage)
  const pending = requestedPage !== page
  const [open, setOpen] = useState<'toc' | 'book' | null>(null)
  const [current, setCurrent] = useState('')
  const [size, setSize] = useState(Number(localStorage.getItem('happy-size')) || 17)
  const progress = useRef<HTMLDivElement>(null)
  const article = useRef<HTMLElement>(null)
  const lastIndex = useRef<number | null>(null)
  const toc = useRef<HTMLElement>(null)
  const tocSelection = useRef('')
  const num = chapters.indexOf(page) + 1
  const i = ids.indexOf(page)
  // Animate the committed chapter, not the pending request or a section link.
  useLayoutEffect(() => {
    if (!book) return
    const previous = lastIndex.current
    lastIndex.current = i
    if (previous === null || previous === i || scrollBehavior() === 'instant') return

    const direction = Math.sign(i - previous) * (lang === 'ar' ? -1 : 1)
    const animation = article.current!.animate(
      [{ transform: `translateX(${direction * 14}px)` }, { transform: 'translateX(0)' }],
      { id: 'chapter-enter', duration: 260, easing: 'cubic-bezier(0.22, 0.7, 0.25, 1)' },
    )
    return () => animation.cancel()
  }, [book, i, lang])

  useLayoutEffect(() => {
    setOpen(null)
    if (pending) return
    if (!book) {
      window.scrollTo(0, 0)
      if (progress.current) progress.current.style.transform = 'scaleX(0)'
      return
    }
    const headings = Array.from(document.querySelectorAll<HTMLElement>('.prose h2,.prose h3,.prose h4'))
    const target = headings.find((h) => h.id === section || h.dataset.slug === section)
    const visibleHeadings = headings.filter((h) => h.tagName !== 'H4').reverse()
    // Only animate explicit TOC clicks. Deep links and language switches should
    // open at the right heading without traversing the entire chapter.
    const behavior = section && tocSelection.current === section ? scrollBehavior() : 'instant'
    tocSelection.current = ''
    if (target) target.scrollIntoView({ behavior, block: 'start' })
    else {
      window.scrollTo(0, 0)
      if (toc.current) toc.current.scrollTop = 0
    }
    if (num) localStorage.setItem('happy-last', page)
    let destination = behavior === 'smooth' ? target?.id : undefined
    let settled: number | undefined
    let previous: string | undefined
    function update(event?: Event) {
      const max = document.documentElement.scrollHeight - window.innerHeight
      const pct = Math.min(1, window.scrollY / Math.max(1, max))
      if (progress.current) progress.current.style.transform = 'scaleX(' + pct + ')'
      // Keep the chosen link highlighted while passing intermediate sections.
      // Resume tracking at the actual position even if the user stops the scroll.
      if (destination) {
        window.clearTimeout(settled)
        settled = window.setTimeout(
          () => {
            destination = undefined
            update()
          },
          event ? 150 : 500,
        )
      }
      const active =
        destination || visibleHeadings.find((h) => pct === 1 || h.getBoundingClientRect().top < 155)?.id || ''
      if (active !== previous) {
        setCurrent(active)
        previous = active
        if (num) localStorage.setItem('happy-position', active)
      }
    }
    update()
    window.addEventListener('scroll', update, { passive: true })
    const resize = new ResizeObserver(() => update())
    resize.observe(document.body)
    return () => {
      window.clearTimeout(settled)
      window.removeEventListener('scroll', update)
      resize.disconnect()
    }
  }, [book, pending, route])
  useEffect(() => {
    if (current) {
      const nav = toc.current
      const link = nav?.querySelector<HTMLElement>('.current')
      if (
        nav &&
        link &&
        (link.offsetTop < nav.scrollTop ||
          link.offsetTop + link.offsetHeight > nav.scrollTop + nav.clientHeight)
      ) {
        nav.scrollTo({ top: link.offsetTop - nav.clientHeight * 0.4, behavior: scrollBehavior() })
      }
    }
  }, [current, open])
  function backToTop() {
    setOpen(null)
    window.scrollTo({ top: 0, behavior: scrollBehavior() })
  }
  const changeSize = (d: number) => {
    setSize(size + d)
    localStorage.setItem('happy-size', String(size + d))
  }
  const adjacent = (target: Page, back = false) =>
    target && (
      <a href={href(lang, target)}>
        {back && <ArrowLeft size={18} className="forward" />}
        <div>
          <small>{back ? t.previous : t.next}</small>
          {t.titles[target]}
        </div>
        {!back && <ArrowRight size={18} className="forward" />}
      </a>
    )
  return (
    <main className="reader" style={{ '--text-size': size + 'px' } as CSSProperties}>
      <div className="progress" ref={progress} />
      <div className="reader-layout">
        <div className="reader-mobile">
          <button aria-expanded={open === 'book'} onClick={() => setOpen(open === 'book' ? null : 'book')}>
            <BookOpen size={17} />
            {t.catalog}
            <ChevronDown size={14} />
          </button>
          <button aria-expanded={open === 'toc'} onClick={() => setOpen(open === 'toc' ? null : 'toc')}>
            <List size={17} />
            {t.onPage}
            <ChevronDown size={14} />
          </button>
        </div>
        <aside className={'book-nav' + (open === 'book' ? ' open' : '')}>
          <a href={href(lang, 'catalog')} className="aside-title">
            <BookOpen size={18} />
            {t.catalog}
          </a>
          {ids.map((id) => (
            <a
              key={id}
              className={id === requestedPage ? 'current' : ''}
              aria-current={id === requestedPage ? 'page' : undefined}
              href={href(lang, id)}
              onClick={() => setOpen(null)}
            >
              {chapters.includes(id) && <span className="book-number" dir="ltr">0{chapters.indexOf(id) + 1}</span>}
              <span>
                {t.titles[id]}
                {id === latestChapter && <NewBadge lang={lang} />}
              </span>
            </a>
          ))}
        </aside>
        <article ref={article} data-page={page} aria-busy={pending || (!book && !error)}>
          <div className="article-head">
            <strong>{num ? t.chapter.replace('{n}', String(num)) : 'Happy-LLM'}</strong>
            <div className="type-tools">
              <button disabled={size <= 15} title={t.smaller} onClick={() => changeSize(-1)}>
                <Minus size={16} />
              </button>
              <span>Aa</span>
              <button disabled={size >= 22} title={t.larger} onClick={() => changeSize(1)}>
                <Plus size={16} />
              </button>
            </div>
          </div>
          <h1>{t.titles[page]}</h1>
          {book ? (
            <Prose html={book.html} lang={lang} />
          ) : error ? (
            <button onClick={retry}>
              {t.failed} {t.retry}
            </button>
          ) : (
            <p>{t.loading}</p>
          )}
          {book && t.translation && <p className="translation-note">{t.translation}</p>}
          <div className="adjacent">
            {adjacent(ids[i - 1], true)}
            {adjacent(ids[i + 1])}
          </div>
        </article>
        <aside ref={toc} className={'toc' + (open === 'toc' ? ' open' : '')}>
          <div className="aside-title">
            <List size={18} />
            {t.onPage}
          </div>
          {book?.toc.map((h) => (
            <a
              key={h.id}
              href={href(lang, page, h.id)}
              className={(current === h.id ? 'current ' : '') + 'level-' + h.level}
              aria-current={current === h.id ? 'location' : undefined}
              onClick={(event) => {
                if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
                tocSelection.current = h.id
                setOpen(null)
              }}
            >
              {h.text}
            </a>
          ))}
          <button onClick={backToTop}>
            <ArrowUp size={15} />
            {t.top}
          </button>
        </aside>
      </div>
      <button className="top-button" title={t.top} onClick={backToTop}>
        <ChevronsUp size={18} />
      </button>
    </main>
  )
}
