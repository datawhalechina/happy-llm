import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowRight,
  ArrowUpRight,
  Check,
  ChevronDown,
  Download,
  Globe2,
  Menu,
  Moon,
  Sun,
  Search,
  X,
} from 'lucide-react'
import {
  languages,
  locales,
  chapters,
  latestChapter,
  currentRoute,
  href,
  isPage,
  github,
  pdf,
  type Lang,
  type Route,
} from './book'
import Reader from './Reader'
import NewBadge from './NewBadge'
import SearchDialog from './SearchDialog'
import Surface from './Surface'
import '@fontsource-variable/manrope'
import '@fontsource-variable/space-grotesk'
import '@fontsource-variable/noto-sans-arabic'
import './style.css'
import './reader.css'

function Mark({ lang }: { lang: Lang }) {
  return (
    <a className="brand" dir="ltr" href={href(lang)}>
      <img src="./site/mark.svg" alt="" width="31" height="28" />
      <span>Happy-LLM</span>
    </a>
  )
}

function GitHubIcon() {
  return (
    <svg viewBox="0 0 24 24" width="21" height="21" fill="currentColor" aria-hidden="true">
      <path d="M12 .6C5.53.6.3 5.86.3 12.33c0 5.17 3.35 9.56 8 11.11.58.11.8-.25.8-.56l-.02-2.18c-3.25.71-3.94-1.38-3.94-1.38-.54-1.36-1.3-1.72-1.3-1.72-1.06-.73.08-.71.08-.71 1.17.08 1.79 1.21 1.79 1.21 1.05 1.79 2.74 1.28 3.41.98.11-.76.41-1.28.75-1.57-2.6-.3-5.33-1.3-5.33-5.79 0-1.28.46-2.33 1.2-3.15-.12-.3-.52-1.49.12-3.1 0 0 .98-.32 3.22 1.2a11.2 11.2 0 015.86 0c2.24-1.52 3.22-1.2 3.22-1.2.64 1.61.24 2.8.12 3.1a4.56 4.56 0 011.2 3.15c0 4.51-2.74 5.48-5.35 5.77.42.37.8 1.08.8 2.18l-.02 3.23c0 .31.22.67.81.56a11.72 11.72 0 00-3.7-22.84Z" />
    </svg>
  )
}

function ThemeToggle({ lang }: { lang: Lang }) {
  const [dark, setDark] = useState(document.documentElement.dataset.theme === 'dark')
  const label = dark ? locales[lang].light : locales[lang].dark
  useLayoutEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  }, [dark])
  useEffect(() => {
    const system = matchMedia('(prefers-color-scheme: dark)')
    const followSystem = () => {
      if (!localStorage.getItem('happy-reader')) setDark(system.matches)
    }
    system.addEventListener('change', followSystem)
    return () => system.removeEventListener('change', followSystem)
  }, [])
  function toggle() {
    localStorage.setItem('happy-reader', dark ? 'light' : 'dark')
    setDark(!dark)
  }
  return (
    <button className="theme-toggle" type="button" aria-label={label} title={label} onClick={toggle}>
      {dark ? <Sun size={20} /> : <Moon size={20} />}
    </button>
  )
}

function Header({ route, onSearch }: { route: Route; onSearch: () => void }) {
  const { lang, page, section } = route
  const t = locales[lang]
  const [menu, setMenu] = useState<'languages' | 'navigation' | null>(null)
  const bar = useRef<HTMLElement>(null)
  const [switchSection, setSwitchSection] = useState('')
  function toggleLanguages() {
    // Switching while reading should keep the visible section, even after scrolling.
    const target = document.querySelector<HTMLAnchorElement>('.toc .current')
    const id = target ? new URLSearchParams(target.hash.split('?')[1]).get('id') : ''
    setSwitchSection(isPage(page) ? id || (window.scrollY > 100 ? section : '') : '')
    setMenu(menu === 'languages' ? null : 'languages')
  }
  const [scrollCatalog, setCatalog] = useState(false)
  useEffect(() => {
    const dismiss = (e: PointerEvent) => {
      if (
        !bar.current?.contains(e.target as Node) ||
        (e.target as Element).closest('.brand,.theme-toggle,.github')
      )
        setMenu(null)
    }
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenu(null)
    }
    const scroll = () =>
      setCatalog((document.querySelector('#catalog')?.getBoundingClientRect().top ?? Infinity) < 160)
    scroll()
    document.addEventListener('pointerdown', dismiss)
    document.addEventListener('keydown', key)
    window.addEventListener('scroll', scroll, { passive: true })
    return () => {
      document.removeEventListener('pointerdown', dismiss)
      document.removeEventListener('keydown', key)
      window.removeEventListener('scroll', scroll)
    }
  }, [route])
  const active =
    page === 'home' || page === 'catalog'
      ? scrollCatalog
        ? 'catalog'
        : 'home'
      : page === 'setup'
        ? 'guide'
        : page === 'about'
          ? 'about'
          : 'catalog'
  return (
    <header className="topbar" ref={bar}>
      <div className="wrap bar-inner">
        <Mark lang={lang} />
        <nav aria-label={t.menu} className={menu === 'navigation' ? 'open' : ''}>
          {(['home', 'catalog', 'guide', 'about'] as const).map((id) => (
            <a
              key={id}
              aria-current={id === active ? 'page' : undefined}
              href={href(lang, id === 'guide' ? 'setup' : id)}
              onClick={() => setMenu(null)}
            >
              {t[id]}
            </a>
          ))}
        </nav>
        <div className="tools">
          <button
            className="search-toggle"
            aria-label={t.search}
            onClick={() => {
              setMenu(null)
              onSearch()
            }}
          >
            <Search size={17} />
            <span>{t.search}</span>
            <kbd dir="ltr">{/Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl'} K</kbd>
          </button>
          <div className="locale">
            <button
              className="choose-lang"
              aria-label={t.language}
              aria-expanded={menu === 'languages'}
              onClick={toggleLanguages}
            >
              <Globe2 size={19} />
              <span>{languages[lang]}</span>
              <ChevronDown size={14} />
            </button>
            {menu === 'languages' && (
              <div className="drop" dir="ltr">
                {(Object.keys(languages) as Lang[]).map((code) => (
                  <a
                    key={code}
                    lang={code}
                    href={href(code, page, switchSection)}
                    aria-current={code === lang ? 'true' : undefined}
                    onClick={() => {
                      localStorage.setItem('happy-lang', code)
                      setMenu(null)
                    }}
                  >
                    {languages[code]}
                    {code === lang && <Check size={16} />}
                  </a>
                ))}
              </div>
            )}
          </div>
          <ThemeToggle lang={lang} />
          <a href={github} target="_blank" rel="noopener" className="github" aria-label="GitHub">
            <GitHubIcon />
          </a>
          <button
            className="mobile-toggle"
            aria-expanded={menu === 'navigation'}
            aria-label={t.menu}
            onClick={() => setMenu(menu === 'navigation' ? null : 'navigation')}
          >
            {menu === 'navigation' ? <X /> : <Menu />}
          </button>
        </div>
      </div>
    </header>
  )
}

function Home({ lang }: { lang: Lang }) {
  const t = locales[lang]
  const [filter, setFilter] = useState('all')
  const last = localStorage.getItem('happy-last') ?? ''
  const resume = isPage(last) && chapters.includes(last)
  return (
    <main>
      <section className="hero">
        <div className="wrap hero-inner">
          <div className="intro">
            <div className="kicker">
              <i />
              {t.tag}
            </div>
            <h1 dir="ltr">Happy-LLM</h1>
            <h2>{t.title}</h2>
            <p>{t.description}</p>
            <div className="actions">
              <a
                href={href(
                  lang,
                  resume ? last : 'chapter1',
                  resume ? localStorage.getItem('happy-position') || '' : '',
                )}
                className="primary"
              >
                {resume ? t.resume : t.start}
                <ArrowRight size={19} className="forward" />
              </a>
              <a href={pdf} className="secondary" title={t.pdfTitle}>
                <Download size={18} />
                {t.pdf}
              </a>
            </div>
          </div>
          <Surface />
        </div>
      </section>
      <a className="wrap latest-chapter" href={href(lang, latestChapter)}>
        <span className="latest-label">
          <NewBadge lang={lang} />
          {t.chapter.replace('{n}', String(chapters.indexOf(latestChapter) + 1))}
        </span>
        <div className="latest-copy">
          <strong>{t.titles[latestChapter]}</strong>
          <span>{t.latestTeaser}</span>
        </div>
        <span className="latest-action">
          {t.readLatest}
          <ArrowRight size={18} className="forward" />
        </span>
      </a>
      <section id="catalog" className="wrap catalog">
        <div className="catalog-head">
          <h2>{t.catalog}</h2>
          <div className="filters">
            {(['all', 'theory', 'practice'] as const).map((tab) => (
              <button key={tab} aria-pressed={tab === filter} onClick={() => setFilter(tab)}>
                {t[tab]}
              </button>
            ))}
          </div>
        </div>
        <div className="chapters" key={filter}>
          {chapters.map((id, i) => {
            if ((filter === 'theory' && i >= 4) || (filter === 'practice' && i < 4)) return null
            return (
              <a key={id} className="chapter-row" href={href(lang, id)}>
                <span className="ordinal" dir="ltr" aria-label={t.chapter.replace('{n}', String(i + 1))}>
                  {String(i + 1).padStart(2, '0')}
                </span>
                <h3>{t.titles[id]}</h3>
                <p>{t.summaries[i]}</p>
                <ArrowRight size={19} className="forward" />
              </a>
            )
          })}
        </div>
        <div className="more">
          {(['preface', 'setup', 'practice', 'alignment'] as const).map((key) => (
            <a key={key} href={href(lang, key)}>
              {t.titles[key]}
              <ArrowRight size={16} className="forward" />
            </a>
          ))}
        </div>
      </section>
    </main>
  )
}

function About({ lang }: { lang: Lang }) {
  const t = locales[lang]
  return (
    <main className="about wrap">
      <div className="kicker">
        <i />
        Datawhale
      </div>
      <h1>{t.about}</h1>
      <p>{t.aboutText}</p>
      <div className="actions">
        <a href={href(lang, 'preface')} className="primary">
          {t.titles.preface}
          <ArrowRight size={18} className="forward" />
        </a>
        <a href={github} className="secondary">
          <GitHubIcon /> GitHub
        </a>
      </div>
      <h2>{t.team}</h2>
      <div className="links">
        {[
          ['宋志学', 'Zhixue Song', 'https://github.com/KMnO4-zx'],
          ['邹雨衡', 'Yuheng Zou', 'https://github.com/logan-zou'],
          ['朱信忠', 'Xinzhong Zhu', 'https://xinzhongzhu.github.io/'],
        ].map(([zh, en, url]) => (
          <a key={url} href={url}>
            {lang === 'zh' ? zh : en} <ArrowUpRight size={16} />
          </a>
        ))}
      </div>
      <h2>{t.models}</h2>
      <div className="links">
        {['base', 'sft'].map((s) => (
          <a key={s} href={'https://www.modelscope.cn/models/kmno4zx/happy-llm-215M-' + s}>
            Happy-LLM 215M {s.toUpperCase()} <Download size={16} />
          </a>
        ))}
      </div>
      <h2>{t.contribute}</h2>
      <p>
        {t.translation} {t.contributeText}
      </p>
      <div className="links">
        <a href={github + '/issues'}>
          GitHub Issues <ArrowUpRight size={16} />
        </a>
        <a href={github + '/graphs/contributors'}>
          Contributors <ArrowUpRight size={16} />
        </a>
      </div>
    </main>
  )
}

function App() {
  const [route, setRoute] = useState(currentRoute)
  const [search, setSearch] = useState(false)
  const { lang, page } = route
  const t = locales[lang]
  useEffect(() => {
    function navigate() {
      setRoute(currentRoute())
      setSearch(false)
    }
    function onClick(e: MouseEvent) {
      const a = (e.target as Element).closest('a')
      if (a && a.hash && a.href === location.href && !e.metaKey && !e.ctrlKey) navigate()
    }
    const shortcut = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setSearch(true)
      }
    }
    window.addEventListener('hashchange', navigate)
    window.addEventListener('keydown', shortcut)
    document.addEventListener('click', onClick)
    return () => {
      window.removeEventListener('hashchange', navigate)
      window.removeEventListener('keydown', shortcut)
      document.removeEventListener('click', onClick)
    }
  }, [])
  useLayoutEffect(() => {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : lang
    document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr'
    document.title = isPage(page) ? t.titles[page] + ' · Happy-LLM' : 'Happy-LLM · ' + t.title
    if (page === 'catalog') document.getElementById('catalog')?.scrollIntoView()
    else if (!isPage(page)) window.scrollTo(0, 0)
  }, [route])
  return (
    <>
      <Header route={route} onSearch={() => setSearch(true)} />
      {isPage(page) ? (
        <Reader key={lang} route={route} page={page} />
      ) : page === 'about' ? (
        <About lang={lang} />
      ) : (
        <Home lang={lang} />
      )}
      <footer>
        <div className="wrap">
          <Mark lang={lang} />
          <span>© Datawhale</span>
          <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">{t.license}</a>
          <a href={github}>
            {t.repo} <ArrowUpRight size={15} />
          </a>
        </div>
      </footer>
      {search && <SearchDialog lang={lang} close={() => setSearch(false)} />}
    </>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
