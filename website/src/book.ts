import zh from './locales/zh.json'
import en from './locales/en.json'
import ja from './locales/ja.json'
import ar from './locales/ar.json'
import fr from './locales/fr.json'
import de from './locales/de.json'
import paths from './pages.json'

export const languages = {
  zh: '简体中文',
  en: 'English',
  ja: '日本語',
  ar: 'العربية',
  fr: 'Français',
  de: 'Deutsch',
}
export type Lang = keyof typeof languages
export type Page = keyof typeof paths
export const ids = Object.keys(paths) as Page[]
export const chapters = ids.filter((id) => id.startsWith('chapter'))
export const latestChapter: Page = 'chapter8'
export type Route = { lang: Lang; page: Page | 'home' | 'catalog' | 'about'; section: string }
export const isPage = (value: string): value is Page => Object.hasOwn(paths, value)
export const locales: Record<Lang, typeof zh> = { zh, en, ja, ar, fr, de }
export const github = 'https://github.com/datawhalechina/happy-llm'
export const pdf = github + '/releases/download/v1.0.2/Happy-LLM-20261215.pdf'

export function href(lang: Lang, page: Route['page'] = 'home', section = '') {
  return (
    '#/' + lang + (page === 'home' ? '' : '/' + page) + (section ? '?id=' + encodeURIComponent(section) : '')
  )
}

export function currentRoute(): Route {
  const [raw, query] = location.hash.slice(1).split('?')
  const section = new URLSearchParams(query).get('id') ?? ''
  let path = raw
    .replace(/^\/?(?:\.\/)?/, '')
    .replace(/\/$/, '')
    .replace(/\.md$/, '')
  try {
    path = decodeURIComponent(path)
  } catch {
    path = ''
  }
  const [code, page = 'home'] = path.split('/')
  if (Object.hasOwn(languages, code)) {
    return {
      lang: code as Lang,
      page: isPage(page) || page === 'catalog' || page === 'about' ? page : 'home',
      section,
    }
  }
  // Keep the original Chinese URLs working, including #/./chapter… and ?id= anchors.
  const oldPage = ids.find((id) => paths[id] === path + '.md')
  const saved = localStorage.getItem('happy-lang') || ''
  const lang = !path && Object.hasOwn(languages, saved) ? (saved as Lang) : 'zh'
  return { lang, page: oldPage ?? 'home', section }
}

export type Toc = { id: string; text: string; level: number }
export type BookPage = { html: string; toc: Toc[] }
export type Hit = { page: Page; id: string; title: string; text: string }
