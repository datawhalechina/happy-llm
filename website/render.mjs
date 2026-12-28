import { readFileSync } from 'node:fs'
import { load } from 'cheerio'
import hljs from 'highlight.js/lib/core'
import bash from 'highlight.js/lib/languages/bash'
import json from 'highlight.js/lib/languages/json'
import python from 'highlight.js/lib/languages/python'
import { imageSize } from 'image-size'
import katex from 'katex'
import MarkdownIt from 'markdown-it'

for (const [name, language] of Object.entries({ bash, json, python })) {
  hljs.registerLanguage(name, language)
}

const md = new MarkdownIt({ html: true, linkify: true })
const escape = md.utils.escapeHtml
const repo = 'https://github.com/datawhalechina/happy-llm'
const blobDocs = repo + '/blob/main/docs/'
const rawDocs = 'https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/'
const dimensions = new Map()

// Resolve links from the original chapter location even when the translation
// lives elsewhere. The reader and its images can be hosted on any subpath.
function resolveLink(href, { file, lang, pages }) {
  for (const prefix of [rawDocs, blobDocs]) {
    if (href.startsWith(prefix)) href = '/' + href.slice(prefix.length)
  }
  const url = new URL(href, 'https://reader.invalid/' + file)
  if (url.origin !== 'https://reader.invalid') {
    return ['https:', 'http:', 'mailto:'].includes(url.protocol) ? url.href : ''
  }
  const path = decodeURIComponent(url.pathname.slice(1))
  if (path.startsWith('images/')) return '.' + url.pathname
  const id = Object.keys(pages).find((key) => pages[key] === path)
  if (id) return '#/' + lang + '/' + id + (url.hash ? '?id=' + url.hash.slice(1) : '')
  const kind = /\.[\w-]+$/.test(path) ? 'blob' : 'tree'
  return repo + '/' + kind + '/main/docs' + url.pathname + url.search + url.hash
}

md.renderer.rules.link_open = (tokens, i, options, env, renderer) => {
  const token = tokens[i]
  token.attrSet('href', resolveLink(token.attrGet('href'), env))
  return renderer.renderToken(tokens, i, options)
}

function image(src, alt, width, env) {
  const path = resolveLink(src, env)
  if (!path.startsWith('./images/')) throw Error('Unexpected image in ' + env.file + ': ' + src)
  // Reserve space before lazy images load to keep deep links aligned.
  if (!dimensions.has(path)) {
    dimensions.set(path, imageSize(readFileSync(new URL('../docs/' + path, import.meta.url))))
  }
  const size = dimensions.get(path)
  const displayWidth = /^\d+%?$/.test(width) ? width : size.width
  return `<img loading="lazy" decoding="async" src="${escape(path)}" alt="${escape(alt)}" width="${displayWidth}" style="aspect-ratio:auto ${size.width}/${size.height}">`
}

md.renderer.rules.image = (tokens, i, options, env) =>
  image(tokens[i].attrGet('src'), tokens[i].content, null, env)

// Chapters use raw HTML for centered diagrams. Rebuild only these elements
// and their plain-text captions. Never pass author-supplied HTML through.
function renderHtml(tokens, i, options, env) {
  const html = tokens[i].content
  if (/^<br\s*\/?>$/i.test(html)) return '<br>'
  if (!/<img\b/i.test(html)) return escape(html)
  const $ = load(html, null, false)
  const caption = $('p, figcaption').first().text().trim()
  const images = $('img')
    .toArray()
    .map((el) => {
      const { src, alt, width } = el.attribs
      const description = !alt || alt === 'alt text' || alt === '图片描述' ? caption : alt
      return image(src || '', description, width, env)
    })
    .join('')
  return '<div align="center">' + images + (caption ? '<p>' + escape(caption) + '</p>' : '') + '</div>\n'
}
md.renderer.rules.html_block = md.renderer.rules.html_inline = renderHtml

function codeBlock(tokens, i) {
  const { content, info } = tokens[i]
  const lang = info.trim().split(/\s+/)[0] || 'text'
  const code = hljs.getLanguage(lang) ? hljs.highlight(content, { language: lang }).value : escape(content)
  return '<pre data-lang="' + escape(lang) + '" dir="ltr"><code class="hljs">' + code + '</code></pre>\n'
}
md.renderer.rules.fence = md.renderer.rules.code_block = codeBlock

// As in the PDF build, parse math within the Markdown inline parser so that
// dollar signs inside code or escaped in prose are never interpreted as TeX.
md.inline.ruler.before('escape', 'math', (state, silent) => {
  const { src, pos } = state
  if (src[pos] !== '$') return false
  const delimiter = src[pos + 1] === '$' ? '$$' : '$'
  const start = pos + delimiter.length
  const end = src.indexOf(delimiter, start)
  if (end <= start || end >= state.posMax) return false
  const tex = src.slice(start, end).trim()
  if (delimiter === '$' && tex.includes('\n')) return false
  if (!silent) {
    const token = state.push('math', '', 0)
    token.content = tex
    token.markup = delimiter
  }
  state.pos = end + delimiter.length
  return true
})

md.renderer.rules.math = (tokens, i, options, env) => {
  let tex = tokens[i].content
  if (tex.startsWith('\\begin{equation}')) {
    tex = tex.replace(/\\(?:begin|end)\{equation\}/g, '') + '\\tag{' + ++env.equation + '}'
  }
  return katex.renderToString(tex, {
    displayMode: tokens[i].markup === '$$',
    output: 'htmlAndMathml',
    strict: 'ignore',
    trust: false,
  })
}

// Keep legacy heading links working independently of the reader's section IDs.
function slug(text) {
  return text
    .replace(/[A-Z]/g, (c) => c.toLowerCase())
    .replace(/[\u2000-\u206f\u2e00-\u2e7f\\'!"#$%&()*+,./:;<=>?@[\]^`{|}~]/gu, '')
    .replace(/[\s-]+/g, '-')
    .replace(/^(\d)/, '_$1')
}

function plain(token) {
  return token.children
    .filter((t) => ['text', 'code_inline', 'softbreak'].includes(t.type))
    .map((t) => (t.type === 'softbreak' ? ' ' : t.content))
    .join('')
    .replace(/\s+/g, ' ')
    .trim()
}

export function render(markdown, { file, lang, pages }) {
  const env = { file, lang, pages, equation: 0 }
  const tokens = md.parse(markdown, env)
  const toc = []
  const sections = [{ id: '', title: '', text: '' }]
  const slugs = new Map()
  let heading = 0

  if (tokens[0]?.type === 'heading_open' && tokens[0].tag === 'h1') {
    sections[0].title = plain(tokens[1])
    tokens.splice(0, 3)
  }

  for (const [i, token] of tokens.entries()) {
    if (token.type === 'heading_open') {
      const text = plain(tokens[i + 1])
      const level = Number(token.tag[1])
      const id = 's' + ++heading
      const key = slug(text)
      const count = slugs.get(key) || 0
      slugs.set(key, count + 1)
      token.attrSet('id', id)
      token.attrSet('data-slug', key + (count ? '-' + count : ''))
      if (level === 2 || level === 3) {
        toc.push({ id, level, text })
        sections.push({ id, title: text, text: '' })
      }
    } else if (token.type === 'inline') {
      const text = plain(token)
      const current = sections.at(-1)
      if (text && text !== current.title) current.text += (current.text ? ' ' : '') + text
    }
  }
  return { html: md.renderer.render(tokens, md.options, env), toc, sections }
}
