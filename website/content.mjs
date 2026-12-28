// Convert the shared book and its translations to static reader pages.
import { cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { render } from './render.mjs'

const read = (path) => readFileSync(path, 'utf8')
const pages = JSON.parse(read('src/pages.json'))
const check = process.argv.includes('--check')
const dest = 'public/site/content'
const errors = []
const expected = new Map()
function save(path, data) {
  if (!check) writeFileSync(dest + '/' + path + '.json', JSON.stringify(data))
}

// Long executable examples are deliberately shared with the Chinese source.
function insertCode(text, source, id) {
  if (['setup', 'preface', 'practice', 'chapter1'].includes(id)) return text
  const fences = source.match(/^```[^\n]*\n[\s\S]*?^```[ \t]*$/gm) || []
  let count = 0
  text = text.replace(/^<!-- code:(\d+) -->[ \t]*$/gm, (_, number) => {
    if (Number(number) !== ++count || !fences[count - 1]) throw Error('Unexpected code block ' + number)
    return fences[count - 1]
  })
  if (count !== fences.length) throw Error('Expected ' + fences.length + ' code blocks, found ' + count)
  return text
}

for (const lang of ['zh', 'en', 'ja', 'ar', 'fr', 'de']) {
  const index = []
  if (!check) mkdirSync(dest + '/' + lang, { recursive: true })
  for (const [id, file] of Object.entries(pages)) {
    try {
      const source = read('../docs/' + file)
      const markdown =
        lang === 'zh' ? source : insertCode(read('content/' + lang + '/' + id + '.md'), source, id)
      if (!markdown.trim() || markdown.includes('<!-- code:'))
        throw Error('Missing translation or unresolved example')
      const { html, toc, sections } = render(markdown, { file, lang, pages })
      // Section addresses must remain stable when the reader switches languages.
      const shape = JSON.stringify({
        levels: html.match(/<h[2-6] /g),
        images: html.match(/<img [^>]*?src="[^"]+"/g),
        code: html.match(/<pre data-lang="(?:python|bash|json)"/g),
        displays: html.match(/class="katex-display"/g),
      })
      if (lang === 'zh') expected.set(id, shape)
      else if (shape !== expected.get(id))
        throw Error(
          'Heading structure, illustrations, executable examples or equations differ from the original',
        )
      for (const [, src] of html.matchAll(/<img [^>]*src="([^"]+)"/g)) {
        if (!existsSync('../docs/' + decodeURIComponent(src))) throw Error('Missing image ' + src)
      }
      save(lang + '/' + id, { html, toc })
      index.push(...sections.map((section) => ({ ...section, page: id })))
    } catch (e) {
      errors.push(lang + '/' + id + ' — ' + e.message)
    }
  }
  save(lang + '/search', index)
  console.log(lang, index.length, 'searchable sections')
}
if (errors.length) {
  console.error(errors.join('\n'))
  process.exit(1)
}
if (!check) cpSync('../docs/images', 'public/images', { recursive: true })
