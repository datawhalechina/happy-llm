// Exercise the production bundle at a project subpath like GitHub Pages.
import { chromium } from 'playwright'
import { preview } from 'vite'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const server = await preview({ base: '/happy-llm/', preview: { host: '127.0.0.1', port: 4187 } })
const root = server.resolvedUrls.local[0]
const failures = new Set()
const langs = ['zh', 'en', 'ja', 'ar', 'fr', 'de']
const pages = JSON.parse(readFileSync('src/pages.json', 'utf8'))
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH })
try {
  const page = await browser.newPage({ reducedMotion: 'reduce', colorScheme: 'light' })
  page.setDefaultTimeout(7000)
  page.on('response', (r) => {
    if (r.status() >= 400) failures.add(r.status() + ' ' + r.url())
  })
  page.on('pageerror', (e) => failures.add(e.message))
  page.on('console', (e) => {
    if (['error', 'warning'].includes(e.type())) failures.add(e.text())
  })
  const visit = async (hash, selector) => {
    await page.goto(root + hash)
    await page.locator(selector).first().waitFor({ state: 'attached' })
    const overflow = await page.evaluate(async () => {
      await document.fonts.ready
      const screen = document.documentElement.clientWidth
      if (document.documentElement.scrollWidth <= screen + 1) return ''
      return (
        [...document.querySelectorAll('.topbar *,.hero *,.latest-chapter,.chapter-row,.prose>*')]
          .filter((el) => {
            const rect = el.getBoundingClientRect()
            return rect.right > screen + 1 || rect.left < -1
          })
          .map((el) => el.tagName + '.' + el.className)
          .slice(0, 3)
          .join(',') || 'body'
      )
    })
    if (overflow) failures.add(hash + ' overflows at ' + page.viewportSize().width + 'px: ' + overflow)
  }
  const checkTheme = async (theme) => {
    await page.locator('html[data-theme="' + theme + '"]').waitFor()
    assert.equal(await page.locator('html').evaluate((el) => getComputedStyle(el).colorScheme), theme)
    const backgrounds = await page.evaluate(() =>
      Array.from(
        document.querySelectorAll('html, .topbar, .reader, .search-panel, .drop'),
        (el) => getComputedStyle(el).backgroundColor,
      ),
    )
    assert.equal(new Set(backgrounds).size, 1, 'Inconsistent theme backgrounds: ' + backgrounds.join(', '))
  }
  await visit('#/zh', '.hero')
  const surface = page.locator('.surface')
  const mesh = () => surface.locator('path').evaluateAll((paths) => paths.map((p) => p.getAttribute('d')))
  const still = await mesh()
  await surface.hover()
  await surface.click()
  await page.mouse.move(0, 0)
  assert.deepEqual(await mesh(), still, 'Reduced motion should keep the surface still')

  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await page.waitForFunction(
    (before) =>
      [...document.querySelectorAll('.surface path')].some((p, i) => p.getAttribute('d') !== before[i]),
    still,
  )
  const waitForEffect = (selector) =>
    page.waitForFunction((s) => {
      const effect = document.querySelector(s)
      return effect && Number(getComputedStyle(effect).opacity) > 0
    }, selector)
  await surface.hover()
  await waitForEffect('.surface .probe')
  await surface.click()
  await waitForEffect('.surface .ripple')
  await page.mouse.move(0, 0)
  await page.emulateMedia({ reducedMotion: 'reduce' })
  console.log('Surface motion, hover, click and reduced motion OK')

  await checkTheme('light')
  await page.emulateMedia({ colorScheme: 'dark' })
  await checkTheme('dark')
  await page.locator('.theme-toggle').click()
  await checkTheme('light')
  await page.reload()
  await page.locator('.hero').waitFor()
  await checkTheme('light')

  // Switching from a scrolled chapter must not blank the pane or move the sidebar.
  const slowChapter = '**/site/content/zh/chapter4.json'
  let held
  await page.route(
    slowChapter,
    (route) => {
      held = route
    },
    { times: 1 },
  )
  const requested = page.waitForRequest(slowChapter)
  await visit('#/zh/chapter1', 'article[data-page="chapter1"] .prose')
  const sidebar = await page.locator('.book-nav').elementHandle()
  await page.evaluate(() => window.scrollTo(0, 1200))
  const sidebarTop = (await sidebar.boundingBox()).y
  await page.locator('.book-nav a[href="#/zh/chapter4"]').click()
  await requested
  await page.evaluate(
    () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
  )
  assert(await sidebar.evaluate((el) => el.isConnected), 'Chapter navigation was remounted')
  assert.equal((await sidebar.boundingBox()).y, sidebarTop)
  assert.equal(await page.evaluate(() => window.scrollY), 1200)
  assert(await page.locator('article[data-page="chapter1"] .prose').isVisible(), 'Reading pane went blank')
  await page.locator('.book-nav a[href="#/zh/chapter3"]').click()
  const lastChapter = page.locator('article[data-page="chapter3"] .prose')
  await lastChapter.waitFor()
  const text = await lastChapter.textContent()
  await held.fulfill({ path: 'dist/site/content/zh/chapter4.json', contentType: 'application/json' })
  await page.waitForLoadState('networkidle')
  assert(await sidebar.evaluate((el) => el.isConnected), 'Chapter navigation was remounted')
  assert.equal((await sidebar.boundingBox()).y, sidebarTop)
  assert.equal(await page.evaluate(() => window.scrollY), 0)
  assert((await lastChapter.textContent()) === text, 'Late response replaced the selected chapter')
  console.log('Stable chapter navigation and rapid chapter changes OK')

  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 900 })
    for (const lang of langs) {
      await visit('#/' + lang, '.hero')
      assert.equal(await page.locator('html').getAttribute('dir'), lang === 'ar' ? 'rtl' : 'ltr')
      await page.locator('.theme-toggle').click()
      const theme = await page.evaluate(() => localStorage.getItem('happy-reader'))
      await checkTheme(theme)
      await page.locator('.choose-lang').click()
      await checkTheme(theme)
      await page.keyboard.press('Escape')
      const latestHref = `#/${lang}/chapter8`
      const featured = page.locator('a.latest-chapter')
      assert(await featured.isVisible())
      assert.equal(await featured.getAttribute('href'), latestHref)
      assert.equal(await page.locator('.chapter-row').count(), 8)
      assert.equal(await page.locator('.chapter-row').last().getAttribute('href'), latestHref)
      await page.locator('.filters button').last().click()
      assert.equal(await page.locator('.chapter-row').count(), 4)
      if (await page.locator('.mobile-toggle').isVisible()) await page.locator('.mobile-toggle').click()
      await page.locator('.topbar nav a[href$="/about"]').click()
      await page.waitForURL('**/#/' + lang + '/about')
      await visit('#/' + lang + '/about', '.about')
      await checkTheme(theme)
      const titles = JSON.parse(readFileSync('src/locales/' + lang + '.json', 'utf8')).titles
      for (const id of Object.keys(pages)) {
        await visit('#/' + lang + '/' + id, `html[lang|="${lang}"] article[data-page="${id}"] .prose`)
        await checkTheme(theme)
        assert.equal(await page.locator('article h1').first().innerText(), titles[id])
        if (id === 'chapter1') {
          const menu = page.locator('.reader-mobile button').first()
          const mobile = await menu.isVisible()
          if (mobile) await menu.click()
          assert.equal(await page.locator('.book-nav .new-badge').count(), 1)
          const badge = page.locator(`.book-nav a[href="${latestHref}"] .new-badge`)
          assert(await badge.isVisible())
          assert.match(await badge.textContent(), /💡\s*NEW/)
          if (mobile) await menu.click()
        }
        await page.evaluate(async () => {
          const images = Array.from(document.querySelectorAll('.prose img'))
          await Promise.all(
            images.map((img) => {
              img.loading = 'eager'
              return img.decode()
            }),
          )
        })
      }
      console.log(width, lang, 'home, about, 12 reading pages')
    }
  }
  await page.setViewportSize({ width: 1280, height: 850 })
  await visit('#/zh', '.hero')
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  // Capture starts, including short animations that end before a Playwright assertion.
  const chapterMotion = await page.evaluateHandle(() => {
    const animate = Element.prototype.animate
    const entries = []
    Element.prototype.animate = function (...args) {
      const animation = animate.apply(this, args)
      if (animation.id === 'chapter-enter') entries.push([this.localName, this.dataset.page])
      return animation
    }
    return { entries, restore: () => (Element.prototype.animate = animate) }
  })
  await visit('#/zh/chapter1', 'article[data-page="chapter1"] .prose #s12')
  const section = '#/zh/chapter1?id=s12'
  // Observe a frame well away from both endpoints, even on a fast browser.
  await Promise.all([
    page.waitForFunction(
      () => scrollY > innerHeight && document.getElementById('s12').getBoundingClientRect().top > innerHeight,
    ),
    page.locator(`.toc a[href="${section}"]`).click(),
  ])
  await page.waitForURL(root + section)
  await page.waitForFunction(() => {
    const heading = document.getElementById('s12')
    const bar = document.querySelector('.topbar').getBoundingClientRect()
    const gap = heading.getBoundingClientRect().top - bar.bottom
    return Math.abs(gap - parseFloat(getComputedStyle(heading).scrollMarginTop)) < 2
  })
  assert.equal(await page.locator('.toc a.current').getAttribute('href'), section)
  assert.deepEqual(await chapterMotion.evaluate((log) => log.entries), [], 'Initial load or TOC animated')
  const switchChapter = async (id) => {
    await page.locator(`.book-nav a[href="#/zh/${id}"]`).click()
    await page.locator(`article[data-page="${id}"] .prose`).waitFor()
  }
  await switchChapter('chapter3')
  await switchChapter('chapter1') // Cached return
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await switchChapter('chapter3')
  assert.deepEqual(await chapterMotion.evaluate((log) => log.entries), [
    ['article', 'chapter3'],
    ['article', 'chapter1'],
  ])
  await chapterMotion.evaluate((log) => log.restore())
  await chapterMotion.dispose()
  console.log('Chapter transitions, reduced motion, smooth section scrolling and active link OK')

  await visit(
    '#/./chapter2/第二章%20Transformer架构?id=_21-注意力机制',
    'article[data-page="chapter2"] .prose',
  )
  await page.locator('.toc a').nth(4).click()
  await page.waitForURL(/id=s\d+/)
  const id = new URLSearchParams(page.url().split('?')[1]).get('id')
  await page.locator('.choose-lang').click()
  await page.locator('.drop [lang="ar"]').click()
  await page.waitForURL('**/#/ar/chapter2?id=' + id)
  await page.locator('html[lang="ar"] article[data-page="chapter2"] .prose').waitFor()
  await checkTheme('light')
  await page.locator('.theme-toggle').click()
  await checkTheme('dark')
  await page.reload()
  await page.locator('.prose').waitFor()
  await checkTheme('dark')
  await page.locator('.prose img').first().click()
  await page.locator('.zoom[open]').waitFor()
  await page.keyboard.press('Escape')
  await page.keyboard.press('Control+k')
  await page.locator('dialog input').fill('ReTool')
  await checkTheme('dark')
  await page.locator('dialog a[href*="chapter8"]').first().waitFor()
  await page.keyboard.press('Enter')
  await page.waitForURL(/chapter8/)
  await page.locator('article[data-page="chapter8"] .prose').waitFor()
  console.log('Legacy URL, section links, languages, theme, zoom, search OK')
  assert.deepEqual([...failures], [])
} finally {
  await browser.close()
  await server.close()
}
