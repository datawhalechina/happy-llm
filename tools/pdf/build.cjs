const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');
const katex = require('katex');
const md = require('markdown-it')({ html: true });
const root = path.resolve(process.argv[3] || path.join(__dirname, '../..'));
const out = path.resolve(process.argv[2] || 'Happy-LLM.pdf');
const date = new Date().toISOString().slice(0, 10);
const revision = spawnSync('git', ['rev-parse', '--short=12', 'HEAD'], {cwd: root, encoding:'utf8'});
const version = revision.status === 0 ? revision.stdout.trim() : '';
const docs = path.join(root, 'docs');
const base = 'https://github.com/datawhalechina/happy-llm/blob/main/docs/';
const chapters = ['前言.md', '学习与环境准备.md'];
for (let i = 1; i <= 8; i++) {
  const dir = 'chapter' + i;
  const files = fs.readdirSync(path.join(docs, dir)).filter(f => /^第.*章.*\.md$/.test(f));
  if (files.length !== 1) throw Error('Expected one chapter in ' + dir);
  chapters.push(dir + '/' + files[0]);
}

const read = f => fs.readFileSync(f, 'utf8');
const uri = (f, mime) => 'data:' + mime + ';base64,' + fs.readFileSync(f, 'base64');
function image(ref) {
  const file = path.resolve(docs, decodeURIComponent(ref));
  if (!file.startsWith(docs + path.sep)) throw Error('Image outside docs: ' + ref);
  const mime = {'.jpg':'jpeg', '.jpeg':'jpeg', '.png':'png', '.webp':'webp', '.svg':'svg+xml'};
  return uri(file, 'image/' + mime[path.extname(file).toLowerCase()]);
}
const katexCSS = require.resolve('katex/dist/katex.min.css');
const fonts = read(katexCSS).replace(/url\(([^)]+)\)/g, (_, ref) => {
  const font = path.resolve(path.dirname(katexCSS), ref.replace(/["']/g, ''));
  return ref.includes('woff2') ? 'url(' + uri(font, 'font/woff2') + ')' : 'url(data:,)';
});

// Parse math only where Markdown allows inline text, never inside code fences.
let equation = 0, formulae = 0;
md.inline.ruler.before('escape', 'math', (state, silent) => {
  const {src, pos} = state;
  if (src[pos] !== '$') return false;
  const display = src[pos + 1] === '$';
  const delimiter = display ? '$$' : '$';
  const start = pos + delimiter.length;
  const end = src.indexOf(delimiter, start);
  if (end <= start || end >= state.posMax) return false;
  let tex = src.slice(start, end).trim();
  if (!display && tex.includes('\n')) return false;
  if (!silent) {
    if (tex.startsWith('\\begin{equation}')) {
      tex = tex.replace(/\\(?:begin|end)\{equation\}/g, '') + '\\tag{' + (++equation) + '}';
    }
    state.push('html_inline', '', 0).content = katex.renderToString(tex, {
      displayMode: display, output: 'html', strict: 'ignore', trust: false,
    });
    formulae++;
  }
  state.pos = end + delimiter.length;
  return true;
});
const titles = [];
const body = chapters.map((file, index) => {
  const source = read(path.join(docs, file)).replace(/^# 大模型应用/m, '# 第七章 大模型应用');
  titles.push(source.match(/^# (.+)/m)[1]);
  const html = md.render(source)
    .replace(/<img\b[^>]*?src="([^"]+)"/gi, (tag, src) => {
      const remote = 'https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/';
      const ref = src.startsWith(remote) ? src.slice(remote.length) : path.join(path.dirname(file), src);
      return tag.replace(src, image(ref));
    }).replace(/href="(?!https?:|mailto:|#)([^"]+)"/g, (_, ref) => 'href="' + new URL(ref, base + file).href + '"');
  return '<article id="c' + index + '">' + html + '</article>';
}).join('\n');

// The central 84x84 of the QR asset contains the Datawhale logo.
const logo = `<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" viewBox="167 167 84 84">
  <image width="419" height="419" href="${image('images/datawhale.png')}" opacity=".28"/>
</svg>`;
const stamp = 'data:image/svg+xml;base64,' + Buffer.from(logo).toString('base64');
const css = `
@page {
  size: A4; margin: 19mm 18mm 19mm;
  @top-left {content:"DATAWHALE     /     HAPPY-LLM";color:#53708b;font:600 8pt Arial;letter-spacing:1.2px}
  @bottom-left {content:" ";width:10mm;background:center/9mm no-repeat url(${stamp})}
  @bottom-right {content:counter(page);color:#305675;font:600 9pt Arial}
}
@page:first { @bottom-left {content:none} @top-left {content:none} @bottom-right {content:none} }
* {box-sizing:border-box}
body {margin:0;color:#18314a;font:10pt/1.72 "PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;
  overflow-wrap:anywhere;print-color-adjust:exact}
article, nav {break-before:page}
h1,h2,h3,h4,h5,h6 {break-after:avoid;line-height:1.4;color:#102e50;margin:1.25em 0 .45em}
h1 {font-size:22pt;margin:0 0 6mm;border-bottom:1.5pt solid #16a0a2;padding-bottom:3mm}
h2 {font-size:16pt;color:#076e81}
h3 {font-size:13pt}
h4,h5,h6 {font-size:11pt}
p,ol,ul {margin:.7em 0;widows:2;orphans:2}
ol,ul {padding-left:1.6em}
a {color:#09638f;text-decoration:none}
blockquote {margin:3mm 0;background:#eff8fa;border-left:2pt solid #2a9eaa;padding:1mm 4mm}
table {border-collapse:collapse;width:100%;font-size:8.4pt;line-height:1.5}
th,td {text-align:left;border:1px solid #c7d7df;padding:1.2mm}
th {background:#e3f1f5}
tr,article div[align],article figure,.katex-display {break-inside:avoid}
img {max-width:100%;max-height:137mm;object-fit:contain}
div[align] {margin:3mm auto;text-align:center}
div[align] p {font-size:9pt;color:#3c647d;margin:0}
code {font:9pt/1.5 Menlo,Consolas,monospace;color:#155c78}
pre {margin:3mm 0;padding:2.5mm 3mm;background:#f2f6f9;border-left:2px solid #a5becf;
     white-space:pre-wrap;tab-size:4;line-height:1.4;box-decoration-break:clone}
pre code {font-size:8.2pt;color:#182f44}
.katex {font-size:1.1em}
.katex-display {max-width:100%}
.brand {background:center/480% no-repeat url(${image('images/datawhale.png')});border-radius:19%}
header {padding-top:15mm}
header h1 {font-size:29pt;margin:15mm 0 5mm}
header img {width:100%;margin-top:22mm}
header .brand {display:inline-block;vertical-align:middle;width:13mm;height:13mm;margin-right:3mm}
header b {font:700 16pt Arial;letter-spacing:1px}
header a {font-size:11pt}
header p {color:#53708b;font-size:10pt}
header p a {font-size:inherit}
nav a {display:flex;align-items:center;border-bottom:1px solid #d6e1e7;color:#173550;padding:6mm 0;font-size:13pt}
nav b {margin-left:auto;color:#205573;font:600 11pt Arial}
nav span {font:600 11pt Arial;color:#087f8e;min-width:16mm}
`;
const html = `<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; font-src data:">
<title>Happy-LLM · 从零开始构建大模型</title><style>${fonts}\n${css}</style>
<body>
<header><b><span class="brand"></span>Datawhale</b><img src="${image('images/head.jpg')}">
<h1>从零开始构建大模型</h1><a href="https://github.com/datawhalechina/happy-llm">github.com/datawhalechina/happy-llm</a>
<p>${date}${version ? ' · <a href="https://github.com/datawhalechina/happy-llm/tree/' + version + '">' + version + '</a>' : ''}
 · <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a></p></header>
<nav><h1>目录</h1>${titles.map((t,i)=>'<a href="#c'+i+'"><span>'+ (i<2?'·':String(i-1).padStart(2,'0'))+'</span>'+md.utils.escapeHtml(t)+'</a>').join('')}</nav>
${body}</body></html>`;

(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROME_PATH});
  try {
    const page = await browser.newPage({viewport:{width:657,height:980}});
    await page.route('**/*', route => route.abort());
    await page.emulateMedia({media:'print'});
    await page.setContent(html);
    const stats = await page.evaluate(async () => {
      await document.fonts.ready;
      await Promise.all([...document.images].map(im => im.decode()));
      for (const el of document.querySelectorAll('.katex-display,table')) {
        if (el.scrollWidth > el.clientWidth + 1) el.style.zoom = el.clientWidth / el.scrollWidth * .96;
      }
      return {images:document.images.length, chapters:document.querySelectorAll('article').length,
        overflow:[...document.querySelectorAll('article p,pre,td,table,.katex-display')]
          .filter(el=>el.scrollWidth > el.clientWidth + 2).map(el=>el.textContent.slice(0,50))};
    });
    console.log({...stats, formulae});
    if (stats.overflow.length) throw Error("Check the overflowing elements before publishing");
    fs.mkdirSync(path.dirname(out),{recursive:true});
    const print = () => page.pdf({path:out,format:'A4',preferCSSPageSize:true,printBackground:true,outline:true});
    await print();
    // Page numbers for the printed contents, if Poppler is installed.
    const text = spawnSync('pdftotext', ['-layout', out, '-'], {encoding:'utf8', maxBuffer:16e6});
    if (text.status === 0) {
      const key = s => s.replace(/\s/g,'');
      const starts = text.stdout.split('\f').map(p => key(p.split('\n').filter(s => s.trim())[1] || ''));
      const pages = titles.map(title => starts.indexOf(key(title), 2) + 1);
      if (pages.every(n => n > 0)) {
        await page.evaluate(nums => document.querySelectorAll('nav a').forEach((link,i) => {
          link.appendChild(document.createElement('b')).textContent = nums[i];
        }), pages);
        await print();
      }
    }
  } finally {await browser.close();}
})();
