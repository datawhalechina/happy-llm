# Happy-LLM 阅读站

站点基于 React、TypeScript 和 Vite，中文正文来自 `../docs`，其余五种语言的译稿位于 `content/{en,ja,ar,fr,de}`。每种语言都包含前言、环境准备、八章正文和两篇第六章补充材料。插图和示例代码共用中文版，PDF 下载也指向中文版。

## 本地预览

使用 Node.js 22.12+ 或 24，在本目录执行以下命令。

```sh
npm ci
npm run dev -- --host 127.0.0.1 --port 5217
```

访问 [中文首页](http://127.0.0.1:5217/#/zh)。地址中的语言可以换为 `en`、`ja`、`ar`、`fr` 或 `de`。切换语言时会保留所在章节。全站默认使用系统外观。通过顶栏的月亮或太阳图标切换白天和黑夜模式后，浏览器会在本地保存选择。阅读进度、界面语言和字号也会保存在本地。搜索快捷键为 ⌘K 或 Ctrl+K。

## 内容更新

- `src/pages.json` 将页面 ID 映射到中文文件。译文按页面 ID 命名，链接和图片按对应中文文件的位置解析。正文使用 Markdown，目录来自二、三级标题。
- 翻译章节中的 `<!-- code:1 -->` 表示中文原稿的第一个围栏代码块，后续编号依次递增。新增或删减原文代码块时，同步更新译文中的标记。第一章的分词等语言示例以及环境准备中的命令直接保留在对应译稿中。
- 六种语言的导航、章节简介和界面提示位于 `src/locales`。阿拉伯语使用从右向左的布局，公式和代码保持从左向右。
- 修改 Markdown 后运行 `node content.mjs` 或重启开发服务。只检查标题、插图、代码块和独立公式结构时可以运行 `npm run check`。结构检查不能替代译文审校。

## 构建与验证

```sh
npm run build
npm run preview
```

完整静态站在 `dist/`。运行 `npm run verify` 会用 Playwright 在 `/happy-llm/` 子路径检查桌面端与移动端的六种语言、旧链接和常用交互。可先用 `npx playwright install chromium` 安装浏览器，也可指定本地 Chrome，例如在 macOS 上执行以下命令。

```sh
CHROME_PATH='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' npm run verify
```

## 准备 GitHub Pages 文件

该仓库的 Pages 来源为 `main` 分支的 `/docs`。在本目录运行 `npm run pages` 会重新构建，然后把入口和静态资源写入工作区的 `../docs/index.html` 和 `../docs/site/`。这一步只写本地文件。发布时需同时包含入口及其资源，保留现有 `docs/images`、`docs/.nojekyll` 和中文章节目录。页面使用相对资源地址和哈希路由，旧的中文章节网址会继续打开对应页面。
