# 导出 Happy-LLM 教程

在仓库根目录执行以下命令。需要 Node.js 22 或更新版本和中文字体（如思源黑体）。安装 Poppler 的 `pdftotext` 后，目录还会显示各章的页码。

```sh
cd tools/pdf
npm ci
npx playwright install chromium
npm run build -- Happy-LLM.pdf
```

如果已安装 Chrome，可以设置环境变量 `CHROME_PATH` 指向可执行文件，跳过 Chromium 安装。导出时从本地读取前言、学习与环境准备、第 1 至 8 章及插图。封面会注明导出日期和当前 Git 提交，发布前请确认章节修改已提交。

发布时请检查目录跳转、图表、公式和代码分页。上传带日期的 PDF 后，同步更新根目录的英文主版 `README.md`、五个语言版本（`README_zh.md`、`README_ja.md`、`README_ar.md`、`README_fr.md`、`README_de.md`）和 `docs/README.md` 中的下载链接。
