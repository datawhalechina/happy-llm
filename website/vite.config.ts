import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  base: './',
  plugins: [react()],
  build: { assetsDir: 'site/assets', license: { fileName: 'site/licenses.md' } },
})
