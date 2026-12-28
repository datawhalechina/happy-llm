// Stage the static bundle locally for the existing main:/docs publishing source.
// The original chapter directories, figures and PDF tooling stay untouched.
import { cpSync, rmSync } from 'node:fs'
rmSync('../docs/site/assets', { recursive: true, force: true })
cpSync('dist/site', '../docs/site', { recursive: true })
cpSync('dist/index.html', '../docs/index.html')
