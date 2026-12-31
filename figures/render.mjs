// Preserve the original Node entry point while using the same TeX source for both outputs.
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
execFileSync('python3', [fileURLToPath(new URL('./render.py', import.meta.url))], { stdio: 'inherit' });
