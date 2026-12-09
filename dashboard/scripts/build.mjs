/* global process, console */
// Builds the dashboard page into dist/: TypeScript compiled for the browser, plus the
// static files from public/. The API serves dist/ (strategy/ares/api/server.py, static_dir).

import { execFileSync } from 'node:child_process';
import { cpSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';

const tsc = createRequire(import.meta.url).resolve('typescript/bin/tsc');
rmSync('dist', { recursive: true, force: true });
execFileSync(process.execPath, [tsc, '-p', 'tsconfig.build.json'], { stdio: 'inherit' });
cpSync('public', 'dist', { recursive: true });
console.log('dashboard built into dist/');
