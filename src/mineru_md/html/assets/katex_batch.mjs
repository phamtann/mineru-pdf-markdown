#!/usr/bin/env node
/**
 * Batched offline KaTeX -> static MathML worker.
 *
 * Reads a JSON array of `{ latex: string, display: boolean }` from stdin and
 * writes a JSON array of `{ ok: boolean, mathml?: string, error?: string }` to stdout.
 *
 * Resolves `katex` exclusively from MINERU_KATEX_DIR (or argv[2]) so that
 * `node_modules` is never created inside user vaults or document folders.
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

async function loadKaTeX() {
  const katexDir = process.argv[2] || process.env.MINERU_KATEX_DIR || '';
  const candidates = [];
  const loadErrors = [];

  if (katexDir) {
    const base = path.resolve(katexDir, 'node_modules', 'katex');
    candidates.push(
      path.join(base, 'dist', 'katex.mjs'),
      path.join(base, 'dist', 'katex.min.js'),
      path.join(base, 'dist', 'katex.js'),
      base,
    );
  }

  for (const candidate of candidates) {
    if (!fs.existsSync(candidate)) continue;
    try {
      if (candidate.endsWith('.mjs')) {
        const mod = await import(pathToFileURL(candidate).href);
        if (mod && (mod.default?.renderToString || mod.renderToString)) {
          return mod.default || mod;
        }
        loadErrors.push(`${candidate}: module loaded but missing renderToString`);
      } else {
        const req = createRequire(import.meta.url);
        const mod = req(candidate);
        if (mod && typeof mod.renderToString === 'function') {
          return mod;
        }
        loadErrors.push(`${candidate}: module loaded but missing renderToString`);
      }
    } catch (err) {
      const code = err && err.code ? ` [${err.code}]` : '';
      const msg = err && err.message ? err.message : String(err);
      loadErrors.push(`${candidate}${code}: ${msg}`);
    }
  }

  // Fallback to standard Node/Bun module resolution if already available
  try {
    const req = createRequire(import.meta.url);
    const mod = req('katex');
    if (mod && typeof mod.renderToString === 'function') {
      return mod;
    }
  } catch (err) {
    const code = err && err.code ? ` [${err.code}]` : '';
    const msg = err && err.message ? err.message : String(err);
    loadErrors.push(`require('katex')${code}: ${msg}`);
  }

  const detail = loadErrors.length ? ` Details: ${loadErrors.join(' | ')}` : '';
  throw new Error(
    `Unable to resolve 'katex' from MINERU_KATEX_DIR="${katexDir}".${detail}`,
  );
}

function extractPureMathML(html) {
  const match = html.match(/<math[\s\S]*<\/math>/i);
  return match ? match[0] : html;
}

async function readStdinUtf8() {
  const chunks = [];
  for await (const chunk of process.stdin) {
    chunks.push(typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk);
  }
  return Buffer.concat(chunks).toString('utf8');
}

async function main() {
  const raw = await readStdinUtf8();
  const items = raw.trim() ? JSON.parse(raw) : [];
  if (!Array.isArray(items)) {
    throw new Error('Input payload must be a JSON array');
  }

  const katex = await loadKaTeX();
  const results = new Array(items.length);

  for (let i = 0; i < items.length; i++) {
    const item = items[i] || {};
    const latex = typeof item.latex === 'string' ? item.latex : '';
    const displayMode = Boolean(item.display);
    try {
      const rendered = katex.renderToString(latex, {
        displayMode,
        output: 'mathml',
        throwOnError: true,
        strict: false,
        trust: false,
      });
      results[i] = {
        ok: true,
        mathml: extractPureMathML(rendered),
      };
    } catch (err) {
      results[i] = {
        ok: false,
        error: err && err.message ? String(err.message) : String(err),
      };
    }
  }

  process.stdout.write(JSON.stringify(results));
}

main().catch((err) => {
  process.stderr.write(`${err && err.stack ? err.stack : String(err)}\n`);
  process.exit(1);
});
