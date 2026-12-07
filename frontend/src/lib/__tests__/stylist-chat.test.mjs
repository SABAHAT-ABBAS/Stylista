import assert from 'node:assert/strict';
import fs from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';
import ts from 'typescript';

const frontendRoot = path.resolve(import.meta.dirname, '../../..');

registerHooks({
  load(url, context, nextLoad) {
    if (url.endsWith('.ts')) {
      const source = fs.readFileSync(new URL(url), 'utf8');
      const output = ts.transpileModule(source, {
        compilerOptions: {
          module: ts.ModuleKind.ESNext,
          target: ts.ScriptTarget.ES2022,
        },
      });
      return { format: 'module', source: output.outputText, shortCircuit: true };
    }
    return nextLoad(url, context);
  },
});

const { submitStylistMessage } = await import(
  pathToFileURL(path.resolve(frontendRoot, 'src/lib/stylist-chat.ts')).href
);

test('typed messages are trimmed and submitted as custom prompts', async () => {
  const submitted = [];
  const response = await submitStylistMessage(
    '  I need a modest outfit for a job interview, preferably navy.  ',
    async (message) => {
      submitted.push(message);
      return { reply: 'Try the navy trousers with your formal top.' };
    },
  );

  assert.deepEqual(submitted, [
    'I need a modest outfit for a job interview, preferably navy.',
  ]);
  assert.deepEqual(response, {
    reply: 'Try the navy trousers with your formal top.',
  });
});

test('empty typed messages do not submit', async () => {
  let submitted = false;
  const response = await submitStylistMessage('  ', async () => {
    submitted = true;
  });

  assert.equal(response, null);
  assert.equal(submitted, false);
});