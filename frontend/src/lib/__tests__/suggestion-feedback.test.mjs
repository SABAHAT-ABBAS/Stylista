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

const { updateSuggestionVote } = await import(
  pathToFileURL(path.resolve(frontendRoot, 'src/lib/suggestion-feedback.ts')).href
);

test('like and dislike persist and update the button without requesting a list refresh', async () => {
  for (const action of ['like', 'dislike']) {
    const updates = [];
    const saves = [];
    let resolveSave;
    const saveRequest = new Promise((resolve) => {
      resolveSave = resolve;
    });

    const result = updateSuggestionVote(
      null,
      action,
      async (undo) => {
        saves.push({ action, undo });
        await saveRequest;
      },
      (vote) => updates.push(vote),
    );

    assert.deepEqual(updates, [action]);
    assert.deepEqual(saves, [{ action, undo: false }]);
    resolveSave();
    assert.deepEqual(await result, { vote: action, undo: false });
    assert.deepEqual(updates, [action]);
  }
});

test('failed feedback persistence restores the prior vote state', async () => {
  const updates = [];
  await assert.rejects(
    updateSuggestionVote(
      'like',
      'dislike',
      async () => {
        throw new Error('offline');
      },
      (vote) => updates.push(vote),
    ),
    /offline/,
  );
  assert.deepEqual(updates, ['dislike', 'like']);
});
