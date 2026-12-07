import assert from 'node:assert/strict';
import fs from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';
import ts from 'typescript';

const frontendRoot = path.resolve(import.meta.dirname, '../../..');

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith('@/')) {
      const target = path.resolve(frontendRoot, 'src', `${specifier.slice(2)}.ts`);
      return { url: pathToFileURL(target).href, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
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

const {
  inspirationRoleForItem,
  replaceInspirationSelection,
} = await import(
  pathToFileURL(path.resolve(frontendRoot, 'src/lib/inspiration-selection.ts')).href
);

const items = [
  { ItemId: 1, CategoryName: 'Tops', ItemName: 'Ivory blouse' },
  { ItemId: 2, CategoryName: 'Bottoms', ItemName: 'Dark jeans' },
  { ItemId: 3, CategoryName: 'Dupatta', ItemName: 'Rose dupatta' },
  { ItemId: 4, CategoryName: 'Tops', ItemName: 'Blue blouse' },
  { ItemId: 5, CategoryName: 'Shalwar Kameez', ItemName: 'Sage kameez' },
];

test('swapping a matching top keeps other outfit slots unchanged', () => {
  assert.deepEqual(replaceInspirationSelection([1, 2, 3], 4, items), [2, 3, 4]);
});

test('swapping a full-body piece removes incompatible core pieces and can switch back', () => {
  assert.equal(inspirationRoleForItem(items[4]), 'all-body');
  const fullBody = replaceInspirationSelection([1, 2, 3], 5, items);
  assert.deepEqual(fullBody, [3, 5]);
  assert.deepEqual(replaceInspirationSelection(fullBody, 1, items), [3, 1]);
});

test('unknown option IDs leave the active inspiration selection intact', () => {
  assert.deepEqual(replaceInspirationSelection([1, 2], 999, items), [1, 2]);
});
