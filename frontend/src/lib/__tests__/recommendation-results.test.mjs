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

const { removeItemIds, toggleItemId, uniqueOutfitsByItems } = await import(
  pathToFileURL(path.resolve(frontendRoot, 'src/lib/recommendation-results.ts')).href
);

test('removes exact duplicate outfits regardless of item order', () => {
  const first = { item_ids: [4, 1, 3], rank_score: 0.9 };
  const duplicate = { item_ids: [3, 4, 1], rank_score: 0.8 };
  const distinct = { item_ids: [4, 2, 3], rank_score: 0.7 };

  assert.deepEqual(uniqueOutfitsByItems([first, duplicate, distinct]), [first, distinct]);
});

test('preserves ranked distinct outfits that share a core garment', () => {
  const outfits = [
    { item_ids: [1, 2, 3] },
    { item_ids: [1, 2, 4] },
  ];

  assert.deepEqual(uniqueOutfitsByItems(outfits), outfits);
});

test('removing a selected wardrobe item preserves the remaining selection order', () => {
  assert.deepEqual(removeItemIds([8, 3, 5], [3]), [8, 5]);
  assert.deepEqual(removeItemIds([8, 5], [99]), [8, 5]);
});

test('adding and removing selections preserves other accessory item IDs', () => {
  const withBag = toggleItemId([1, 2], 3);
  const withScarf = toggleItemId(withBag, 4);

  assert.deepEqual(withScarf, [1, 2, 3, 4]);
  assert.deepEqual(toggleItemId(withScarf, 3), [1, 2, 4]);
});

test('selection recall preserves every selected item beyond the first three', () => {
  const selectedIds = [8, 3, 5, 11, 12, 14];

  assert.deepEqual(removeItemIds(selectedIds, []), selectedIds);
  assert.deepEqual(removeItemIds(selectedIds, [5]), [8, 3, 11, 12, 14]);
});

test('removing a generated suggestion item hides it without changing other pieces', () => {
  const generatedItemIds = [11, 12, 13];
  const removedItemIds = [12];

  assert.deepEqual(removeItemIds(generatedItemIds, removedItemIds), [11, 13]);
});

test('removing an inspiration item updates the active board selection', () => {
  const activeInspirationIds = [21, 22, 23];

  assert.deepEqual(removeItemIds(activeInspirationIds, [22]), [21, 23]);
});
