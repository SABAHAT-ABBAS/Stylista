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
  filterClosestInspirationMatches,
  hasCompleteInspirationSelection,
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

test('only complete inspiration selections can be saved as outfits', () => {
  assert.equal(hasCompleteInspirationSelection([1], items), false);
  assert.equal(hasCompleteInspirationSelection([1, 2], items), true);
  assert.equal(hasCompleteInspirationSelection([5], items), true);
});

test('closest-match groups omit weak matches and cap results per slot and overall', () => {
  const groups = [
    {
      category: 'tops',
      best_similarity: 0.99,
      has_close_match: true,
      matches: Array.from({ length: 5 }, (_, index) => ({
        item_id: index + 1,
        similarity: 0.9 - index * 0.05,
      })),
    },
    {
      category: 'outerwear',
      best_similarity: 0.95,
      has_close_match: true,
      matches: [{ item_id: 6, similarity: 0.95 }],
    },
    {
      category: 'bottoms',
      best_similarity: 0.8,
      has_close_match: true,
      matches: [
        { item_id: 7, similarity: 0.8 },
        { item_id: 8, similarity: 0.54 },
      ],
    },
    {
      category: 'scarves',
      best_similarity: 0.7,
      has_close_match: true,
      matches: Array.from({ length: 5 }, (_, index) => ({
        item_id: index + 9,
        similarity: 0.7 - index * 0.01,
      })),
    },
    {
      category: 'dresses',
      best_similarity: 0.6,
      has_close_match: true,
      matches: [{ item_id: 14, similarity: 0.6 }],
    },
  ];

  const filtered = filterClosestInspirationMatches(groups);
  assert.deepEqual(
    filtered.map((group) => group.matches.map((match) => match.item_id)),
    [[1, 2], [6], [7], [9, 10, 11], [14]],
  );
  assert.ok(filtered.every((group) => group.matches.every((match) => match.similarity >= 0.55)));
  assert.equal(filtered.flatMap((group) => group.matches).length, 8);
});
