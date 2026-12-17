import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

const source = (path) => readFileSync(new URL(path, import.meta.url), 'utf8');

test('single-piece mix has no See Look action and keeps save for complete mixes', () => {
  const suggestions = source('../src/app/suggestions.tsx');
  assert.doesNotMatch(suggestions, /See look/i);
  assert.match(
    suggestions,
    /mix\.length\s*>=\s*2[\s\S]*?mixSave[\s\S]*?Save outfit/,
  );
});

test('Festive is not offered in user-facing occasion pickers', () => {
  const occasionLists = [
    ['../src/app/suggestions.tsx', 'BUILT_IN_OCCASIONS'],
    ['../src/app/generated-outfits.tsx', 'OCCASIONS'],
    ['../src/app/outfits.tsx', 'OCCASIONS'],
    ['../src/app/outfit-builder.tsx', 'OCCASIONS'],
  ];

  for (const [path, name] of occasionLists) {
    const text = source(path);
    const list = text.match(
      new RegExp(`const\\s+${name}:\\s+OutfitOccasion\\[\\]\\s*=\\s*\\[([\\s\\S]*?)\\];`),
    );
    assert.ok(list, `${path} should declare its occasion list`);
    assert.doesNotMatch(list[1], /['"]Festive['"]/);
  }
});

test('Party is absent only from Suggestions occasion choices', () => {
  const suggestions = source('../src/app/suggestions.tsx');
  const suggestionList = suggestions.match(
    /const\s+BUILT_IN_OCCASIONS:\s+OutfitOccasion\[\]\s*=\s*\[([\s\S]*?)\];/,
  );
  assert.ok(suggestionList);
  assert.doesNotMatch(suggestionList[1], /['"]Party['"]/);
  for (const occasion of ['Formal', 'Wedding', 'Funeral']) {
    assert.match(suggestionList[1], new RegExp(`['"]${occasion}['"]`));
  }

  for (const path of ['../src/app/outfit-builder.tsx', '../src/app/generated-outfits.tsx']) {
    const text = source(path);
    assert.match(text, /['"]Party['"]/);
  }
});

test('generated outfit accessories remain isolated to their own card state', () => {
  const generated = source('../src/app/generated-outfits.tsx');
  assert.match(generated, /cardIndex\s*===\s*index/);
  assert.match(
    generated,
    /removeItemIds\(card\.outfit\.item_ids,\s*card\.removedItemIds\)/,
  );
});

test('Funeral empty state explains that suitable clothing combinations are unavailable', () => {
  const generated = source('../src/app/generated-outfits.tsx');
  assert.match(generated, /occasion === 'Funeral' && !error/);
  assert.match(generated, /No suitable clothing combinations available/);
});
