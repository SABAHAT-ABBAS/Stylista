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

const { availableStyledLookVariations, layoutFlatLay } = await import(
  pathToFileURL(path.resolve(frontendRoot, 'src/lib/outfit-composition.ts')).href
);
const { slotFor } = await import(
  pathToFileURL(path.resolve(frontendRoot, 'src/lib/outfit-body-layout.ts')).href
);

function item(ItemId, CategoryName, ItemName = CategoryName) {
  return { ItemId, CategoryName, ItemName };
}

test('flat-lay keeps core garments and all finishing pieces in separate bounded slots', () => {
  const selected = [
    item(1, 'Tops', 'Cotton shirt'),
    item(2, 'Bottoms', 'Black trousers'),
    item(3, 'Outerwear', 'Long coat'),
    item(4, 'Hijab', 'Ivory hijab'),
    item(5, 'Shoes', 'Low heels'),
    item(6, 'Bags', 'Crossbody bag'),
    item(7, 'Accessories', 'Watch'),
  ];
  const positions = layoutFlatLay(selected);

  assert.deepEqual(
    positions.map((position) => position.item.ItemId).sort((a, b) => a - b),
    selected.map((piece) => piece.ItemId),
  );
  assert.ok(positions.every((position) =>
    position.left >= 0
    && position.top >= 0
    && position.left + position.width <= 100
    && position.top + position.height <= 100
  ));

  const side = positions.filter((position) => position.left >= 69);
  for (let first = 0; first < side.length; first += 1) {
    for (let second = first + 1; second < side.length; second += 1) {
      const overlaps = side[first].top < side[second].top + side[second].height
        && side[second].top < side[first].top + side[first].height;
      assert.equal(overlaps, false);
    }
  }
});

test('only offers wardrobe-supported variations and rearranges the same selected pieces', () => {
  const selected = [
    item(1, 'Tops', 'Cotton top'),
    item(2, 'Bottoms', 'Wide-leg jeans'),
    item(3, 'Outerwear', 'Wool coat'),
    item(4, 'Shoes'),
  ];
  assert.deepEqual(availableStyledLookVariations(selected), [
    'editorial',
    'layered',
    'open',
    'front-tuck',
  ]);

  const layouts = ['editorial', 'layered', 'open', 'front-tuck'].map((variation) =>
    layoutFlatLay(selected, variation),
  );
  for (const positions of layouts) {
    assert.deepEqual(
      positions.map((position) => position.item.ItemId).sort((a, b) => a - b),
      selected.map((piece) => piece.ItemId),
    );
  }

  const editorialLayer = layouts[0].find((position) => position.item.ItemId === 3);
  const layeredLayer = layouts[1].find((position) => position.item.ItemId === 3);
  const openLayer = layouts[2].find((position) => position.item.ItemId === 3);
  const tuckedTop = layouts[3].find((position) => position.item.ItemId === 1);
  const tuckedBottom = layouts[3].find((position) => position.item.ItemId === 2);
  assert.notEqual(editorialLayer.left, layeredLayer.left);
  assert.notEqual(layeredLayer.width, openLayer.width);
  assert.ok(tuckedBottom.zIndex > tuckedTop.zIndex);
});

test('does not offer an open-layer option for a selected sweater', () => {
  assert.deepEqual(
    availableStyledLookVariations([
      item(1, 'Tops', 'Cotton top'),
      item(2, 'Bottoms', 'Jeans'),
      item(3, 'Outerwear', 'Sweater'),
    ]),
    ['editorial', 'layered', 'front-tuck'],
  );
});

test('offers an open overshirt only when another selected top can serve as the inner layer', () => {
  const shirt = item(1, 'Tops', 'Button-down shirt');
  const innerTop = item(2, 'Tops', 'Fitted tank');
  assert.deepEqual(availableStyledLookVariations([shirt]), ['editorial']);
  assert.deepEqual(availableStyledLookVariations([shirt, innerTop]), [
    'editorial',
    'open',
  ]);
  const openLayout = layoutFlatLay([shirt, innerTop], 'open');
  const mainTop = openLayout.find((position) => position.item.ItemId === innerTop.ItemId);
  const openShirt = openLayout.find((position) => position.item.ItemId === shirt.ItemId);
  assert.equal(openShirt.left, 2);
  assert.equal(mainTop.left, 3);
});

test('places outerwear and neckwear over the main outfit in the default board layout', () => {
  const selected = [
    item(1, 'Tops', 'Cotton shirt'),
    item(2, 'Bottoms', 'Jeans'),
    item(3, 'Outerwear', 'Light jacket'),
    item(4, 'Hijab', 'Everyday hijab'),
    item(5, 'Accessories', 'Wool muffler'),
  ];
  const positions = layoutFlatLay(selected);
  const jacket = positions.find((position) => position.item.ItemId === 3);
  const hijab = positions.find((position) => position.item.ItemId === 4);
  const muffler = positions.find((position) => position.item.ItemId === 5);

  assert.equal(slotFor(selected[4]), 'scarf');
  assert.ok(jacket.left < 69);
  assert.ok(hijab.left < 69);
  assert.ok(muffler.left < 69);
  assert.ok(jacket.zIndex > 2);
  assert.ok(hijab.top < jacket.top);
  assert.ok(muffler.top > hijab.top);
});
