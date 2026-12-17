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

const { arrangeOutfitItems, layoutFlatLay } = await import(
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

test('places outerwear over the outfit and neckwear in the side column', () => {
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
  assert.equal(slotFor(item(6, 'Accessories', 'Printed shawl')), 'scarf');
  assert.equal(slotFor(item(7, 'Headwear')), 'hijab');
  assert.ok(jacket.left < 69);
  assert.ok(hijab.left >= 69);
  assert.ok(muffler.left >= 69);
  assert.ok(jacket.zIndex > 2);
  assert.ok(hijab.left >= jacket.left + jacket.width);
  assert.ok(muffler.left >= jacket.left + jacket.width);
});

test('composes multiple accessory types into one outfit preview', () => {
  const selected = [
    item(1, 'Tops', 'Navy shirt'),
    item(2, 'Bottoms', 'Black trousers'),
    item(3, 'Bags', 'Brown handbag'),
    item(4, 'Dupatta', 'Ivory scarf'),
    item(5, 'Accessories', 'Black glasses'),
    item(6, 'Shoes', 'Black shoes'),
  ];
  const composition = arrangeOutfitItems(selected);
  const visibleIds = layoutFlatLay(selected).map((position) => position.item.ItemId);

  assert.deepEqual(composition.bags.map((piece) => piece.ItemId), [3]);
  assert.deepEqual(composition.accessories.map((piece) => piece.ItemId), [4, 5]);
  assert.deepEqual(visibleIds.sort((a, b) => a - b), [1, 2, 3, 4, 5, 6]);
});

test('preserves a top-category hoodie as a separate layer over the base top', () => {
  const selected = [
    item(1, 'Tops', 'Cotton shirt'),
    item(2, 'Bottoms', 'Jeans'),
    item(3, 'Tops', 'Lightweight hoodie'),
  ];
  const positions = layoutFlatLay(selected);
  const baseTop = positions.find((position) => position.item.ItemId === 1);
  const hoodie = positions.find((position) => position.item.ItemId === 3);

  assert.equal(slotFor(selected[2]), 'layer');
  assert.equal(slotFor(item(4, 'Tops', 'Sleeveless vest')), 'layer');
  assert.equal(slotFor(item(5, 'Tops', 'Short shrug')), 'layer');
  assert.ok(baseTop);
  assert.ok(hoodie);
  assert.ok(hoodie.zIndex > baseTop.zIndex);
});
