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

const { layoutDummyPreview } = await import(
  pathToFileURL(path.resolve(frontendRoot, 'src/lib/dummy-preview-layout.ts')).href
);

function item(ItemId, CategoryName, ItemName = CategoryName) {
  return { ItemId, CategoryName, ItemName };
}

test('preserves a full-height display-form canvas when the selection is empty', () => {
  const { placements, height } = layoutDummyPreview([]);

  assert.deepEqual(placements, []);
  assert.ok(height >= 1500);
});

test('places a Western top, jeans, shoes and bag in their display positions', () => {
  const { placements } = layoutDummyPreview([
    item(1, 'Tops', 'Cotton shirt'),
    item(2, 'Bottoms', 'Blue jeans'),
    item(3, 'Shoes', 'Sneakers'),
    item(4, 'Bags', 'Crossbody bag'),
  ]);

  assert.deepEqual(placements.map((piece) => piece.slot), ['top', 'bottom', 'shoes', 'bag']);
  assert.ok(placements.every((piece) => !piece.overflow));
});

test('layers a Pakistani kurta, shalwar and dupatta without dropping any item', () => {
  const { placements } = layoutDummyPreview([
    item(1, 'Kameez', 'Embroidered kurta'),
    item(2, 'Shalwar', 'Cotton shalwar'),
    item(3, 'Dupatta', 'Printed dupatta'),
  ]);

  assert.deepEqual(placements.map((piece) => piece.slot), ['longTop', 'bottom', 'dupatta']);
  assert.equal(placements.length, 3);
  assert.ok(placements.find((piece) => piece.slot === 'dupatta').zIndex < 10);
});

test('recognizes full traditional garments and separates a saree blouse into the top layer', () => {
  const { placements } = layoutDummyPreview([
    item(1, 'Shalwar Kameez'),
    item(2, 'Saree Blouse'),
  ]);
  const byId = new Map(placements.map((piece) => [piece.item.ItemId, piece]));

  assert.equal(byId.get(1).slot, 'body');
  assert.equal(byId.get(2).slot, 'top');
});

test('places outerwear and accessories in the correct display layers', () => {
  const { placements } = layoutDummyPreview([
    item(1, 'Tops', 'Knit top'),
    item(2, 'Outerwear', 'Wool coat'),
    item(3, 'Accessories', 'Gold necklace'),
    item(4, 'Accessories', 'Leather watch'),
    item(5, 'Accessories', 'Wool cap'),
  ]);
  const byId = new Map(placements.map((piece) => [piece.item.ItemId, piece]));

  assert.equal(byId.get(2).slot, 'layer');
  assert.equal(byId.get(3).slot, 'jewelry');
  assert.equal(byId.get(4).slot, 'watch');
  assert.equal(byId.get(5).slot, 'cap');
  assert.ok(byId.get(2).zIndex > byId.get(1).zIndex);
});

test('keeps duplicate and unfamiliar selected pieces visible in a non-overlapping overflow tray', () => {
  const selected = [
    item(1, 'Tops', 'First top'),
    item(2, 'Tops', 'Second top'),
    item(3, 'Accessories', 'Unclassified accessory'),
    item(4, 'Vintage', 'Unrecognized garment'),
    item(5, 'Bags', 'Evening bag'),
  ];
  const { placements, height } = layoutDummyPreview(selected);
  const overflow = placements.filter((piece) => piece.overflow);

  assert.deepEqual(
    placements.map((piece) => piece.item.ItemId).sort((a, b) => a - b),
    selected.map((piece) => piece.ItemId),
  );
  assert.equal(overflow.length, 2);
  assert.ok(height > 1500);
  assert.ok(overflow[0].left + overflow[0].width <= overflow[1].left);
});
