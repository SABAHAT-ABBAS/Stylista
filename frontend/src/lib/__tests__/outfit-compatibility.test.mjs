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
      return {
        format: 'module',
        source: output.outputText,
        shortCircuit: true,
      };
    }
    return nextLoad(url, context);
  },
});

const { deriveCompatibilityDisplay } = await import(
  pathToFileURL(
    path.resolve(frontendRoot, 'src/lib/outfit-compatibility.ts')
  ).href
);
const { arrangeOutfitItems } = await import(
  pathToFileURL(
    path.resolve(frontendRoot, 'src/lib/outfit-composition.ts')
  ).href
);

test('1. two jeans cannot display a numerical compatibility score or Compatible badge, while preserving raw diagnostics', () => {
  const decision = deriveCompatibilityDisplay({
    compatibility_class: 0,
    score: 0.98,
    final_assessment: {
      status: 'invalid_structure',
      is_compatible: false,
      label: 'Invalid Outfit Structure',
      summary:
        'This selection includes multiple bottom garments (Blue Jeans (Bottoms), Yellow Jeans (Bottoms)). Choose a single bottom piece for one outfit.',
      gated_by_structure: true,
    },
    structural_validation: {
      is_valid: false,
      issues: [
        'This selection includes multiple bottom garments (Blue Jeans (Bottoms), Yellow Jeans (Bottoms)). Choose a single bottom piece for one outfit.',
      ],
      warnings: [],
      resolved_categories: ['bottoms', 'bottoms'],
    },
    model_prediction: {
      compatibility_class: 1,
      raw_compatibility_probability: 0.98,
      note: 'Internal raw LightGBM diagnostic only.',
    },
  });

  assert.equal(decision.isStructurallyInvalid, true);
  assert.equal(decision.finalLabel, 'Invalid Outfit Structure');
  assert.equal(decision.finalIsCompatible, false);
  assert.equal(decision.showMlAsFinalResult, false);
  assert.equal(decision.showNumericalScore, false);
  assert.equal(decision.showProgressBar, false);
  assert.equal(decision.showCompatibleBadge, false);
  assert.equal(decision.displayScoreText, null);
  assert.match(decision.structuralIssues[0], /multiple bottom garments/i);
  // Raw model prediction remains preserved internally (not zeroed)
  assert.equal(decision.rawModelClass, 1);
  assert.equal(decision.rawModelProbability, 0.98);
});

test('2. two tops cannot display a numerical compatibility score or Compatible badge', () => {
  const decision = deriveCompatibilityDisplay({
    compatibility_class: 0,
    score: 0.95,
    final_assessment: {
      status: 'invalid_structure',
      is_compatible: false,
      label: 'Invalid Outfit Structure',
      summary:
        'This selection includes multiple top garments (Office Shirt (Tops), White Tee (Tops)). Choose a single top piece for one outfit.',
      gated_by_structure: true,
    },
    structural_validation: {
      is_valid: false,
      issues: [
        'This selection includes multiple top garments (Office Shirt (Tops), White Tee (Tops)). Choose a single top piece for one outfit.',
      ],
      warnings: [],
      resolved_categories: ['tops', 'tops'],
    },
    model_prediction: {
      compatibility_class: 1,
      raw_compatibility_probability: 0.95,
      note: 'Internal raw LightGBM diagnostic only.',
    },
  });

  assert.equal(decision.isStructurallyInvalid, true);
  assert.equal(decision.finalLabel, 'Invalid Outfit Structure');
  assert.equal(decision.showNumericalScore, false);
  assert.equal(decision.showProgressBar, false);
  assert.equal(decision.showCompatibleBadge, false);
  assert.equal(decision.displayScoreText, null);
  assert.match(decision.structuralIssues[0], /multiple top garments/i);
  assert.equal(decision.rawModelProbability, 0.95);
});

test('3. structurally invalid outfits never show Compatible badge even if backend omitted final_assessment', () => {
  const decision = deriveCompatibilityDisplay({
    compatibility_class: 1,
    score: 0.94,
    structural_validation: {
      is_valid: false,
      issues: [
        'This selection includes multiple bottom garments (Blue Jeans, White Shalwar). Choose a single bottom piece for one outfit.',
      ],
      warnings: [],
      resolved_categories: ['bottoms', 'bottoms'],
    },
    model_prediction: {
      compatibility_class: 1,
      raw_compatibility_probability: 0.94,
      note: 'Internal raw diagnostic.',
    },
  });

  assert.equal(decision.isStructurallyInvalid, true);
  assert.equal(decision.finalLabel, 'Invalid Outfit Structure');
  assert.equal(decision.finalIsCompatible, false);
  assert.equal(decision.showCompatibleBadge, false);
  assert.equal(decision.showNumericalScore, false);
  assert.equal(decision.showProgressBar, false);
  assert.equal(decision.displayScoreText, null);
});

test('4. valid two-piece outfit displays estimated ML prediction', () => {
  const decision = deriveCompatibilityDisplay({
    compatibility_class: 1,
    score: 0.89,
    final_assessment: {
      status: 'compatible',
      is_compatible: true,
      label: 'Compatible',
      summary: 'Structural validation passed and the compatibility model predicted class 1.',
      gated_by_structure: false,
    },
    structural_validation: {
      is_valid: true,
      issues: [],
      warnings: [],
      resolved_categories: ['tops', 'bottoms'],
    },
    model_prediction: {
      compatibility_class: 1,
      raw_compatibility_probability: 0.89,
      note: 'Estimated ML prediction.',
    },
  });

  assert.equal(decision.isStructurallyInvalid, false);
  assert.equal(decision.finalLabel, 'Compatible');
  assert.equal(decision.finalIsCompatible, true);
  assert.equal(decision.showMlAsFinalResult, true);
  assert.equal(decision.showNumericalScore, true);
  assert.equal(decision.showProgressBar, true);
  assert.equal(decision.showCompatibleBadge, true);
  assert.equal(decision.displayScoreText, '0.89');
});

test('5. valid three-piece outfit displays estimated ML prediction', () => {
  const decision = deriveCompatibilityDisplay({
    compatibility_class: 1,
    score: 0.94,
    final_assessment: {
      status: 'compatible',
      is_compatible: true,
      label: 'Compatible',
      summary: 'Valid 3-piece outfit.',
      gated_by_structure: false,
    },
    structural_validation: {
      is_valid: true,
      issues: [],
      warnings: [],
      resolved_categories: ['tops', 'bottoms', 'outerwear'],
    },
    model_prediction: {
      compatibility_class: 1,
      raw_compatibility_probability: 0.94,
      note: 'Estimated ML prediction.',
    },
  });

  assert.equal(decision.isStructurallyInvalid, false);
  assert.equal(decision.showNumericalScore, true);
  assert.equal(decision.displayScoreText, '0.94');
  assert.equal(decision.showProgressBar, true);
  assert.equal(decision.showCompatibleBadge, true);
});

test('6. valid Desi and Western-Desi combinations remain supported', () => {
  const westernDesi = deriveCompatibilityDisplay({
    compatibility_class: 1,
    score: 0.88,
    final_assessment: {
      status: 'compatible',
      is_compatible: true,
      label: 'Compatible',
      summary: 'Valid Western-Desi pairing.',
      gated_by_structure: false,
    },
    structural_validation: {
      is_valid: true,
      issues: [],
      warnings: [],
      resolved_categories: ['tops', 'bottoms'],
    },
    model_prediction: {
      compatibility_class: 1,
      raw_compatibility_probability: 0.88,
      note: 'Estimated ML prediction.',
    },
  });
  assert.equal(westernDesi.isStructurallyInvalid, false);
  assert.equal(westernDesi.showNumericalScore, true);
  assert.equal(westernDesi.displayScoreText, '0.88');

  const arranged = arrangeOutfitItems([
    { ItemId: 1, CategoryName: 'Kurti', ItemName: 'Blue Kurti' },
    { ItemId: 2, CategoryName: 'Shalwar', ItemName: 'White Shalwar' },
    { ItemId: 3, CategoryName: 'Dupatta', ItemName: 'Printed Dupatta' },
  ]);
  assert.deepEqual(arranged.tops.map((item) => item.ItemId), [1]);
  assert.deepEqual(arranged.bottoms.map((item) => item.ItemId), [2]);
  assert.deepEqual(arranged.accessories.map((item) => item.ItemId), [3]);
});
