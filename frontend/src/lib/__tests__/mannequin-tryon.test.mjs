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

const {
  MANNEQUIN_ACCESSORIES_DISCLOSURE,
  applyJobResponseToState,
  computeMannequinProgressFraction,
  createInitialMannequinState,
  formatExcludedAccessoriesNotice,
  formatMannequinProgressText,
  isMannequinJobActive,
  shouldPollMannequinJob,
} = await import(
  pathToFileURL(path.resolve(frontendRoot, 'src/lib/mannequin-tryon.ts')).href
);

test('1. initial mannequin state starts idle (never auto-triggers inference) and discloses excluded accessories', () => {
  const initial = createInitialMannequinState('3041,3042,3076');
  assert.equal(initial.phase, 'idle');
  assert.equal(initial.job, null);
  assert.equal(isMannequinJobActive(initial.phase), false);
  assert.equal(shouldPollMannequinJob(initial.job), false);
  assert.match(MANNEQUIN_ACCESSORIES_DISCLOSURE, /shoes/i);
  assert.match(MANNEQUIN_ACCESSORIES_DISCLOSURE, /scarves/i);
  assert.match(MANNEQUIN_ACCESSORIES_DISCLOSURE, /board view/i);
});

test('2. queued -> running -> completed lifecycle tracks progress and polling cleanly', () => {
  let state = createInitialMannequinState('3041,3042,3076');

  const queuedJob = {
    job_id: 'vton_abc123',
    status: 'queued',
    cached: false,
    mannequin_gender: 'female',
    gender_source: 'inferred',
    gender_message: null,
    pipeline_steps: [],
    included_item_ids: [3042, 3041, 3076],
    excluded_items: [],
    progress_step: 0,
    progress_total: 3,
    progress_message: 'Queued for mannequin rendering…',
    image_url: null,
    inference_duration_sec: null,
    error: null,
    created_at: null,
    updated_at: null,
  };
  state = applyJobResponseToState(state, queuedJob);
  assert.equal(state.phase, 'queued');
  assert.equal(isMannequinJobActive(state.phase), true);
  assert.equal(shouldPollMannequinJob(state.job), true);
  assert.equal(computeMannequinProgressFraction(state.job), 0.1);

  const runningJob = {
    ...queuedJob,
    status: 'running',
    progress_step: 2,
    progress_message: 'Step 2 of 3: Fitting Blue wide-leg jeans…',
  };
  state = applyJobResponseToState(state, runningJob);
  assert.equal(state.phase, 'running');
  assert.equal(shouldPollMannequinJob(state.job), true);
  assert.equal(formatMannequinProgressText(state.job), 'Step 2 of 3: Fitting Blue wide-leg jeans…');
  assert.ok(computeMannequinProgressFraction(state.job) > 0.6);

  const completedJob = {
    ...runningJob,
    status: 'completed',
    progress_step: 3,
    image_url: 'http://localhost:8000/outfits/mannequin-tryon/images/3-abc.jpg',
    inference_duration_sec: 204.5,
  };
  state = applyJobResponseToState(state, completedJob, 'file:///cache/mannequin-vton-3-abc.jpg');
  assert.equal(state.phase, 'completed');
  assert.equal(isMannequinJobActive(state.phase), false);
  assert.equal(shouldPollMannequinJob(state.job), false);
  assert.equal(state.localImageUri, 'file:///cache/mannequin-vton-3-abc.jpg');
  assert.equal(computeMannequinProgressFraction(state.job), 1);
});

test('3. needs_gender_selection, male_mannequin_unavailable, unavailable, and failed states stop polling and preserve messages', () => {
  const base = createInitialMannequinState('10,20');

  for (const status of [
    'needs_gender_selection',
    'male_mannequin_unavailable',
    'unavailable',
    'failed',
  ]) {
    const next = applyJobResponseToState(base, {
      job_id: null,
      status,
      cached: false,
      mannequin_gender: status === 'male_mannequin_unavailable' ? 'male' : null,
      gender_source: status === 'needs_gender_selection' ? 'needs_selection' : 'explicit',
      gender_message: status === 'needs_gender_selection' ? 'Select Female or Male.' : null,
      pipeline_steps: [],
      included_item_ids: [10, 20],
      excluded_items: [],
      progress_step: 0,
      progress_total: 2,
      progress_message: null,
      image_url: null,
      inference_duration_sec: null,
      error: status === 'needs_gender_selection' ? null : `Reason for ${status}`,
      created_at: null,
      updated_at: null,
    });
    assert.equal(next.phase, status);
    assert.equal(isMannequinJobActive(next.phase), false);
    assert.equal(shouldPollMannequinJob(next.job), false);
    assert.equal(next.localImageUri, null);
  }
});

test('4. excluded accessories notice clearly lists omitted shoes and scarves', () => {
  const notice = formatExcludedAccessoriesNotice([
    { item_id: 3065, item_name: 'Maroon scarf', category_name: 'Outerwear', reason: 'Excluded' },
    { item_id: 3066, item_name: 'Burgundy sneakers', category_name: 'Shoes', reason: 'Excluded' },
  ]);
  assert.match(notice, /Maroon scarf/);
  assert.match(notice, /Burgundy sneakers/);
  assert.match(notice, /Board view/i);

  const emptyNotice = formatExcludedAccessoriesNotice([]);
  assert.match(emptyNotice, /Shoes, scarves/i);
});
