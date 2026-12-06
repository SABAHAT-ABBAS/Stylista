import type { MannequinExcludedItem, MannequinJobStatus, MannequinTryOnJobResponse } from './api';

export type PreviewMode = 'board' | 'mannequin';

export type MannequinUiPhase =
  | 'idle'
  | 'submitting'
  | 'queued'
  | 'running'
  | 'completed'
  | 'needs_gender_selection'
  | 'male_mannequin_unavailable'
  | 'unavailable'
  | 'failed';

export interface MannequinPreviewState {
  phase: MannequinUiPhase;
  itemsKey: string;
  job: MannequinTryOnJobResponse | null;
  localImageUri: string | null;
  errorMessage: string | null;
}

export const MANNEQUIN_ACCESSORIES_DISCLOSURE =
  'Mannequin view renders core apparel only (tops, bottoms, dresses, sweaters, and jackets). ' +
  'Shoes, scarves, bags, and other accessories are not rendered and remain visible in Board view.';

export function createInitialMannequinState(itemsKey: string): MannequinPreviewState {
  return {
    phase: 'idle',
    itemsKey,
    job: null,
    localImageUri: null,
    errorMessage: null,
  };
}

export function isMannequinJobActive(status: MannequinJobStatus | MannequinUiPhase): boolean {
  return status === 'submitting' || status === 'queued' || status === 'running';
}

export function shouldPollMannequinJob(job: MannequinTryOnJobResponse | null): boolean {
  return Boolean(job?.job_id && (job.status === 'queued' || job.status === 'running'));
}

export function applyJobResponseToState(
  current: MannequinPreviewState,
  job: MannequinTryOnJobResponse,
  localImageUri: string | null = null,
): MannequinPreviewState {
  return {
    ...current,
    phase: job.status,
    job,
    localImageUri: job.status === 'completed' ? localImageUri ?? current.localImageUri : null,
    errorMessage: job.error ?? null,
  };
}

export function formatMannequinProgressText(job: MannequinTryOnJobResponse | null): string {
  if (!job) {
    return 'Starting mannequin try-on…';
  }
  if (job.progress_message) {
    return job.progress_message;
  }
  if (job.status === 'queued') {
    return 'Queued for GPU mannequin rendering…';
  }
  if (job.progress_total > 0) {
    return `Rendering step ${Math.max(1, job.progress_step)} of ${job.progress_total}…`;
  }
  return 'Rendering on mannequin…';
}

export function computeMannequinProgressFraction(job: MannequinTryOnJobResponse | null): number {
  if (!job) return 0.1;
  if (job.status === 'completed') return 1;
  if (job.progress_total <= 0) return 0.15;
  if (job.status === 'queued') return 0.1;
  return Math.min(0.95, Math.max(0.15, job.progress_step / job.progress_total));
}

export function formatExcludedAccessoriesNotice(excludedItems: MannequinExcludedItem[]): string {
  if (!excludedItems.length) {
    return 'Shoes, scarves, bags, and accessories are not rendered on the mannequin. Switch to Board view to see every piece.';
  }
  const names = excludedItems.map((item) => item.item_name || item.category_name).slice(0, 4);
  const suffix = excludedItems.length > 4 ? ` +${excludedItems.length - 4} more` : '';
  return `Not rendered on mannequin: ${names.join(', ')}${suffix}. Switch to Board view to see all pieces.`;
}
