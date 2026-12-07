import type { ClothingItem } from '@/lib/api';
import { slotFor } from '@/lib/outfit-body-layout';

export type InspirationRole =
  | 'tops'
  | 'bottoms'
  | 'all-body'
  | 'shoes'
  | 'outerwear'
  | 'scarves'
  | 'bags'
  | 'accessories';

const FULL_BODY_CATEGORIES = new Set([
  'dress',
  'dresses',
  'gown',
  'saree',
  'sherwani',
  'suit',
  'shalwar kameez',
  'lehenga',
  'traditional wear',
]);

export function inspirationRoleForItem(item: ClothingItem): InspirationRole {
  const category = item.CategoryName.trim().toLowerCase().replace(/[-_]/g, ' ');
  const text = `${category} ${item.ItemName ?? ''}`.toLowerCase();
  if ([...FULL_BODY_CATEGORIES].some((name) => text.includes(name))) {
    return 'all-body';
  }

  const slot = slotFor(item);
  if (slot === 'body') return 'all-body';
  if (slot === 'top' || slot === 'longTop') return 'tops';
  if (slot === 'bottom' || slot === 'longBottom') return 'bottoms';
  if (slot === 'shoes') return 'shoes';
  if (slot === 'layer') return 'outerwear';
  if (slot === 'hijab' || slot === 'dupatta') return 'scarves';
  if (slot === 'bag') return 'bags';
  return 'accessories';
}

export function replaceInspirationSelection(
  currentIds: readonly number[],
  replacementId: number,
  items: readonly ClothingItem[],
): number[] {
  const replacement = items.find((item) => item.ItemId === replacementId);
  if (!replacement) return [...currentIds];

  const replacementRole = inspirationRoleForItem(replacement);
  const coreRoles = new Set<InspirationRole>(['tops', 'bottoms', 'all-body']);
  const retained = currentIds.filter((itemId) => {
    if (itemId === replacementId) return false;
    const item = items.find((candidate) => candidate.ItemId === itemId);
    if (!item) return true;
    const role = inspirationRoleForItem(item);
    if (replacementRole === 'all-body') return !coreRoles.has(role);
    if (replacementRole === 'tops' || replacementRole === 'bottoms') {
      return role !== replacementRole && role !== 'all-body';
    }
    return role !== replacementRole;
  });

  return [...retained, replacementId];
}
