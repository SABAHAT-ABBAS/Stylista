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

export const MIN_CLOSE_INSPIRATION_SIMILARITY = 0.55;
export const MAX_CLOSE_INSPIRATION_MATCHES_PER_SLOT = 3;
export const MAX_CLOSE_INSPIRATION_MATCHES_TOTAL = 8;

export function filterClosestInspirationMatches<
  Match extends { item_id: number; similarity: number },
  Group extends { category: string; matches: Match[] },
>(
  groups: readonly Group[],
): (Omit<Group, 'matches'> & { matches: Match[] })[] {
  const slotForCategory = (category: string): string => {
    switch (category.trim().toLowerCase()) {
      case 'tops':
      case 'outerwear':
        return 'upper';
      case 'bottoms':
        return 'lower';
      case 'all-body':
      case 'dresses':
        return 'whole';
      default:
        return 'finishing';
    }
  };
  const candidates = groups.flatMap((group) =>
    group.matches
      .filter((match) => match.similarity >= MIN_CLOSE_INSPIRATION_SIMILARITY)
      .map((match) => ({ category: group.category, match })),
  ).sort((first, second) => second.match.similarity - first.match.similarity);
  const selectedIdsByCategory = new Map<string, Set<number>>();
  const selectedCountBySlot = new Map<string, number>();
  let total = 0;
  for (const candidate of candidates) {
    if (total >= MAX_CLOSE_INSPIRATION_MATCHES_TOTAL) break;
    const slot = slotForCategory(candidate.category);
    const slotCount = selectedCountBySlot.get(slot) ?? 0;
    if (slotCount >= MAX_CLOSE_INSPIRATION_MATCHES_PER_SLOT) continue;
    const selectedIds = selectedIdsByCategory.get(candidate.category) ?? new Set<number>();
    selectedIds.add(candidate.match.item_id);
    selectedIdsByCategory.set(candidate.category, selectedIds);
    selectedCountBySlot.set(slot, slotCount + 1);
    total += 1;
  }
  return groups.flatMap((group) => {
    const selectedIds = selectedIdsByCategory.get(group.category);
    if (!selectedIds) return [];
    const matches = group.matches.filter((match) => selectedIds.has(match.item_id));
    if (!matches.length) return [];
    return [{
      ...group,
      best_similarity: Math.max(...matches.map((match) => match.similarity)),
      has_close_match: true,
      matches,
    }];
  });
}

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

export function hasCompleteInspirationSelection(
  itemIds: readonly number[],
  items: readonly ClothingItem[],
): boolean {
  const roles = new Set(
    itemIds
      .map((itemId) => items.find((item) => item.ItemId === itemId))
      .filter((item): item is ClothingItem => Boolean(item))
      .map(inspirationRoleForItem),
  );
  return roles.has('all-body') || (roles.has('tops') && roles.has('bottoms'));
}
