export interface OutfitWithItemIds {
  item_ids: number[];
}

export function toggleItemId(
  itemIds: readonly number[],
  itemId: number,
): number[] {
  return itemIds.includes(itemId)
    ? itemIds.filter((currentId) => currentId !== itemId)
    : [...itemIds, itemId];
}

export function removeItemIds(
  itemIds: readonly number[],
  removedIds: readonly number[],
): number[] {
  if (removedIds.length === 0) return [...itemIds];
  const removed = new Set(removedIds);
  return itemIds.filter((itemId) => !removed.has(itemId));
}

export function uniqueOutfitsByItems<T extends OutfitWithItemIds>(
  outfits: readonly T[],
): T[] {
  const seen = new Set<string>();
  return outfits.filter((outfit) => {
    const key = [...new Set(outfit.item_ids)].sort((a, b) => a - b).join(',');
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}
