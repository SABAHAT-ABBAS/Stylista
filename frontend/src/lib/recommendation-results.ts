export interface OutfitWithItemIds {
  item_ids: number[];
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
