import { Outfit, OutfitOccasion } from '@/lib/api';

export type OutfitSortOrder = 'recent' | 'oldest';

export interface OutfitFilterOptions {
  occasion: OutfitOccasion | null;
  favoritesOnly: boolean;
  searchText: string;
  sortOrder: OutfitSortOrder;
}

export function filterAndSortOutfits(
  outfits: Outfit[],
  options: OutfitFilterOptions
): Outfit[] {
  const search = options.searchText.trim().toLowerCase();
  return outfits
    .filter(
      (outfit) =>
        (!search || (outfit.OutfitName ?? '').toLowerCase().includes(search)) &&
        (!options.occasion ||
          (outfit.Occasions ?? [outfit.Occasion]).includes(options.occasion)) &&
        (!options.favoritesOnly || outfit.IsFavorite)
    )
    .sort((left, right) => {
      const leftCreated = left.CreatedAt
        ? new Date(left.CreatedAt).getTime()
        : 0;
      const rightCreated = right.CreatedAt
        ? new Date(right.CreatedAt).getTime()
        : 0;
      return options.sortOrder === 'recent'
        ? rightCreated - leftCreated
        : leftCreated - rightCreated;
    });
}
