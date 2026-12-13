export interface SearchableClothingItem {
  ItemName: string | null;
  Color: string | null;
  Style: string | null;
}

export interface FilterableClothingItem extends SearchableClothingItem {
  CategoryId: number;
  CreatedAt: string | null;
  IsFavorite: boolean;
  Season?: 'summer' | 'winter' | 'all_seasons';
}

export type ClothingSortOrder = 'recent' | 'oldest' | 'name-asc' | 'name-desc';

export interface ClothingFilterOptions {
  categoryId: number | null;
  favoritesOnly: boolean;
  searchText: string;
  sortOrder: ClothingSortOrder;
  season?: 'summer' | 'winter' | 'all_seasons' | 'all';
}

export function matchesClothingSearch(
  item: SearchableClothingItem,
  searchText: string
): boolean {
  const searchTerms = searchText.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const searchableFields = [item.ItemName, item.Color, item.Style].map(
    (value) => value?.trim().toLowerCase() ?? ''
  );

  return searchTerms.every((term) =>
    searchableFields.some((field) => field.includes(term))
  );
}

export function filterAndSortClothingItems<T extends FilterableClothingItem>(
  items: T[],
  options: ClothingFilterOptions
): T[] {
  return items
    .filter(
      (item) =>
        matchesClothingSearch(item, options.searchText) &&
        (options.categoryId === null ||
          item.CategoryId === options.categoryId) &&
        (!options.favoritesOnly || item.IsFavorite)
        && (!options.season || options.season === 'all' ||
          (item.Season ?? 'all_seasons') === options.season)
    )
    .sort((left, right) => {
      if (
        options.sortOrder === 'name-asc' ||
        options.sortOrder === 'name-desc'
      ) {
        const comparison = (left.ItemName ?? '').localeCompare(
          right.ItemName ?? '',
          undefined,
          { sensitivity: 'base' }
        );
        return options.sortOrder === 'name-asc' ? comparison : -comparison;
      }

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
