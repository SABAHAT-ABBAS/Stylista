import type { ClothingItem } from '@/lib/api';

export interface OutfitComposition {
  dresses: ClothingItem[];
  tops: ClothingItem[];
  bottoms: ClothingItem[];
  shoes: ClothingItem[];
  bags: ClothingItem[];
  accessories: ClothingItem[];
  otherPieces: ClothingItem[];
}

function itemDescription(item: ClothingItem): string {
  return `${item.CategoryName} ${item.ItemName ?? ''}`.toLowerCase();
}

function isDress(item: ClothingItem): boolean {
  const description = itemDescription(item);
  return (
    !description.includes('dupatta') &&
    (description.includes('dress') ||
      description.includes('traditional') ||
      description.includes('shalwar kameez'))
  );
}

function isOuterwear(item: ClothingItem): boolean {
  const description = itemDescription(item);
  return description.includes('outer') || description.includes('jacket');
}

function isTop(item: ClothingItem): boolean {
  const description = itemDescription(item);
  return (
    description.includes('top') ||
    description.includes('kurti') ||
    description.includes('kameez') ||
    isOuterwear(item)
  );
}

function isBottom(item: ClothingItem): boolean {
  const description = itemDescription(item);
  return (
    description.includes('bottom') ||
    description.includes('trouser') ||
    description.includes('shalwar')
  );
}

function isShoe(item: ClothingItem): boolean {
  return itemDescription(item).includes('shoe');
}

function isBag(item: ClothingItem): boolean {
  return itemDescription(item).includes('bag');
}

function isAccessory(item: ClothingItem): boolean {
  const description = itemDescription(item);
  return (
    description.includes('accessor') ||
    description.includes('watch') ||
    description.includes('jewellery') ||
    description.includes('jewelry') ||
    description.includes('dupatta')
  );
}

export function arrangeOutfitItems(
  items: ClothingItem[]
): OutfitComposition {
  const dresses = items.filter(isDress);
  const tops = items.filter((item) => !isDress(item) && isTop(item));
  const topIds = new Set([...dresses, ...tops].map((item) => item.ItemId));
  const bottoms = items.filter(
    (item) => !topIds.has(item.ItemId) && isBottom(item)
  );
  const lowerIds = new Set(
    [...dresses, ...tops, ...bottoms].map((item) => item.ItemId)
  );
  const shoes = items.filter(
    (item) => !lowerIds.has(item.ItemId) && isShoe(item)
  );
  const shoeIds = new Set(
    [...dresses, ...tops, ...bottoms, ...shoes].map((item) => item.ItemId)
  );
  const bags = items.filter(
    (item) => !shoeIds.has(item.ItemId) && isBag(item)
  );
  const excludedIds = new Set(
    [...dresses, ...tops, ...bottoms, ...shoes, ...bags].map(
      (item) => item.ItemId
    )
  );
  const accessories = items.filter(
    (item) =>
      !excludedIds.has(item.ItemId) &&
      isAccessory(item)
  );
  const placedIds = new Set(
    [...dresses, ...tops, ...bottoms, ...shoes, ...bags, ...accessories].map(
      (item) => item.ItemId
    )
  );

  return {
    dresses,
    tops,
    bottoms,
    shoes,
    bags,
    accessories,
    otherPieces: items.filter((item) => !placedIds.has(item.ItemId)),
  };
}
