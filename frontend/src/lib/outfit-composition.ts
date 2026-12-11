import type { ClothingItem, StyledLookVariation } from '@/lib/api';
import { slotFor } from '@/lib/outfit-body-layout';

export interface FlatLayPosition {
  item: ClothingItem;
  left: number;
  top: number;
  width: number;
  height: number;
  zIndex: number;
}

export function availableStyledLookVariations(items: ClothingItem[]): StyledLookVariation[] {
  const slots = items.map((item) => slotFor(item));
  const hasBody = slots.includes('body');
  const hasTop = slots.includes('top') || slots.includes('longTop');
  const hasBottom = slots.includes('bottom') || slots.includes('longBottom');
  const hasLayer = slots.includes('layer');
  const hasBase = hasBody || hasTop;
  const hasOpenableLayer = items.some((item) => {
    if (slotFor(item) !== 'layer') {
      return false;
    }
    const description = `${item.CategoryName} ${item.ItemName ?? ''}`.toLowerCase();
    return (
      !/\b(sweater|pullover)\b/.test(description) &&
      /\b(outerwear|jacket|coat|cardigan|overshirt|button[- ]?down)\b/.test(description)
    );
  }) || (
    !hasLayer &&
    slots.filter((slot) => slot === 'top' || slot === 'longTop').length > 1 &&
    items.some((item) => /\bbutton[- ]?down\b/i.test(item.ItemName ?? ''))
  );
  const variations: StyledLookVariation[] = ['editorial'];

  if (hasBase && hasLayer) {
    variations.push('layered');
  }
  if (hasBase && hasOpenableLayer) {
    variations.push('open');
  }
  if (slots.includes('top') && hasBottom) {
    variations.push('front-tuck');
  }
  return variations;
}

export function layoutFlatLay(
  items: ClothingItem[],
  variation: StyledLookVariation = 'editorial',
): FlatLayPosition[] {
  const slots = items.map((item) => ({ item, slot: slotFor(item) }));
  const body = slots.find((entry) => entry.slot === 'body');
  const regularLayer = slots.find((entry) => entry.slot === 'layer');
  const openTopLayer =
    variation === 'open' && !regularLayer
      ? slots.find(
          (entry) =>
            entry.slot === 'top' &&
            /\bbutton[- ]?down\b/i.test(entry.item.ItemName ?? '') &&
            slots.some(
              (candidate) =>
                candidate.slot === 'top' && candidate.item.ItemId !== entry.item.ItemId,
            ),
        )
      : undefined;
  const top = body
    ? undefined
    : slots.find(
        (entry) =>
          (entry.slot === 'top' || entry.slot === 'longTop') &&
          entry.item.ItemId !== openTopLayer?.item.ItemId,
      );
  const bottom = body
    ? undefined
    : slots.find((entry) => entry.slot === 'bottom' || entry.slot === 'longBottom');
  const layer = (body || top) ? regularLayer ?? openTopLayer : undefined;
  const hasMainGarment = Boolean(body || top || bottom);
  const hijab = hasMainGarment
    ? slots.find((entry) => entry.slot === 'hijab')
    : undefined;
  const scarf = hasMainGarment
    ? slots.find((entry) => entry.slot === 'scarf')
    : undefined;
  const primaryIds = new Set(
    [body, top, bottom, layer, hijab, scarf]
      .filter((entry) => entry !== undefined)
      .map((entry) => entry.item.ItemId),
  );
  const side = slots.filter((entry) => !primaryIds.has(entry.item.ItemId));
  const positions: FlatLayPosition[] = [];

  if (body) {
    positions.push({
      item: body.item,
      left: 3,
      top: 3,
      width: 60,
      height: 94,
      zIndex: 1,
    });
  } else if (top && bottom) {
    positions.push(
      {
        item: bottom.item,
        left: 7,
        top: variation === 'front-tuck' ? 39 : 44,
        width: 54,
        height: variation === 'front-tuck' ? 58 : 53,
        zIndex: variation === 'front-tuck' ? 3 : 1,
      },
      {
        item: top.item,
        left: 3,
        top: 3,
        width: 60,
        height: variation === 'front-tuck' ? 51 : 54,
        zIndex: 2,
      }
    );
  } else if (top || bottom) {
    const main = top ?? bottom!;
    positions.push({
      item: main.item,
      left: 3,
      top: 3,
      width: 60,
      height: 94,
      zIndex: 1,
    });
  }

  if (layer) {
    positions.push({
      item: layer.item,
      left: variation === 'editorial' ? 4 : 2,
      top: variation === 'editorial' ? 8 : 2,
      width: variation === 'open' ? 64 : variation === 'editorial' ? 56 : 60,
      height: variation === 'editorial' ? 50 : 57,
      zIndex: 4,
    });
  }

  if (hijab) {
    positions.push({
      item: hijab.item,
      left: 18,
      top: 0,
      width: 30,
      height: 30,
      zIndex: 6,
    });
  }
  if (scarf) {
    positions.push({
      item: scarf.item,
      left: 20,
      top: 14,
      width: 26,
      height: 18,
      zIndex: 7,
    });
  }

  if (positions.length === 0 && side.length > 0) {
    const main = side.shift()!;
    positions.push({
      item: main.item,
      left: 3,
      top: 3,
      width: 60,
      height: 94,
      zIndex: 1,
    });
  }

  const sideHeight = 94 / Math.max(side.length, 1);
  side.forEach(({ item }, index) => {
    positions.push({
      item,
      left: 69,
      top: 3 + sideHeight * index,
      width: 28,
      height: sideHeight,
      zIndex: 3 + index,
    });
  });

  return positions;
}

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
