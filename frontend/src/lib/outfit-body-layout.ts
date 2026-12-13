import type { ClothingItem } from '@/lib/api';

/**
 * "Invisible mannequin" layout: places each garment where it is worn on a body.
 * Positions are percentages of a portrait canvas (width : height = 1 : 2).
 */
export type BodySlot =
  | 'hijab'
  | 'accessory'
  | 'layer'
  | 'scarf'
  | 'top'
  | 'longTop'
  | 'body'
  | 'bottom'
  | 'longBottom'
  | 'shoes'
  | 'dupatta'
  | 'bag';

const CATEGORY_SLOTS: Record<string, BodySlot> = {
  tops: 'top',
  'saree blouse': 'top',
  kurti: 'longTop',
  kameez: 'longTop',
  'kurta (men)': 'longTop',
  dresses: 'body',
  gown: 'body',
  saree: 'body',
  sherwani: 'body',
  suit: 'body',
  'shalwar kameez': 'body',
  bottoms: 'bottom',
  shalwar: 'bottom',
  palazzo: 'bottom',
  petticoat: 'bottom',
  lehenga: 'longBottom',
  outerwear: 'layer',
  waistcoat: 'layer',
  shoes: 'shoes',
  khussa: 'shoes',
  dupatta: 'dupatta',
  hijab: 'hijab',
  scarf: 'scarf',
  scarves: 'scarf',
  bags: 'bag',
  bag: 'bag',
  accessories: 'accessory',
  accessory: 'accessory',
};

export function slotFor(item: ClothingItem): BodySlot {
  const key = item.CategoryName.trim().toLowerCase();
  const itemName = (item.ItemName ?? '').trim().toLowerCase();
  const description = `${key} ${itemName}`;
  if (
    description.includes('hijab') ||
    description.includes('headscarf') ||
    description.includes('headwear')
  ) {
    return 'hijab';
  }
  if (/\b(muffler|scarf|stole|shawl)\b/.test(description)) {
    return 'scarf';
  }
  if (
    (key === 'tops' || key === 'top') &&
    /\b(sweater|cardigan|jacket|coat|blazer|overshirt|hoodie|shrug|vest|sweatshirt)\b/
      .test(itemName)
  ) {
    return 'layer';
  }
  if (CATEGORY_SLOTS[key]) {
    return CATEGORY_SLOTS[key];
  }
  const text = description;
  if (text.includes('shoe') || text.includes('sneaker') || text.includes('heel')) return 'shoes';
  if (text.includes('jean') || text.includes('trouser') || text.includes('skirt')) return 'bottom';
  if (
    text.includes('jacket') ||
    text.includes('coat') ||
    text.includes('cardigan') ||
    text.includes('sweater') ||
    text.includes('blazer') ||
    text.includes('hoodie') ||
    text.includes('shrug') ||
    text.includes('vest') ||
    text.includes('sweatshirt')
  ) return 'layer';
  if (text.includes('dress') || text.includes('gown')) return 'body';
  if (text.includes('bag')) return 'bag';
  return 'top';
}

export interface PixelPiece {
  item: ClothingItem;
  slot: BodySlot;
  x: number;
  y: number;
  width: number;
  height: number;
  zIndex: number;
}

// Typical garment LENGTH as a fraction of a figure's height (sizing by length,
// not width, keeps a flat-laid cardigan with spread sleeves in proportion), plus
// the widest it may get as a fraction of the canvas width, and fallback shapes
// used until the real photo has loaded.
const LENGTH: Record<BodySlot, number> = {
  hijab: 0.22, scarf: 0.18, top: 0.3, longTop: 0.44, body: 0.72, bottom: 0.5, longBottom: 0.5,
  layer: 0.33, shoes: 0.07, dupatta: 0.5, bag: 0.15, accessory: 0.06,
};
const MAX_WIDTH: Record<BodySlot, number> = {
  hijab: 0.46, scarf: 0.52, top: 0.74, longTop: 0.74, body: 0.8, bottom: 0.6, longBottom: 0.8,
  layer: 0.9, shoes: 0.42, dupatta: 0.34, bag: 0.3, accessory: 0.2,
};
const DEFAULT_ASPECT: Record<BodySlot, number> = {
  hijab: 0.7, scarf: 1.8, top: 1, longTop: 0.72, body: 0.42, bottom: 0.45, longBottom: 0.7,
  layer: 0.9, shoes: 2, dupatta: 0.45, bag: 1, accessory: 1,
};
const Z: Record<BodySlot, number> = {
  shoes: 1, bottom: 2, longBottom: 2, dupatta: 3, body: 4, longTop: 5, top: 5,
  layer: 6, hijab: 7, scarf: 8, bag: 9, accessory: 10,
};

/**
 * Stack garments like an invisible mannequin using each photo's real
 * proportions: hijab around the face, tops over the waistband, kurtis over the
 * shalwar, dupatta hanging behind one shoulder, shoes at the hem. The whole
 * look is then scaled to fit the canvas.
 */
export function layoutOnBody(
  items: ClothingItem[],
  canvasWidth: number,
  canvasHeight: number,
  aspects: Record<number, number> = {}
): { placed: PixelPiece[]; extras: ClothingItem[] } {
  const bySlot = new Map<BodySlot, ClothingItem>();
  const extras: ClothingItem[] = [];
  for (const item of items) {
    const slot = slotFor(item);
    if (bySlot.has(slot)) extras.push(item);
    else bySlot.set(slot, item);
  }

  // Work in "figure units": figure height F, canvas width F / 2.
  const F = 1000;
  const W = F / 2;
  const size = (slot: BodySlot) => {
    const item = bySlot.get(slot)!;
    const aspect = aspects[item.ItemId] || DEFAULT_ASPECT[slot];
    let height = LENGTH[slot] * F;
    let width = height * aspect;
    const cap = MAX_WIDTH[slot] * W;
    if (width > cap) {
      width = cap;
      height = width / aspect;
    }
    return { width, height };
  };

  type Box = { slot: BodySlot; y: number; width: number; height: number; xOffset?: number };
  const boxes: Box[] = [];
  let torsoTop = 0;
  if (bySlot.has('hijab')) {
    // Sized by face/shoulder width; a long flowing hijab simply drapes lower.
    const item = bySlot.get('hijab')!;
    const aspect = aspects[item.ItemId] || DEFAULT_ASPECT.hijab;
    const width = 0.36 * W;
    const height = Math.min(width / aspect, 0.36 * F);
    boxes.push({ slot: 'hijab', y: 0, width, height });
    torsoTop = Math.min(height * 0.6, width * 0.95); // shoulders start at the chin
  }
  if (bySlot.has('scarf')) {
    const s = size('scarf');
    boxes.push({ slot: 'scarf', y: torsoTop + 0.08 * F, ...s });
  }
  // An outer layer worn on its own (cardigan, jacket) acts as the top.
  if (bySlot.has('layer') && !bySlot.has('top') && !bySlot.has('longTop') && !bySlot.has('body')) {
    bySlot.set('top', bySlot.get('layer')!);
    bySlot.delete('layer');
  }
  let y = torsoTop;
  let torsoHeight = 0;

  if (bySlot.has('body')) {
    const s = size('body');
    boxes.push({ slot: 'body', y, ...s });
    torsoHeight = s.height * 0.45;
    // A long kameez / gown with churidar, shalwar or jeans: the trousers show
    // below the hem, so stack them under the body piece.
    const lower: BodySlot | null = bySlot.has('bottom')
      ? 'bottom'
      : bySlot.has('longBottom')
        ? 'longBottom'
        : null;
    if (lower) {
      const b = size(lower);
      const start = y + s.height * 0.62;
      boxes.push({ slot: lower, y: start, ...b });
      y = Math.max(y + s.height, start + b.height);
    } else {
      y += s.height;
    }
  } else {
    const torsoSlot: BodySlot | null = bySlot.has('longTop')
      ? 'longTop'
      : bySlot.has('top')
        ? 'top'
        : null;
    if (torsoSlot) {
      const s = size(torsoSlot);
      boxes.push({ slot: torsoSlot, y, ...s });
      torsoHeight = s.height;
      y += s.height * (torsoSlot === 'longTop' ? 0.66 : 0.88);
    }
    const lower: BodySlot | null = bySlot.has('longBottom')
      ? 'longBottom'
      : bySlot.has('bottom')
        ? 'bottom'
        : null;
    if (lower) {
      const s = size(lower);
      boxes.push({ slot: lower, y, ...s });
      y += s.height;
    }
  }
  if (bySlot.has('shoes')) {
    const s = size('shoes');
    boxes.push({ slot: 'shoes', y: y - s.height * 0.2, ...s });
    y += s.height * 0.8;
  }
  if (bySlot.has('layer')) {
    const s = size('layer');
    boxes.push({ slot: 'layer', y: torsoTop - 0.01 * F, ...s });
  }
  if (bySlot.has('dupatta')) {
    // Hangs behind one shoulder, peeking out at the side.
    const s = size('dupatta');
    boxes.push({ slot: 'dupatta', y: torsoTop + 0.02 * F, ...s, xOffset: 0.27 * W });
  }
  if (bySlot.has('bag')) {
    const s = size('bag');
    boxes.push({ slot: 'bag', y: torsoTop + Math.max(torsoHeight, 0.25 * F) * 0.6, ...s, xOffset: 0.36 * W });
  }
  if (bySlot.has('accessory')) {
    const s = size('accessory');
    boxes.push({ slot: 'accessory', y: torsoTop + 0.01 * F, ...s });
  }

  // Fit the whole figure (height and width) into the canvas.
  const minY = Math.min(0, ...boxes.map((b) => b.y));
  const maxY = Math.max(1, ...boxes.map((b) => b.y + b.height));
  const halfWidth = Math.max(
    1,
    ...boxes.map((b) => Math.abs(b.xOffset ?? 0) + b.width / 2)
  );
  const scale = Math.min(
    (canvasHeight * 0.92) / (maxY - minY),
    (canvasWidth * 0.96) / (2 * halfWidth)
  );
  const offsetY = (canvasHeight - (maxY - minY) * scale) / 2 - minY * scale;

  const placed = boxes.map((box) => {
    const width = box.width * scale;
    const height = box.height * scale;
    return {
      item: bySlot.get(box.slot)!,
      slot: box.slot,
      x: (canvasWidth - width) / 2 + (box.xOffset ?? 0) * scale,
      y: offsetY + box.y * scale,
      width,
      height,
      zIndex: Z[box.slot],
    };
  });
  return { placed, extras };
}
