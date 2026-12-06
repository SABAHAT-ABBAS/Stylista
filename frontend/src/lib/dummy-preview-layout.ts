import type { ClothingItem } from '@/lib/api';

const BODY_HEIGHT = 1500;
const EXTRA_ROW_HEIGHT = 260;
const EXTRA_START = 1530;

export type DummyPreviewSlot =
  | 'cap'
  | 'scarf'
  | 'dupatta'
  | 'layer'
  | 'top'
  | 'longTop'
  | 'body'
  | 'bottom'
  | 'longBottom'
  | 'shoes'
  | 'bag'
  | 'watch'
  | 'jewelry'
  | 'accessory';

export interface DummyPreviewPlacement {
  item: ClothingItem;
  slot: DummyPreviewSlot | 'overflow';
  left: number;
  top: number;
  width: number;
  height: number;
  zIndex: number;
  rotation: number;
  overflow: boolean;
}

interface Template {
  slot: DummyPreviewSlot;
  left: number;
  top: number;
  width: number;
  height: number;
  zIndex: number;
  rotation?: number;
}

const TEMPLATES: Record<DummyPreviewSlot, Template> = {
  cap: { slot: 'cap', left: 390, top: 50, width: 220, height: 125, zIndex: 16 },
  scarf: { slot: 'scarf', left: 300, top: 185, width: 400, height: 310, zIndex: 13 },
  dupatta: { slot: 'dupatta', left: 225, top: 305, width: 265, height: 610, zIndex: 8, rotation: -8 },
  layer: { slot: 'layer', left: 225, top: 230, width: 550, height: 600, zIndex: 12 },
  top: { slot: 'top', left: 250, top: 255, width: 500, height: 410, zIndex: 11 },
  longTop: { slot: 'longTop', left: 270, top: 250, width: 460, height: 570, zIndex: 10 },
  body: { slot: 'body', left: 235, top: 245, width: 530, height: 785, zIndex: 9 },
  bottom: { slot: 'bottom', left: 205, top: 640, width: 590, height: 640, zIndex: 7 },
  longBottom: { slot: 'longBottom', left: 240, top: 680, width: 520, height: 570, zIndex: 8 },
  shoes: { slot: 'shoes', left: 310, top: 1275, width: 380, height: 165, zIndex: 11 },
  bag: { slot: 'bag', left: 715, top: 625, width: 215, height: 285, zIndex: 15 },
  watch: { slot: 'watch', left: 190, top: 725, width: 130, height: 135, zIndex: 17 },
  jewelry: { slot: 'jewelry', left: 395, top: 300, width: 210, height: 145, zIndex: 17 },
  accessory: { slot: 'accessory', left: 765, top: 430, width: 190, height: 210, zIndex: 17 },
};

function classify(item: ClothingItem): DummyPreviewSlot | null {
  const category = item.CategoryName.trim().toLowerCase();
  const description = `${category} ${item.ItemName ?? ''}`.toLowerCase();
  if (/\b(caps?|hats?|beanies?)\b/.test(description)) return 'cap';
  if (/\bdupatta(s)?\b/.test(description)) return 'dupatta';
  if (/\b(hijabs?|scarves|scarf|shawls?)\b/.test(description)) return 'scarf';
  if (/\b(shoes?|sneakers?|heels?|boots?|khussa(s)?|sandals?)\b/.test(description)) return 'shoes';
  if (/\b(bags?|purses?|handbags?|clutches|totes?)\b/.test(description)) return 'bag';
  if (/\b(watches|watch|wristwatches|wristwatch)\b/.test(description)) return 'watch';
  if (/\b(jewelry|jewellery|necklaces?|earrings?|bracelets?|rings?|bangles?)\b/.test(description)) return 'jewelry';
  if (/\b(jackets?|coats?|cardigans?|blazers?|outerwear|waistcoats?)\b/.test(description)) return 'layer';
  if (/\bshalwar kameez\b/.test(description)) return 'body';
  if (/\bsaree blouses?\b/.test(description)) return 'top';
  if (/\b(lehengas?|skirts?|petticoats?)\b/.test(description)) return 'longBottom';
  if (/\b(trousers?|pants?|jeans|bottoms|shalwar|pall?azzos?)\b/.test(description)) return 'bottom';
  if (/\b(dresses?|gowns?|sarees?|suits?)\b/.test(description)) return 'body';
  if (/\b(kurtis?|kameez|kurtas?|sherwanis?)\b/.test(description)) return 'longTop';
  if (/\b(saree blouses?|tops?|shirts?|blouses?)\b/.test(description)) return 'top';
  if (category === 'accessories') return 'accessory';
  return null;
}

function overflowPlacement(item: ClothingItem, index: number): DummyPreviewPlacement {
  const column = index % 2;
  const row = Math.floor(index / 2);
  return {
    item,
    slot: 'overflow',
    left: 20 + column * 500,
    top: EXTRA_START + row * EXTRA_ROW_HEIGHT,
    width: 460,
    height: 230,
    zIndex: 20,
    rotation: 0,
    overflow: true,
  };
}

export function layoutDummyPreview(items: ClothingItem[]): {
  placements: DummyPreviewPlacement[];
  height: number;
} {
  const usedSlots = new Set<DummyPreviewSlot>();
  const placements: DummyPreviewPlacement[] = [];
  let overflowIndex = 0;

  for (const item of items) {
    const slot = classify(item);
    if (!slot || usedSlots.has(slot)) {
      placements.push(overflowPlacement(item, overflowIndex));
      overflowIndex += 1;
      continue;
    }

    usedSlots.add(slot);
    const template = TEMPLATES[slot];
    placements.push({
      ...template,
      item,
      rotation: template.rotation ?? 0,
      overflow: false,
    });
  }

  const overflowRows = Math.ceil(overflowIndex / 2);
  return {
    placements,
    height: Math.max(BODY_HEIGHT, EXTRA_START + overflowRows * EXTRA_ROW_HEIGHT),
  };
}
