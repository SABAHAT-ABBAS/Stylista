import type { ClothingItem } from '@/lib/api';

/** Shared category-to-slot mapping for outfit composition and suggestions. */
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
