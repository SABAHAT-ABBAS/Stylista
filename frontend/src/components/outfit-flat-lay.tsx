import { StyleSheet, Text, View } from 'react-native';

import { AuthenticatedClothingImage } from '@/components/authenticated-clothing-image';
import { authPalette } from '@/components/auth-ui';
import type { ClothingItem } from '@/lib/api';
import { arrangeOutfitItems } from '@/lib/outfit-composition';

function FlatLayPiece({
  item,
  token,
  height,
  width,
  compact,
  scale,
}: {
  item: ClothingItem;
  token: string;
  height: number;
  width: '100%' | '48%' | '56%' | '64%' | '32%';
  compact: boolean;
  scale: number;
}) {
  return (
    <View style={[styles.piece, { width }, compact && styles.pieceCompact]}>
      <View style={[styles.imageStage, { height }]}>
        <AuthenticatedClothingImage
          item={item}
          token={token}
          preferCutout={!compact}
          style={[styles.image, { transform: [{ scale }] }]}
        />
      </View>
      <Text numberOfLines={1} style={[styles.name, compact && styles.compactName]}>
        {item.ItemName || item.CategoryName}
      </Text>
      <Text numberOfLines={1} style={styles.categoryLabel}>
        {item.CategoryName}
      </Text>
    </View>
  );
}

export function OutfitFlatLay({
  items,
  token,
  compact = false,
  sizeAdjustments = {},
}: {
  items: ClothingItem[];
  token: string;
  compact?: boolean;
  sizeAdjustments?: Record<number, number>;
}) {
  const {
    dresses,
    tops,
    bottoms,
    shoes,
    bags,
    accessories,
    otherPieces,
  } = arrangeOutfitItems(items);
  const mainItems = dresses.length > 0 ? dresses : tops;
  const height = compact ? 130 : 215;
  const mainWidth: '48%' | '56%' | '64%' =
    mainItems.length > 1 ? '48%' : dresses.length > 0 ? '64%' : '56%';

  function renderPiece(
    item: ClothingItem,
    itemWidth: '100%' | '48%' | '56%' | '64%' | '32%',
    itemHeight = height
  ) {
    return (
      <FlatLayPiece
        compact={compact}
        height={itemHeight}
        item={item}
        key={item.ItemId}
        scale={sizeAdjustments[item.ItemId] ?? 1}
        token={token}
        width={itemWidth}
      />
    );
  }

  return (
    <View style={[styles.canvas, compact && styles.canvasCompact]}>
      <View style={styles.canvasHeader}>
        <Text style={styles.heading}>Your Styled Look</Text>
        <Text style={styles.pieceCount}>
          {items.length} {items.length === 1 ? 'piece' : 'pieces'}
        </Text>
      </View>
      {items.length === 0 ? (
        <Text style={styles.empty}>Your selected pieces will appear here.</Text>
      ) : (
        <View style={styles.composition}>
          <View style={styles.primaryRow}>
            {mainItems.map((item) => renderPiece(item, mainWidth))}
            {mainItems.length === 0 && bottoms.length > 0
              ? bottoms.slice(0, 1).map((item) =>
                  renderPiece(item, '56%', compact ? 145 : 230)
                )
              : null}
            {bottoms.length > 0 && mainItems.length > 0
              ? bottoms.slice(0, 1).map((item) =>
                  renderPiece(item, '32%', compact ? 120 : 180)
                )
              : null}
          </View>
          <View style={styles.accentRow}>
            {dresses.length > 0
              ? tops.map((item) =>
                  renderPiece(item, '48%', compact ? 105 : 155)
                )
              : null}
            {mainItems.length === 0
              ? bottoms.slice(1).map((item) => renderPiece(item, '48%'))
              : bottoms.slice(1).map((item) => renderPiece(item, '32%'))}
            {otherPieces.map((item) => renderPiece(item, '48%'))}
            {bags.map((item) => renderPiece(item, '32%', compact ? 82 : 112))}
            {accessories.map((item) =>
              renderPiece(item, '32%', compact ? 72 : 100)
            )}
            {shoes.map((item) =>
              renderPiece(item, '32%', compact ? 74 : 110)
            )}
          </View>
          <Text style={styles.caption}>
            Original wardrobe photos · arranged by clothing category
          </Text>
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  canvas: {
    backgroundColor: '#F0E8DF',
    borderRadius: 22,
    minHeight: 220,
    overflow: 'hidden',
    padding: 14,
  },
  canvasCompact: {
    minHeight: 165,
    padding: 10,
  },
  canvasHeader: {
    alignItems: 'baseline',
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 8,
  },
  heading: {
    color: authPalette.charcoal,
    fontSize: 13,
    fontWeight: '600',
    letterSpacing: 0.3,
  },
  pieceCount: {
    color: authPalette.muted,
    fontSize: 9,
  },
  empty: {
    color: authPalette.muted,
    fontSize: 13,
    marginVertical: 76,
    textAlign: 'center',
  },
  composition: {
    alignItems: 'center',
  },
  primaryRow: {
    alignItems: 'flex-end',
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'center',
    width: '100%',
  },
  accentRow: {
    alignItems: 'flex-end',
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'center',
    marginTop: 1,
    width: '100%',
  },
  piece: {
    alignItems: 'center',
    justifyContent: 'flex-end',
    paddingHorizontal: 2,
  },
  pieceCompact: {
    paddingHorizontal: 1,
  },
  imageStage: {
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'visible',
    width: '100%',
  },
  image: {
    height: '100%',
    width: '100%',
  },
  name: {
    color: authPalette.charcoal,
    fontSize: 10,
    fontWeight: '500',
    marginTop: 2,
    maxWidth: '100%',
  },
  compactName: {
    fontSize: 8,
  },
  categoryLabel: {
    color: authPalette.muted,
    fontSize: 8,
    marginTop: 1,
  },
  caption: {
    color: authPalette.muted,
    fontSize: 8,
    marginTop: 7,
    textAlign: 'center',
  },
});
