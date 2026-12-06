import { useMemo, useState } from 'react';
import {
  StyleSheet,
  Text,
  View,
  type LayoutChangeEvent,
  type ViewStyle,
} from 'react-native';

import { AuthenticatedClothingImage } from '@/components/authenticated-clothing-image';
import { authPalette } from '@/components/auth-ui';
import type { ClothingItem } from '@/lib/api';
import {
  layoutDummyPreview,
} from '@/lib/dummy-preview-layout';

function DummyDressForm({
  scale,
  outline = false,
}: {
  scale: number;
  outline?: boolean;
}) {
  function shape(
    left: number,
    top: number,
    width: number,
    height: number,
    style: ViewStyle = {},
  ): ViewStyle {
    const shapeStyle: ViewStyle = {
      ...style,
      ...(typeof style.borderRadius === 'number'
        ? { borderRadius: style.borderRadius * scale }
        : {}),
      ...(outline
        ? {
            backgroundColor: 'transparent',
            borderColor: '#7F8886',
            borderWidth: 1.5,
          }
        : {}),
    };

    return {
      left: left * scale,
      top: top * scale,
      width: width * scale,
      height: height * scale,
      position: 'absolute',
      ...shapeStyle,
    };
  }

  return (
    <View
      pointerEvents="none"
      style={[
        StyleSheet.absoluteFill,
        { zIndex: outline ? 30 : 0 },
      ]}
    >
      <View style={shape(484, 1300, 32, 132, styles.standPole)} />
      <View style={shape(355, 1420, 290, 35, styles.standBase)} />
      <View style={shape(235, 320, 66, 420, styles.formArm)} />
      <View style={shape(699, 320, 66, 420, styles.formArm)} />
      <View style={shape(452, 95, 96, 155, styles.formNeck)} />
      <View style={shape(295, 205, 410, 145, styles.formShoulders)} />
      <View style={shape(337, 285, 326, 395, styles.formTorso)} />
      <View style={shape(310, 610, 380, 205, styles.formHips)} />
      <View style={shape(345, 760, 132, 525, styles.formLeg)} />
      <View style={shape(523, 760, 132, 525, styles.formLeg)} />
      <View style={shape(354, 1270, 150, 46, styles.formFoot)} />
      <View style={shape(496, 1270, 150, 46, styles.formFoot)} />
    </View>
  );
}

export function DummyOutfitComposition({
  items,
  token,
}: {
  items: ClothingItem[];
  token: string;
}) {
  const [canvasWidth, setCanvasWidth] = useState(0);
  const layout = useMemo(() => layoutDummyPreview(items), [items]);
  const scale = canvasWidth / 1000;
  const canvasHeight = layout.height * scale;

  function onCanvasLayout(event: LayoutChangeEvent): void {
    setCanvasWidth(event.nativeEvent.layout.width);
  }

  return (
    <View style={styles.card}>
      <View style={styles.heading}>
        <View>
          <Text style={styles.kicker}>2D LAYERED COMPOSITION</Text>
          <Text style={styles.title}>Your outfit on a display form</Text>
        </View>
        <Text style={styles.count}>{items.length} pieces</Text>
      </View>
      <Text style={styles.description}>
        Original wardrobe photos and available cutouts are arranged by clothing
        category. This is a 2D styling preview, not realistic garment fitting.
      </Text>

      <View
        accessibilityLabel="Headless tailor's display form with selected outfit pieces"
        onLayout={onCanvasLayout}
        style={[
          styles.canvas,
          { aspectRatio: 1000 / layout.height },
          canvasWidth > 0 ? { height: canvasHeight } : null,
        ]}
      >
        {scale > 0 ? (
          <>
            <DummyDressForm scale={scale} />
            {layout.placements.map((piece) => {
              const placement: ViewStyle = {
                left: piece.left * scale,
                top: piece.top * scale,
                width: piece.width * scale,
                height: piece.height * scale,
                zIndex: piece.zIndex,
                position: 'absolute',
                transform: [{ rotate: `${piece.rotation}deg` }],
              };
              return (
                <View
                  key={piece.item.ItemId}
                  style={[
                    placement,
                    piece.overflow ? styles.overflowTile : styles.garmentLayer,
                  ]}
                >
                  {piece.overflow ? (
                    <View style={styles.overflowContents}>
                      <AuthenticatedClothingImage
                        align="center"
                        item={piece.item}
                        preferCutout
                        style={styles.overflowImage}
                        token={token}
                      />
                      <View style={styles.overflowDetails}>
                        <Text numberOfLines={2} style={styles.overflowName}>
                          {piece.item.ItemName || piece.item.CategoryName}
                        </Text>
                        <Text numberOfLines={1} style={styles.overflowCategory}>
                          {piece.item.CategoryName}
                        </Text>
                      </View>
                    </View>
                  ) : (
                    <AuthenticatedClothingImage
                      align="center"
                      item={piece.item}
                      preferCutout
                      style={styles.garmentImage}
                      token={token}
                    />
                  )}
                </View>
              );
            })}
            <DummyDressForm outline scale={scale} />
          </>
        ) : null}
      </View>
      {items.length === 0 ? (
        <View style={styles.emptyState}>
          <Text style={styles.emptyTitle}>
            Add selected pieces to style them on the form.
          </Text>
        </View>
      ) : null}

      <View style={styles.disclosure}>
        <Text style={styles.disclosureTitle}>About this preview</Text>
        <Text style={styles.disclosureText}>
          The form is a neutral, headless illustration. Selected garment images
          are resized, positioned and layered over it; fabric is not warped to
          body geometry. Duplicate or unclassified pieces are shown in the tray
          below the form so nothing is silently dropped.
        </Text>
        <Text style={styles.disclosureText}>
          Each selected item remains listed below, including items without an
          available image.
        </Text>
      </View>

      <View style={styles.itemList}>
        <Text style={styles.itemListTitle}>Included items ({items.length})</Text>
        {items.map((item) => (
          <View key={item.ItemId} style={styles.itemRow}>
            <Text style={styles.itemName}>
              {item.ItemName || item.CategoryName}
            </Text>
            <Text style={styles.itemCategory}>{item.CategoryName}</Text>
          </View>
        ))}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: '#FFFFFF',
    borderColor: '#E8DED4',
    borderRadius: 18,
    borderWidth: 1,
    gap: 14,
    padding: 14,
  },
  heading: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  kicker: {
    color: authPalette.rose,
    fontSize: 9,
    fontWeight: '700',
    letterSpacing: 0.9,
  },
  title: {
    color: authPalette.charcoal,
    fontSize: 17,
    fontWeight: '700',
    marginTop: 4,
  },
  count: {
    backgroundColor: '#F6EFE8',
    borderRadius: 20,
    color: authPalette.charcoal,
    fontSize: 11,
    fontWeight: '700',
    overflow: 'hidden',
    paddingHorizontal: 10,
    paddingVertical: 6,
  },
  description: {
    color: authPalette.muted,
    fontSize: 12,
    lineHeight: 18,
  },
  canvas: {
    alignSelf: 'center',
    backgroundColor: '#F0E8DE',
    borderColor: '#E4D9CD',
    borderRadius: 16,
    borderWidth: 1,
    overflow: 'hidden',
    position: 'relative',
    width: '100%',
  },
  standPole: {
    backgroundColor: '#817B73',
    borderRadius: 10,
  },
  standBase: {
    backgroundColor: '#817B73',
    borderRadius: 24,
  },
  formArm: {
    backgroundColor: '#B9BBBA',
    borderRadius: 32,
  },
  formNeck: {
    backgroundColor: '#B9BBBA',
    borderRadius: 12,
  },
  formShoulders: {
    backgroundColor: '#B9BBBA',
    borderRadius: 75,
  },
  formTorso: {
    backgroundColor: '#B9BBBA',
    borderRadius: 74,
  },
  formHips: {
    backgroundColor: '#B9BBBA',
    borderRadius: 88,
  },
  formLeg: {
    backgroundColor: '#B9BBBA',
    borderRadius: 44,
  },
  formFoot: {
    backgroundColor: '#B9BBBA',
    borderRadius: 18,
  },
  garmentLayer: {
    backgroundColor: 'transparent',
  },
  garmentImage: {
    backgroundColor: 'transparent',
    height: '100%',
    width: '100%',
  },
  overflowTile: {
    backgroundColor: '#FFFCF8',
    borderColor: '#D8C9B9',
    borderRadius: 12,
    borderWidth: 1,
    padding: 8,
  },
  overflowContents: {
    alignItems: 'center',
    flex: 1,
    flexDirection: 'row',
    gap: 8,
  },
  overflowImage: {
    backgroundColor: 'transparent',
    height: '100%',
    width: '38%',
  },
  overflowDetails: {
    flex: 1,
    gap: 5,
  },
  overflowName: {
    color: authPalette.charcoal,
    fontSize: 12,
    fontWeight: '700',
  },
  overflowCategory: {
    color: authPalette.muted,
    fontSize: 10,
  },
  emptyState: {
    alignItems: 'center',
    backgroundColor: '#F8F3ED',
    borderRadius: 14,
    padding: 30,
  },
  emptyTitle: {
    color: authPalette.muted,
    fontSize: 13,
  },
  disclosure: {
    backgroundColor: '#F8F3ED',
    borderRadius: 12,
    gap: 6,
    padding: 12,
  },
  disclosureTitle: {
    color: authPalette.charcoal,
    fontSize: 12,
    fontWeight: '700',
  },
  disclosureText: {
    color: authPalette.muted,
    fontSize: 11,
    lineHeight: 17,
  },
  itemList: {
    borderTopColor: '#F0E8DF',
    borderTopWidth: 1,
    gap: 8,
    paddingTop: 12,
  },
  itemListTitle: {
    color: authPalette.charcoal,
    fontSize: 12,
    fontWeight: '700',
  },
  itemRow: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  itemName: {
    color: authPalette.charcoal,
    flex: 1,
    fontSize: 11,
    fontWeight: '600',
  },
  itemCategory: {
    color: authPalette.muted,
    fontSize: 10,
    marginLeft: 8,
  },
});
