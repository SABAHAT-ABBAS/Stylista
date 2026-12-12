import { File, Paths } from 'expo-file-system';
import { useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Image,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';

import { AuthenticatedClothingImage } from '@/components/authenticated-clothing-image';
import { DummyOutfitComposition } from '@/components/dummy-outfit-composition';
import { authPalette } from '@/components/auth-ui';
import { availableStyledLookVariations, layoutFlatLay } from '@/lib/outfit-composition';
import { createStyledLook, type ClothingItem, type StyledLookVariation } from '@/lib/api';

type PreviewMode = 'board' | 'mannequin';

const VARIATION_LABELS: Record<StyledLookVariation, string> = {
  editorial: 'Editorial',
  layered: 'Layered',
  open: 'Open',
  'front-tuck': 'Front tuck',
};

// One Board flat-lay render at a time so local backend cutouts stay responsive.
let styledLookQueue: Promise<unknown> = Promise.resolve();
function queueStyledLook<T>(task: () => Promise<T>): Promise<T> {
  const next = styledLookQueue.then(task, task);
  styledLookQueue = next.catch(() => undefined);
  return next;
}

async function downloadProtectedImage(
  imageUrl: string,
  cachePrefix: string,
  fallbackName: string,
  token: string,
): Promise<string> {
  const name = imageUrl.split('/').pop() ?? fallbackName;
  const target = new File(Paths.cache, `${cachePrefix}-${name}`);
  const file = target.exists
    ? target
    : await File.downloadFileAsync(imageUrl, target, {
        headers: { Authorization: `Bearer ${token}` },
        idempotent: true,
      });
  return file.uri;
}

export function OutfitFlatLay({
  items,
  token,
  compact = false,
  previewFrame = false,
  enableVariations = false,
  boardOnly = false,
  sizeAdjustments = {},
}: {
  items: ClothingItem[];
  token: string;
  compact?: boolean;
  previewFrame?: boolean;
  enableVariations?: boolean;
  boardOnly?: boolean;
  sizeAdjustments?: Record<number, number>;
}) {
  const [boardUri, setBoardUri] = useState<string | null>(null);
  const [boardKey, setBoardKey] = useState('');
  const [boardFailedKey, setBoardFailedKey] = useState('');
  const [retryCount, setRetryCount] = useState(0);
  const [view, setView] = useState<PreviewMode>('board');
  const [selectedVariation, setSelectedVariation] =
    useState<StyledLookVariation>('editorial');

  const itemsKey = items
    .map((item) => item.ItemId)
    .sort((a, b) => a - b)
    .join(',');

  const variationOptions = availableStyledLookVariations(items);
  const viewOptions: PreviewMode[] = boardOnly
    ? ['board']
    : ['board', 'mannequin'];
  const variation = variationOptions.includes(selectedVariation)
    ? selectedVariation
    : 'editorial';
  const boardRequestKey = `${variation}:${itemsKey}`;
  const boardReady = Boolean(boardUri) && boardKey === boardRequestKey;
  const boardLoading =
    view === 'board' && !boardReady && boardFailedKey !== boardRequestKey;
  const boardFailed =
    view === 'board' && !boardReady && boardFailedKey === boardRequestKey;

  useEffect(() => {
    let active = true;
    if (!token || items.length === 0 || view !== 'board') return undefined;
    const ids = items.map((item) => item.ItemId);
    const key = `${variation}:${ids
      .slice()
      .sort((a, b) => a - b)
      .join(',')}`;
    queueStyledLook(() =>
      active ? createStyledLook(token, ids, 'board', variation) : Promise.reject(new Error('skipped')),
    )
      .then(async (result) => {
        const uri = await downloadProtectedImage(
          result.image_url,
          `styled-look-${retryCount}`,
          `${itemsKey}.jpg`,
          token,
        );
        if (active) {
          setBoardUri(uri);
          setBoardKey(key);
        }
      })
      .catch(() => {
        if (active) setBoardFailedKey(key);
      });
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token, itemsKey, retryCount, variation, view]);

  const boardAspectRatio = 900 / 1200;
  const localLayout = layoutFlatLay(items, variation);

  return (
    <View
      style={[
        styles.canvas,
        previewFrame ? styles.canvasPreviewFrame : compact && styles.canvasCompact,
      ]}
    >
      {!previewFrame ? (
        <View style={styles.canvasHeader}>
          <Text style={styles.heading}>Your Styled Look</Text>
          <View style={styles.viewToggle}>
            {viewOptions.map((option) => (
              <Pressable
                accessibilityRole="button"
                accessibilityState={{ selected: view === option }}
                key={option}
                onPress={() => setView(option)}
                style={[styles.viewChip, view === option && styles.viewChipActive]}
              >
                <Text
                  style={[
                    styles.viewChipText,
                    view === option && styles.viewChipTextActive,
                  ]}
                >
                  {option === 'board' ? 'Board' : 'Dress form'}
                </Text>
              </Pressable>
            ))}
          </View>
        </View>
      ) : null}

      {items.length === 0 ? (
        <Text style={styles.empty}>Your selected pieces will appear here.</Text>
      ) : view === 'board' ? (
        <View style={[styles.composition, previewFrame && styles.compositionPreviewFrame]}>
          <View style={styles.stageRow}>
            <View
              style={[
                styles.stage,
                previewFrame && styles.stagePreviewFrame,
              ]}
            >
              {boardReady && boardUri ? (
                <Image
                  accessibilityLabel="Your flat-lay outfit board"
                  onError={() => {
                    setBoardUri((current) => current === boardUri ? null : current);
                    if (boardKey === boardRequestKey) {
                      setBoardKey('');
                      setBoardFailedKey(boardRequestKey);
                    } else {
                      setBoardKey((current) => current === boardKey ? '' : current);
                    }
                  }}
                  resizeMode="contain"
                  source={{ uri: boardUri }}
                  style={
                    previewFrame
                      ? styles.boardImagePreviewFrame
                      : [styles.boardImage, { aspectRatio: boardAspectRatio }]
                  }
                />
              ) : null}
              {!boardReady ? (
                <View
                  accessibilityLabel="Local flat-lay outfit preview"
                  style={[
                    previewFrame
                      ? styles.localBoardPreviewFrame
                      : [styles.localBoard, { aspectRatio: boardAspectRatio }],
                    boardLoading && styles.dimmed,
                  ]}
                >
                  {localLayout.map((position) => (
                    <View
                      key={position.item.ItemId}
                      style={[
                        styles.localPiece,
                        {
                          left: `${position.left}%`,
                          top: `${position.top}%`,
                          width: `${position.width}%`,
                          height: `${position.height}%`,
                          zIndex: position.zIndex,
                          transform: [{ scale: sizeAdjustments[position.item.ItemId] ?? 1 }],
                        },
                      ]}
                    >
                      <AuthenticatedClothingImage
                        cutoutOnly
                        item={position.item}
                        preferCutout
                        style={styles.localImage}
                        token={token}
                      />
                    </View>
                  ))}
                </View>
              ) : null}
              {boardLoading ? (
                <View
                  accessibilityLiveRegion="polite"
                  pointerEvents="none"
                  style={styles.loadingOverlay}
                >
                  <View style={styles.loadingCard}>
                    <ActivityIndicator
                      color={authPalette.charcoal}
                      size={compact ? 'small' : 'large'}
                    />
                    <Text style={[styles.loadingTitle, compact && styles.loadingTitleCompact]}>
                      Styling your look…
                    </Text>
                    {!compact ? (
                      <Text style={styles.loadingHint}>This takes a few seconds the first time.</Text>
                    ) : null}
                  </View>
                </View>
              ) : null}
            </View>
          </View>
          {enableVariations && variationOptions.length > 1 ? (
            <ScrollView
              accessibilityLabel="Choose a styling variation"
              contentContainerStyle={styles.variationSelector}
              horizontal
              nestedScrollEnabled
              showsHorizontalScrollIndicator
              style={styles.variationScroll}
            >
              <Text style={styles.variationHeading}>STYLE</Text>
              {variationOptions.map((option, index) => (
                  <Pressable
                    accessibilityRole="button"
                    accessibilityState={{ selected: option === variation }}
                    key={option}
                    onPress={() => setSelectedVariation(option)}
                    style={[
                      styles.variationOption,
                      option === variation && styles.variationOptionActive,
                    ]}
                  >
                    <Text
                      style={[
                        styles.variationNumber,
                        option === variation && styles.variationTextActive,
                      ]}
                    >
                      {index + 1}
                    </Text>
                    <Text
                      style={[
                        styles.variationText,
                        option === variation && styles.variationTextActive,
                      ]}
                    >
                      {VARIATION_LABELS[option]}
                    </Text>
                  </Pressable>
              ))}
            </ScrollView>
          ) : null}
          {!previewFrame && !boardLoading && (boardFailed || !compact) ? (
            <View style={styles.captionContainer}>
              <Text style={[styles.caption, compact && styles.compactCaption]}>
                {boardFailed
                  ? 'Could not render the saved board. Showing a local flat-lay preview.'
                  : `${items.length} ${items.length === 1 ? 'piece' : 'pieces'} · a 2D composition, not a garment transformation`}
              </Text>
              {boardFailed ? (
                <Pressable
                  accessibilityRole="button"
                  onPress={() => {
                    setBoardFailedKey('');
                    setRetryCount((count) => count + 1);
                  }}
                  style={styles.retryButton}
                >
                  <Text style={styles.retryText}>Try board again</Text>
                </Pressable>
              ) : null}
            </View>
          ) : null}
        </View>
      ) : (
        <View style={styles.formView}>
          <DummyOutfitComposition embedded items={items} token={token} />
          {!compact ? (
            <Text style={styles.formCaption}>
              Your pieces styled on a headless dress form — a 2D preview, not a realistic fitting.
            </Text>
          ) : null}
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  canvas: {
    backgroundColor: authPalette.butter,
    borderColor: authPalette.sage,
    borderWidth: 1.5,
    borderRadius: 22,
    minHeight: 220,
    overflow: 'hidden',
    padding: 14,
  },
  canvasCompact: {
    minHeight: 165,
    padding: 10,
  },
  canvasPreviewFrame: {
    alignSelf: 'stretch',
    backgroundColor: 'transparent',
    borderRadius: 0,
    flex: 1,
    height: '100%',
    minHeight: 0,
    overflow: 'visible',
    padding: 0,
    width: '100%',
  },
  canvasHeader: {
    alignItems: 'center',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
    justifyContent: 'space-between',
    marginBottom: 8,
    width: '100%',
  },
  viewToggle: {
    backgroundColor: 'rgba(255,254,247,0.7)',
    borderRadius: 14,
    flexDirection: 'row',
    flexShrink: 0,
    padding: 2,
  },
  viewChip: {
    borderRadius: 12,
    paddingHorizontal: 10,
    paddingVertical: 4,
  },
  viewChipActive: {
    backgroundColor: authPalette.charcoal,
  },
  viewChipText: {
    color: authPalette.muted,
    fontSize: 11,
    fontWeight: '600',
  },
  viewChipTextActive: {
    color: authPalette.white,
  },
  heading: {
    color: authPalette.charcoal,
    flexShrink: 1,
    fontSize: 13,
    fontWeight: '600',
    letterSpacing: 0.3,
  },
  empty: {
    color: authPalette.muted,
    fontSize: 13,
    marginVertical: 76,
    textAlign: 'center',
  },
  composition: {
    alignItems: 'center',
    width: '100%',
  },
  compositionPreviewFrame: {
    flex: 1,
    height: '100%',
  },
  stageRow: {
    alignItems: 'stretch',
    flexDirection: 'row',
    gap: 8,
    width: '100%',
  },
  stage: {
    alignItems: 'center',
    position: 'relative',
    width: '100%',
  },
  stageWithVariations: {
    flex: 1,
    minWidth: 0,
    width: 'auto',
  },
  stagePreviewFrame: {
    flex: 1,
    height: '100%',
  },
  dimmed: {
    opacity: 0.35,
  },
  loadingOverlay: {
    alignItems: 'center',
    bottom: 0,
    justifyContent: 'center',
    left: 0,
    position: 'absolute',
    right: 0,
    top: 0,
  },
  loadingCard: {
    alignItems: 'center',
    backgroundColor: 'rgba(255,254,247,0.92)',
    borderRadius: 16,
    gap: 8,
    paddingHorizontal: 18,
    paddingVertical: 14,
  },
  loadingTitle: {
    color: authPalette.charcoal,
    fontSize: 16,
    fontWeight: '700',
  },
  loadingTitleCompact: {
    fontSize: 12,
  },
  loadingHint: {
    color: authPalette.muted,
    fontSize: 12,
  },
  variationSelector: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 6,
    paddingHorizontal: 2,
  },
  variationHeading: {
    color: authPalette.muted,
    fontSize: 9,
    fontWeight: '700',
    letterSpacing: 0.8,
    marginRight: 2,
  },
  variationOption: {
    alignItems: 'center',
    backgroundColor: 'rgba(255,254,247,0.72)',
    borderColor: authPalette.border,
    borderRadius: 12,
    borderWidth: 1,
    flexDirection: 'row',
    gap: 6,
    justifyContent: 'center',
    minHeight: 38,
    paddingHorizontal: 10,
    paddingVertical: 6,
  },
  variationScroll: {
    flexGrow: 0,
    marginTop: 8,
    maxHeight: 46,
  },
  variationOptionActive: {
    backgroundColor: authPalette.charcoal,
    borderColor: authPalette.charcoal,
  },
  variationNumber: {
    color: authPalette.muted,
    fontSize: 9,
    fontWeight: '700',
  },
  variationText: {
    color: authPalette.charcoal,
    fontSize: 9,
    fontWeight: '600',
    textAlign: 'center',
  },
  variationTextActive: {
    color: authPalette.white,
  },
  formView: {
    gap: 8,
    width: '100%',
  },
  formCaption: {
    color: authPalette.muted,
    fontSize: 12,
    lineHeight: 17,
    textAlign: 'center',
  },
  secondaryButton: {
    backgroundColor: 'rgba(71,56,53,0.08)',
    borderRadius: 12,
    paddingHorizontal: 16,
    paddingVertical: 10,
  },
  secondaryButtonText: {
    color: authPalette.charcoal,
    fontSize: 13,
    fontWeight: '600',
  },
  boardImage: {
    backgroundColor: authPalette.softSurface,
    borderRadius: 18,
    width: '100%',
  },
  boardImagePreviewFrame: {
    backgroundColor: 'transparent',
    borderRadius: 0,
    height: '100%',
    width: '100%',
  },
  localBoard: {
    backgroundColor: authPalette.softSurface,
    borderRadius: 18,
    overflow: 'hidden',
    position: 'relative',
    width: '100%',
  },
  localBoardPreviewFrame: {
    backgroundColor: 'transparent',
    borderRadius: 0,
    flex: 1,
    height: '100%',
    overflow: 'hidden',
    position: 'relative',
    width: '100%',
  },
  localPiece: {
    alignItems: 'center',
    justifyContent: 'center',
    position: 'absolute',
  },
  localImage: {
    backgroundColor: 'transparent',
    height: '100%',
    width: '100%',
  },
  caption: {
    color: authPalette.muted,
    fontSize: 10,
    marginTop: 7,
    textAlign: 'center',
  },
  captionContainer: {
    alignItems: 'center',
    marginTop: 7,
  },
  compactCaption: {
    fontSize: 8,
  },
  retryButton: {
    marginTop: 5,
    paddingHorizontal: 12,
    paddingVertical: 6,
  },
  retryText: {
    color: authPalette.charcoal,
    fontSize: 11,
    fontWeight: '700',
  },
});
