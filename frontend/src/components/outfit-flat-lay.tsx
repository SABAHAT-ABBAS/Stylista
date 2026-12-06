import { File, Paths } from 'expo-file-system';
import { useEffect, useState } from 'react';
import { ActivityIndicator, Image, Pressable, StyleSheet, Text, View } from 'react-native';

import { AuthenticatedClothingImage } from '@/components/authenticated-clothing-image';
import { authPalette } from '@/components/auth-ui';
import {
  createStyledLook,
  type ClothingItem,
} from '@/lib/api';

type PreviewMode = 'board' | 'mannequin';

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
  sizeAdjustments = {},
}: {
  items: ClothingItem[];
  token: string;
  compact?: boolean;
  sizeAdjustments?: Record<number, number>;
}) {
  const [boardUri, setBoardUri] = useState<string | null>(null);
  const [boardKey, setBoardKey] = useState('');
  const [boardFailedKey, setBoardFailedKey] = useState('');
  const [view, setView] = useState<PreviewMode>('board');

  const itemsKey = items
    .map((item) => item.ItemId)
    .sort((a, b) => a - b)
    .join(',');

  const boardRequestKey = `board:${itemsKey}`;
  const boardReady = Boolean(boardUri) && boardKey === boardRequestKey;
  const boardLoading = view === 'board' && !boardReady && boardFailedKey !== boardRequestKey;
  const boardFailed = view === 'board' && !boardReady && boardFailedKey === boardRequestKey;
  const showPreviousBoard = boardLoading && Boolean(boardUri);

  // Existing Board flat-lay flow — unchanged backend endpoint (/outfits/styled-look, style="board").
  useEffect(() => {
    let active = true;
    if (!token || items.length === 0 || view !== 'board') return undefined;
    const ids = items.map((item) => item.ItemId);
    const key = `board:${ids
      .slice()
      .sort((a, b) => a - b)
      .join(',')}`;
    queueStyledLook(() =>
      active ? createStyledLook(token, ids, 'board') : Promise.reject(new Error('skipped')),
    )
      .then(async (result) => {
        const uri = await downloadProtectedImage(
          result.image_url,
          'styled-look',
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
  }, [token, itemsKey, view]);

  const boardRows = Math.max(1, Math.ceil(items.length / 3));
  const boardCardHeight = Math.max(
    280,
    Math.floor((1040 - 20 * (boardRows - 1)) / boardRows),
  );
  const boardHeight = 116 + boardRows * boardCardHeight + 20 * (boardRows - 1) + 44;
  const boardAspectRatio = 900 / boardHeight;

  return (
    <View style={[styles.canvas, compact && styles.canvasCompact]}>
      <View style={styles.canvasHeader}>
        <Text style={styles.heading}>Your Styled Look</Text>
        <View style={styles.viewToggle}>
          {(['board', 'mannequin'] as const).map((option) => (
            <Pressable
              accessibilityRole="button"
              accessibilityState={{ selected: view === option }}
              key={option}
              onPress={() => setView(option)}
              style={[styles.viewChip, view === option && styles.viewChipActive]}
            >
              <Text style={[styles.viewChipText, view === option && styles.viewChipTextActive]}>
                {option === 'board' ? 'Board' : 'Mannequin'}
              </Text>
            </Pressable>
          ))}
        </View>
      </View>

      {items.length === 0 ? (
        <Text style={styles.empty}>Your selected pieces will appear here.</Text>
      ) : view === 'board' ? (
        <View style={styles.composition}>
          <View style={styles.stage}>
            {(boardReady || showPreviousBoard) && boardUri ? (
              <Image
                accessibilityLabel="Your flat-lay outfit board"
                resizeMode="contain"
                source={{ uri: boardUri }}
                style={[
                  styles.boardImage,
                  { aspectRatio: boardAspectRatio },
                  showPreviousBoard && styles.dimmed,
                ]}
              />
            ) : null}
            <View
              style={[
                styles.fallbackGrid,
                (boardReady || showPreviousBoard) && styles.hidden,
                boardLoading && styles.dimmed,
              ]}
            >
              {items.map((item) => (
                <FlatLayPiece
                  compact={compact}
                  height={compact ? 72 : 116}
                  item={item}
                  key={item.ItemId}
                  scale={sizeAdjustments[item.ItemId] ?? 1}
                  token={token}
                  width="32%"
                />
              ))}
            </View>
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
          {!compact && !boardLoading ? (
            <Text style={styles.caption}>
              {boardFailed
                ? 'Could not style this board right now, so this is a quick preview. Try again later.'
                : `${items.length} ${items.length === 1 ? 'piece' : 'pieces'} from your wardrobe`}
            </Text>
          ) : null}
        </View>
      ) : (
        <View style={[styles.mannequinCard, compact && styles.mannequinCardCompact]}>
          <Text style={[styles.mannequinTitle, compact && styles.mannequinTitleCompact]}>
            Universal mannequin preview unavailable
          </Text>
          <Text style={styles.mannequinHint}>
            No validated headless, gender-neutral dress-form asset or configured try-on worker is available.
            The supplied mannequin is human-shaped, so it is not shown. No AI fitting is being claimed.
          </Text>
          <Pressable
            accessibilityRole="button"
            onPress={() => setView('board')}
            style={styles.secondaryButton}
          >
            <Text style={styles.secondaryButtonText}>View complete outfit board</Text>
          </Pressable>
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
  hidden: {
    display: 'none',
  },
  stage: {
    alignItems: 'center',
    position: 'relative',
    width: '100%',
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
    backgroundColor: 'rgba(255,255,255,0.92)',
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
  mannequinCard: {
    alignItems: 'center',
    backgroundColor: 'rgba(255,255,255,0.84)',
    borderRadius: 18,
    gap: 10,
    paddingHorizontal: 18,
    paddingVertical: 22,
    width: '100%',
  },
  mannequinCardCompact: {
    gap: 8,
    paddingHorizontal: 12,
    paddingVertical: 14,
  },
  mannequinTitle: {
    color: authPalette.charcoal,
    fontSize: 15,
    fontWeight: '700',
    textAlign: 'center',
  },
  mannequinTitleCompact: {
    fontSize: 13,
  },
  mannequinHint: {
    color: authPalette.muted,
    fontSize: 12,
    lineHeight: 17,
    textAlign: 'center',
  },
  secondaryButton: {
    backgroundColor: 'rgba(42,38,34,0.08)',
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
    backgroundColor: '#F6F2EC',
    borderRadius: 18,
    width: '100%',
  },
  viewToggle: {
    backgroundColor: 'rgba(255,255,255,0.7)',
    borderRadius: 14,
    flexDirection: 'row',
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
    color: '#FFFFFF',
  },
  fallbackGrid: {
    alignItems: 'stretch',
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'space-between',
    rowGap: 10,
    width: '100%',
  },
  piece: {
    alignItems: 'center',
    backgroundColor: '#FDFBF8',
    borderColor: '#E5DCD2',
    borderRadius: 12,
    borderWidth: 1,
    justifyContent: 'center',
    overflow: 'hidden',
    paddingHorizontal: 6,
    paddingVertical: 6,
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
    fontSize: 10,
    marginTop: 7,
    textAlign: 'center',
  },
});
