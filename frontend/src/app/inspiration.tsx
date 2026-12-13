import * as ImagePicker from 'expo-image-picker';
import { router, useFocusEffect } from 'expo-router';
import { useCallback, useMemo, useState } from 'react';
import {
  ActivityIndicator,
  Image,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { AppNavigationDrawer } from '@/components/app-navigation-drawer';
import { AuthMessage, authPalette as palette } from '@/components/auth-ui';
import { AuthenticatedClothingImage } from '@/components/authenticated-clothing-image';
import { OutfitFlatLay } from '@/components/outfit-flat-lay';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';
import {
  ApiError,
  ClothingItem,
  InspirationResult,
  createOutfit,
  getClothingItems,
  getApiErrorMessage,
  matchInspiration,
} from '@/lib/api';
import {
  filterClosestInspirationMatches,
  hasCompleteInspirationSelection,
  inspirationRoleForItem,
  replaceInspirationSelection,
} from '@/lib/inspiration-selection';
import { removeItemIds } from '@/lib/recommendation-results';

const MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024;

export default function InspirationScreen() {
  const [token, setToken] = useState<string | null>(null);
  const [items, setItems] = useState<ClothingItem[]>([]);
  const [inspirationUri, setInspirationUri] = useState<string | null>(null);
  const [inspiration, setInspiration] = useState<InspirationResult | null>(null);
  const [activeIds, setActiveIds] = useState<number[]>([]);
  const [removedMatches, setRemovedMatches] = useState<Record<string, number[]>>({});
  const [matching, setMatching] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  const itemById = useMemo(
    () => new Map(items.map((item) => [item.ItemId, item])),
    [items],
  );
  const activeItems = activeIds
    .map((id) => itemById.get(id))
    .filter((item): item is ClothingItem => Boolean(item));
  const hasCompleteOutfit = hasCompleteInspirationSelection(activeIds, items);
  const boardKey = activeIds.slice().sort((a, b) => a - b).join(',');
  const closestMatchGroups = inspiration
    ? filterClosestInspirationMatches(inspiration.groups)
    : [];

  const handleAuthError = useCallback(async (requestError: unknown): Promise<void> => {
    if (requestError instanceof ApiError && requestError.status === 401) {
      await clearAuthToken();
      return;
    }
    setError(getApiErrorMessage(requestError));
  }, []);

  useFocusEffect(
    useCallback(() => {
      let active = true;
      void (async () => {
        try {
          const saved = await getAuthToken();
          if (!saved) {
            setToken(null);
            setItems([]);
            return;
          }
          const wardrobe = await getClothingItems(saved);
          if (active) {
            setToken(saved);
            setItems(wardrobe);
          }
        } catch (loadError) {
          await handleAuthError(loadError);
        }
      })();
      return () => {
        active = false;
      };
    }, [handleAuthError]),
  );

  async function pickInspiration(): Promise<void> {
    if (!token) return;
    setError('');
    setNotice('');
    try {
      const picked = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ['images'],
        quality: 0.8,
      });
      if (picked.canceled) return;
      const asset = picked.assets[0];
      if (asset.fileSize && asset.fileSize > MAX_IMAGE_SIZE_BYTES) {
        setError('Choose an image that is 5 MB or smaller.');
        return;
      }
      setMatching(true);
      const result = await matchInspiration(token, {
        uri: asset.uri,
        fileName: asset.fileName ?? null,
        mimeType: asset.mimeType ?? null,
      });
      setInspirationUri(asset.uri);
      setInspiration(result);
      setActiveIds(result.suggested_outfit_item_ids);
      setRemovedMatches({});
    } catch (requestError) {
      await handleAuthError(requestError);
    } finally {
      setMatching(false);
    }
  }

  function selectItem(id: number, replaceFinishing = false): void {
    setActiveIds((current) => {
      const base = replaceFinishing
        ? current.filter((itemId) => {
          const item = itemById.get(itemId);
          if (!item) return true;
          return ['tops', 'bottoms', 'all-body'].includes(
            inspirationRoleForItem(item),
          );
        })
        : current;
      return replaceInspirationSelection(base, id, items);
    });
  }

  async function saveOutfit(): Promise<void> {
    if (!token || activeIds.length === 0) return;
    setSaving(true);
    setError('');
    setNotice('');
    try {
      await createOutfit(token, {
        outfit_name: 'Inspired look',
        occasions: ['Other'],
        description: '',
        is_favorite: false,
        item_ids: activeIds,
      });
      setNotice('Saved to My Outfits.');
    } catch (saveError) {
      await handleAuthError(saveError);
    } finally {
      setSaving(false);
    }
  }

  function renderPieces(ids: number[], onRemove?: (itemId: number) => void, onSelect?: (itemId: number) => void) {
    return (
      <View style={styles.pieces}>
        {ids.map((id) => {
          const item = itemById.get(id);
          const selected = activeIds.includes(id);
          return (
            <View key={id} style={styles.piece}>
              <Pressable
                accessibilityRole="button"
                accessibilityState={{ selected }}
                onPress={() => onSelect?.(id)}
              >
                <View style={[styles.pieceFrame, selected && styles.pieceSelected]}>
                  {item && token ? (
                    <AuthenticatedClothingImage item={item} token={token} preferCutout style={styles.pieceImage} />
                  ) : (
                    <View style={styles.pieceImage} />
                  )}
                </View>
              </Pressable>
              {onRemove ? (
                <Pressable
                  accessibilityLabel="Remove piece"
                  accessibilityRole="button"
                  hitSlop={8}
                  onPress={() => onRemove(id)}
                  style={styles.removePiece}
                >
                  <Text style={styles.removePieceText}>×</Text>
                </Pressable>
              ) : null}
              {item ? (
                <Text numberOfLines={2} style={styles.pieceLabel}>
                  {item.ItemName || item.CategoryName}
                </Text>
              ) : null}
            </View>
          );
        })}
      </View>
    );
  }

  return (
    <SafeAreaView style={styles.safeArea}>
      <View style={styles.header}>
        <AppNavigationDrawer />
        <Text style={styles.logo}>stylista.</Text>
        <Pressable
          accessibilityLabel="Go back"
          accessibilityRole="button"
          onPress={() => router.back()}
          style={styles.backButton}
        >
          <Text style={styles.backText}>BACK</Text>
        </Pressable>
      </View>
      <ScrollView contentContainerStyle={styles.content}>
        <Text style={styles.title}>Inspiration</Text>
        <Text style={styles.sectionTitle}>— Match an inspiration photo</Text>
        <Pressable
          accessibilityRole="button"
          disabled={matching || !token}
          onPress={() => void pickInspiration()}
          style={({ pressed }) => [styles.primary, pressed && styles.pressed]}
        >
          {matching ? (
            <ActivityIndicator color={palette.white} />
          ) : (
            <Text style={styles.primaryText}>Choose inspiration photo</Text>
          )}
        </Pressable>

        <AuthMessage message={error} />
        <AuthMessage message={notice} type="success" />

        {inspiration ? (
          <View style={styles.card}>
            {inspiration.message ? <Text style={styles.message}>{inspiration.message}</Text> : null}
            {inspirationUri ? (
              <View style={styles.inspirationRow}>
                <View style={styles.inspirationColumn}>
                  <Text style={styles.groupTitle}>Your inspiration</Text>
                  <View style={styles.inspirationFrame}>
                    <Image
                      accessibilityLabel="Your inspiration photo"
                      resizeMode="contain"
                      source={{ uri: inspirationUri }}
                      style={styles.inspirationImage}
                    />
                  </View>
                </View>
                <View style={styles.inspirationColumn}>
                  <Text style={styles.groupTitle}>From your wardrobe</Text>
                  {activeItems.length > 0 && token ? (
                    <View style={styles.inspirationFrame}>
                      <OutfitFlatLay
                        boardOnly
                        compact
                        key={boardKey}
                        items={activeItems}
                        previewFrame
                        token={token}
                      />
                    </View>
                  ) : (
                    <Text style={styles.hint}>No complete look found yet.</Text>
                  )}
                </View>
              </View>
            ) : null}

            {activeIds.length > 0 ? (
              <>
                <Text style={styles.cardTitle}>Inspired outfit · tap options below to add or swap</Text>
                {renderPieces(activeIds, (id) => setActiveIds((current) => removeItemIds(current, [id])))}
                {hasCompleteOutfit ? (
                  <Pressable
                    accessibilityRole="button"
                    disabled={saving}
                    onPress={() => void saveOutfit()}
                    style={({ pressed }) => [styles.saveButton, pressed && styles.pressed]}
                  >
                    {saving ? (
                      <ActivityIndicator color={palette.white} />
                    ) : (
                      <Text style={styles.saveText}>Save outfit</Text>
                    )}
                  </Pressable>
                ) : (
                  <Text style={styles.hint}>
                    Choose a top and bottom, or a full-body piece, to complete this outfit.
                  </Text>
                )}
              </>
            ) : null}

            {closestMatchGroups.map((group) => {
              const isFinishingGroup = ['scarves', 'scarf', 'dupatta', 'hijab']
                .includes(group.category.toLowerCase());
              const hiddenIds = removedMatches[group.category] ?? [];
              const matches = group.matches.filter((match) => {
                const item = itemById.get(match.item_id);
                return Boolean(
                  item
                  && !hiddenIds.includes(match.item_id),
                );
              });
              if (!matches.length) return null;
              return (
                <View key={group.category} style={styles.group}>
                  <Text style={styles.groupTitle}>
                    {group.category} · close matches
                  </Text>
                  {renderPieces(
                    matches.map((match) => match.item_id),
                    (id) => setRemovedMatches((current) => ({
                      ...current,
                      [group.category]: [...new Set([...(current[group.category] ?? []), id])],
                    })),
                    (id) => selectItem(id, isFinishingGroup),
                  )}
                </View>
              );
            })}
            <Text style={styles.hint}>{inspiration.note}</Text>
          </View>
        ) : null}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: { flex: 1, backgroundColor: palette.background },
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: 20, paddingTop: 8 },
  backButton: { borderColor: palette.border, borderRadius: 9, borderWidth: 1, paddingHorizontal: 10, paddingVertical: 9 },
  backText: { color: palette.charcoal, fontSize: 9, fontWeight: '600', letterSpacing: 0.8 },
  title: { fontSize: 24, fontWeight: '700', color: palette.charcoal },
  logo: { color: palette.charcoal, fontSize: 22, fontWeight: '600', letterSpacing: -1 },
  content: { padding: 20, paddingBottom: 110, gap: 12 },
  sectionTitle: { fontSize: 17, fontWeight: '700', color: palette.sage },
  hint: { color: palette.sage, fontSize: 15, lineHeight: 20 },
  primary: { backgroundColor: palette.coffee, borderRadius: 14, paddingVertical: 15, alignItems: 'center' },
  primaryText: { color: palette.white, fontWeight: '700', fontSize: 15 },
  pressed: { opacity: 0.75 },
  card: { backgroundColor: palette.white, borderRadius: 18, borderWidth: 1, borderColor: palette.border, padding: 16, gap: 10 },
  message: { color: palette.charcoal, fontSize: 14, lineHeight: 20 },
  inspirationRow: { flexDirection: 'row', alignItems: 'stretch', gap: 6 },
  inspirationColumn: { flex: 1, gap: 6 },
  inspirationFrame: {
    alignItems: 'center',
    aspectRatio: 0.75,
    backgroundColor: palette.background,
    borderColor: palette.border,
    borderRadius: 14,
    borderWidth: 1,
    overflow: 'hidden',
    padding: 6,
    width: '100%',
  },
  inspirationImage: { borderRadius: 8, height: '100%', width: '100%' },
  groupTitle: { fontWeight: '600', color: palette.charcoal, textTransform: 'capitalize' },
  cardTitle: { fontSize: 16, fontWeight: '700', color: palette.charcoal },
  pieces: { flexDirection: 'row', gap: 10, flexWrap: 'wrap' },
  piece: { width: 96, gap: 4, position: 'relative' },
  pieceFrame: { borderRadius: 14, borderWidth: 2, borderColor: 'transparent', overflow: 'visible', position: 'relative' },
  pieceSelected: { borderColor: palette.charcoal },
  pieceImage: { width: 96, height: 112, borderRadius: 12, backgroundColor: palette.background, overflow: 'hidden' },
  pieceLabel: { fontSize: 12, color: palette.muted },
  removePiece: { position: 'absolute', top: 4, right: 4, zIndex: 4, elevation: 4, width: 28, height: 28, borderRadius: 14, backgroundColor: palette.white, alignItems: 'center', justifyContent: 'center', borderWidth: 1, borderColor: palette.border },
  removePieceText: { color: palette.coffee, fontSize: 20, lineHeight: 22, fontWeight: '700' },
  group: { gap: 6 },
  saveButton: { alignItems: 'center', alignSelf: 'flex-start', backgroundColor: palette.coffee, borderRadius: 12, paddingHorizontal: 16, paddingVertical: 10 },
  saveText: { color: palette.white, fontWeight: '700' },
});
