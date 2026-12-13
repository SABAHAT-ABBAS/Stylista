import { router, useFocusEffect, useLocalSearchParams } from 'expo-router';
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
  useWindowDimensions,
  type ViewInstance,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { AppNavigationDrawer } from '@/components/app-navigation-drawer';
import { OutfitFlatLay } from '@/components/outfit-flat-lay';
import { AuthMessage, authPalette } from '@/components/auth-ui';
import {
  ApiError,
  Outfit,
  OutfitOccasion,
  deleteOutfit,
  getApiErrorMessage,
  getOutfits,
  updateOutfitFavorite,
} from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';
import { filterAndSortOutfits, type OutfitSortOrder } from '@/lib/outfit-filter';

const OCCASIONS: OutfitOccasion[] = [
  'Casual',
  'University',
  'Office',
  'Formal',
  'Party',
  'Wedding',
  'Funeral',
  'Daily Wear',
  'Festive',
  'Travel',
  'Other',
];
const SORT_OPTIONS: { label: string; value: OutfitSortOrder }[] = [
  { label: 'Recently created', value: 'recent' },
  { label: 'Oldest first', value: 'oldest' },
];
const SORT_MENU_WIDTH = 216;

export default function MyOutfitsScreen() {
  const { width: windowWidth } = useWindowDimensions();
  const {
    notice: noticeParam,
    savedOutfitId,
  } = useLocalSearchParams<{ notice?: string; savedOutfitId?: string }>();
  const [outfits, setOutfits] = useState<Outfit[]>([]);
  const [token, setToken] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [localNotice, setLocalNotice] = useState('');
  const [dismissedNoticeKey, setDismissedNoticeKey] = useState('');
  const [searchText, setSearchText] = useState('');
  const [occasion, setOccasion] = useState<OutfitOccasion | null>(null);
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [sortOrder, setSortOrder] = useState<OutfitSortOrder>('recent');
  const [sortOpen, setSortOpen] = useState(false);
  const [sortPosition, setSortPosition] = useState({ top: 0, left: 0 });
  const [favoriteSavingIds, setFavoriteSavingIds] = useState<Set<number>>(
    () => new Set()
  );
  const [deleteTarget, setDeleteTarget] = useState<Outfit | null>(null);
  const [deleting, setDeleting] = useState(false);
  const sortButtonRef = useRef<ViewInstance>(null);

  const loadOutfits = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const savedToken = await getAuthToken();
      if (!savedToken) {
        router.replace('/login');
        return;
      }
      const loadedOutfits = await getOutfits(savedToken);
      setToken(savedToken);
      setOutfits(loadedOutfits);
    } catch (loadError) {
      if (loadError instanceof ApiError && loadError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
        return;
      }
      setError(getApiErrorMessage(loadError));
    } finally {
      setLoading(false);
    }
  }, []);

  useFocusEffect(
    useCallback(() => {
      void loadOutfits();
    }, [loadOutfits])
  );

  useEffect(() => {
    if (!noticeParam) {
      return;
    }
    const noticeKey = `${noticeParam}:${savedOutfitId ?? ''}`;
    const timeout = setTimeout(
      () => setDismissedNoticeKey(noticeKey),
      2600
    );
    return () => clearTimeout(timeout);
  }, [noticeParam, savedOutfitId]);

  useEffect(() => {
    if (!localNotice) {
      return;
    }
    const timeout = setTimeout(() => setLocalNotice(''), 2600);
    return () => clearTimeout(timeout);
  }, [localNotice]);

  const notice =
    localNotice ||
    (noticeParam &&
    dismissedNoticeKey !== `${noticeParam}:${savedOutfitId ?? ''}`
      ? noticeParam
      : '');

  const visibleOutfits = filterAndSortOutfits(outfits, {
    occasion,
    favoritesOnly,
    searchText,
    sortOrder,
  });

  function toggleSort(): void {
    if (sortOpen) {
      setSortOpen(false);
      return;
    }
    sortButtonRef.current?.measureInWindow((x, y, width, height) => {
      const menuWidth = Math.min(SORT_MENU_WIDTH, windowWidth - 24);
      setSortPosition({
        left: Math.max(12, Math.min(x + width - menuWidth, windowWidth - menuWidth - 12)),
        top: y + height + 210 > 760 ? Math.max(12, y - 214) : y + height + 6,
      });
      setSortOpen(true);
    });
  }

  async function toggleFavorite(outfit: Outfit): Promise<void> {
    if (!token || favoriteSavingIds.has(outfit.OutfitId)) {
      return;
    }
    const nextFavorite = !outfit.IsFavorite;
    setFavoriteSavingIds((current) => new Set(current).add(outfit.OutfitId));
    setOutfits((current) =>
      current.map((item) =>
        item.OutfitId === outfit.OutfitId
          ? { ...item, IsFavorite: nextFavorite }
          : item
      )
    );
    setError('');
    try {
      const updated = await updateOutfitFavorite(
        token,
        outfit.OutfitId,
        nextFavorite
      );
      setOutfits((current) =>
        current.map((item) =>
          item.OutfitId === updated.OutfitId ? updated : item
        )
      );
      setLocalNotice(
        updated.IsFavorite ? 'Added to favourites.' : 'Removed from favourites.'
      );
    } catch (favoriteError) {
      setOutfits((current) =>
        current.map((item) =>
          item.OutfitId === outfit.OutfitId
            ? { ...item, IsFavorite: outfit.IsFavorite }
            : item
        )
      );
      if (favoriteError instanceof ApiError && favoriteError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
      } else {
        setError(getApiErrorMessage(favoriteError));
      }
    } finally {
      setFavoriteSavingIds((current) => {
        const next = new Set(current);
        next.delete(outfit.OutfitId);
        return next;
      });
    }
  }

  async function confirmDelete(): Promise<void> {
    if (!token || !deleteTarget || deleting) {
      return;
    }
    setDeleting(true);
    setError('');
    try {
      await deleteOutfit(token, deleteTarget.OutfitId);
      setOutfits((current) =>
        current.filter((outfit) => outfit.OutfitId !== deleteTarget.OutfitId)
      );
      setLocalNotice('Outfit deleted successfully.');
      setDeleteTarget(null);
    } catch (deleteError) {
      if (deleteError instanceof ApiError && deleteError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
      } else {
        setError(getApiErrorMessage(deleteError));
      }
    } finally {
      setDeleting(false);
    }
  }

  return (
    <SafeAreaView style={styles.container}>
      <ScrollView
        contentContainerStyle={styles.content}
        keyboardShouldPersistTaps="handled"
      >
        <View style={styles.header}>
          <AppNavigationDrawer />
          <Text style={styles.logo}>stylista.</Text>
          <Pressable
            accessibilityRole="button"
            onPress={() => router.back()}
            style={styles.backButton}
          >
            <Text style={styles.backText}>BACK</Text>
          </Pressable>
        </View>
        <Text style={styles.title}>My Outfits</Text>
        <Text style={styles.subtitle}>— Looks you have put together</Text>
        <Pressable
          accessibilityLabel="Create an outfit from your wardrobe"
          accessibilityRole="button"
          onPress={() => router.push('/outfit-builder')}
          style={styles.createButton}
        >
          <View style={styles.createIconWrap}>
            <Text style={styles.createIcon}>＋</Text>
          </View>
          <View style={styles.createCopy}>
            <Text style={styles.createText}>Create an outfit</Text>
            <Text style={styles.createHint}>
              Build complete looks from your wardrobe
            </Text>
          </View>
          <Text style={styles.createArrow}>›</Text>
        </Pressable>

        {notice ? (
          <AuthMessage message={notice} type="success" />
        ) : null}
        {error ? <AuthMessage message={error} /> : null}
        {error ? (
          <Pressable
            accessibilityRole="button"
            onPress={() => void loadOutfits()}
            style={styles.retryButton}
          >
            <Text style={styles.retryText}>TRY AGAIN</Text>
          </Pressable>
        ) : null}

        <View style={styles.filterCard}>
          <TextInput
            accessibilityLabel="Search outfits"
            onChangeText={setSearchText}
            placeholder="Search outfits by name"
            placeholderTextColor={authPalette.muted}
            style={styles.searchInput}
            value={searchText}
          />
          <ScrollView
            horizontal
            showsHorizontalScrollIndicator={false}
            contentContainerStyle={styles.chipList}
          >
            <FilterChip
              label="All occasions"
              selected={occasion === null}
              onPress={() => setOccasion(null)}
            />
            {OCCASIONS.map((option) => (
              <FilterChip
                key={option}
                label={option}
                selected={occasion === option}
                onPress={() =>
                  setOccasion((current) =>
                    current === option ? null : option
                  )
                }
              />
            ))}
            <FilterChip
              label="Favourites"
              selected={favoritesOnly}
              onPress={() => setFavoritesOnly((current) => !current)}
            />
          </ScrollView>
          <View style={styles.filterActions}>
            <View ref={sortButtonRef} collapsable={false}>
              <Pressable
                accessibilityLabel="Sort outfits"
                accessibilityRole="button"
                accessibilityState={{ expanded: sortOpen }}
                onPress={toggleSort}
                style={styles.sortButton}
              >
                <Text style={styles.sortIcon}>↕</Text>
              </Pressable>
            </View>
            <Text style={styles.resultCount}>
              {visibleOutfits.length} of {outfits.length}
            </Text>
          </View>
        </View>

        {loading ? (
          <View style={styles.stateCard}>
            <ActivityIndicator color={authPalette.coffee} size="large" />
            <Text style={styles.mutedText}>Loading your outfits...</Text>
          </View>
        ) : outfits.length === 0 ? (
          <View style={styles.stateCard}>
            <Text style={styles.emptyTitle}>No saved outfits yet.</Text>
            <Text style={styles.mutedText}>
              Your saved looks will appear here.
            </Text>
          </View>
        ) : visibleOutfits.length === 0 ? (
          <View style={styles.stateCard}>
            <Text style={styles.emptyTitle}>No matching outfits found.</Text>
            <Text style={styles.mutedText}>
              Try changing your search or filters.
            </Text>
          </View>
        ) : (
          <View style={styles.outfitList}>
            {visibleOutfits.map((outfit) => (
              <View key={outfit.OutfitId} style={styles.outfitCard}>
                {token ? (
                  <OutfitFlatLay
                    boardOnly
                    compact
                    items={outfit.Items}
                    token={token}
                  />
                  ) : null}
                  <View style={styles.outfitInfo}>
                    <View style={styles.outfitTitleRow}>
                      <Text style={styles.outfitName} numberOfLines={1}>
                        {outfit.OutfitName || 'Untitled outfit'}
                      </Text>
                      <Text style={styles.pieceCount}>
                        {outfit.PieceCount} {outfit.PieceCount === 1 ? 'piece' : 'pieces'}
                      </Text>
                    </View>
                    <Text style={styles.occasion}>
                      {(outfit.Occasions ?? [outfit.Occasion]).join(' · ')}
                    </Text>
                    {outfit.Items.some((item) => item.IsInLaundry) ? (
                      <Text style={styles.laundryWarning}>
                        WARNING: This outfit includes items currently In Laundry.
                      </Text>
                    ) : null}
                    {outfit.CreatedAt ? (
                      <Text style={styles.dateText}>
                        {new Date(outfit.CreatedAt).toLocaleDateString()}
                      </Text>
                    ) : null}
                  </View>
                  <Pressable
                    accessibilityLabel={`View ${outfit.OutfitName || 'outfit'}`}
                    accessibilityRole="button"
                    onPress={() =>
                      router.push({
                        pathname: '/outfit/[outfitId]',
                        params: { outfitId: String(outfit.OutfitId) },
                      })
                    }
                    style={styles.viewOutfitButton}
                  >
                    <Text style={styles.viewOutfitText}>VIEW OUTFIT</Text>
                  </Pressable>
                <View style={styles.cardActions}>
                  <Pressable
                    accessibilityLabel={
                      outfit.IsFavorite
                        ? 'Remove outfit from favourites'
                        : 'Add outfit to favourites'
                    }
                    accessibilityRole="button"
                    accessibilityState={{
                      checked: outfit.IsFavorite,
                      disabled: favoriteSavingIds.has(outfit.OutfitId),
                    }}
                    disabled={favoriteSavingIds.has(outfit.OutfitId)}
                    onPress={() => void toggleFavorite(outfit)}
                    style={styles.heartButton}
                  >
                    {favoriteSavingIds.has(outfit.OutfitId) ? (
                      <ActivityIndicator color={authPalette.coffee} />
                    ) : (
                      <Text
                        style={[
                          styles.heart,
                          outfit.IsFavorite && styles.heartActive,
                        ]}
                      >
                        {outfit.IsFavorite ? '♥' : '♡'}
                      </Text>
                    )}
                  </Pressable>
                  <Pressable
                    accessibilityRole="button"
                    onPress={() =>
                      router.push({
                        pathname: '/outfit-builder',
                        params: { outfitId: String(outfit.OutfitId) },
                      })
                    }
                    style={styles.smallAction}
                  >
                    <Text style={styles.smallActionText}>EDIT</Text>
                  </Pressable>
                  <Pressable
                    accessibilityRole="button"
                    onPress={() => setDeleteTarget(outfit)}
                    style={styles.smallAction}
                  >
                    <Text style={styles.deleteText}>DELETE</Text>
                  </Pressable>
                </View>
              </View>
            ))}
          </View>
        )}
      </ScrollView>

      <Modal
        animationType="fade"
        onRequestClose={() => setSortOpen(false)}
        statusBarTranslucent
        transparent
        visible={sortOpen}
      >
        <View style={styles.menuOverlay}>
          <Pressable
            accessibilityLabel="Close sorting menu"
            onPress={() => setSortOpen(false)}
            style={StyleSheet.absoluteFill}
          />
          <View
            style={[
              styles.sortMenu,
              {
                left: sortPosition.left,
                top: sortPosition.top,
                width: Math.min(SORT_MENU_WIDTH, windowWidth - 24),
              },
            ]}
          >
            {SORT_OPTIONS.map((option) => {
              const selected = sortOrder === option.value;
              return (
                <Pressable
                  accessibilityRole="button"
                  accessibilityState={{ selected }}
                  key={option.value}
                  onPress={() => {
                    setSortOrder(option.value);
                    setSortOpen(false);
                  }}
                  style={[
                    styles.sortOption,
                    selected && styles.sortOptionSelected,
                  ]}
                >
                  <Text
                    style={[
                      styles.sortOptionText,
                      selected && styles.sortOptionTextSelected,
                    ]}
                  >
                    {option.label}
                  </Text>
                  {selected ? (
                    <Text style={styles.checkmark}>✓</Text>
                  ) : null}
                </Pressable>
              );
            })}
          </View>
        </View>
      </Modal>

      <Modal
        animationType="fade"
        onRequestClose={() => {
          if (!deleting) setDeleteTarget(null);
        }}
        transparent
        visible={deleteTarget !== null}
      >
        <View style={styles.confirmOverlay}>
          <Pressable
            accessibilityLabel="Cancel deletion"
            disabled={deleting}
            onPress={() => setDeleteTarget(null)}
            style={StyleSheet.absoluteFill}
          />
          <View style={styles.confirmCard}>
            <Text style={styles.confirmTitle}>Delete this outfit?</Text>
            <Text style={styles.confirmDescription}>
              {deleteTarget?.OutfitName} will be removed. Your wardrobe items
              will remain unchanged.
            </Text>
            <View style={styles.confirmActions}>
              <Pressable
                accessibilityRole="button"
                disabled={deleting}
                onPress={() => setDeleteTarget(null)}
                style={styles.cancelButton}
              >
                <Text style={styles.cancelText}>CANCEL</Text>
              </Pressable>
              <Pressable
                accessibilityRole="button"
                disabled={deleting}
                onPress={() => void confirmDelete()}
                style={styles.deleteButton}
              >
                {deleting ? (
                  <ActivityIndicator color={authPalette.white} />
                ) : (
                  <Text style={styles.deleteButtonText}>DELETE OUTFIT</Text>
                )}
              </Pressable>
            </View>
          </View>
        </View>
      </Modal>
    </SafeAreaView>
  );
}

function FilterChip({
  label,
  selected,
  onPress,
}: {
  label: string;
  selected: boolean;
  onPress: () => void;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ selected }}
      onPress={onPress}
      style={[styles.chip, selected && styles.chipSelected]}
    >
      <Text style={[styles.chipText, selected && styles.chipTextSelected]}>
        {label}
      </Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  container: {
    backgroundColor: authPalette.background,
    flex: 1,
  },
  content: {
    padding: 22,
    paddingBottom: 48,
  },
  header: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 26,
  },
  backButton: {
    borderColor: authPalette.border,
    borderRadius: 9,
    borderWidth: 1,
    paddingHorizontal: 10,
    paddingVertical: 9,
  },
  backText: {
    color: authPalette.charcoal,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 0.8,
  },
  logo: {
    color: authPalette.charcoal,
    fontSize: 22,
    fontWeight: '600',
    letterSpacing: -1,
  },
  createButton: {
    alignItems: 'center',
    alignSelf: 'center',
    backgroundColor: authPalette.coffee,
    borderRadius: 18,
    flexDirection: 'row',
    gap: 14,
    justifyContent: 'center',
    marginBottom: 2,
    marginTop: 20,
    maxWidth: 460,
    minHeight: 82,
    paddingHorizontal: 18,
    width: '100%',
  },
  createIconWrap: {
    alignItems: 'center',
    backgroundColor: 'rgba(255, 254, 247, 0.16)',
    borderRadius: 14,
    height: 48,
    justifyContent: 'center',
    width: 48,
  },
  createIcon: {
    color: authPalette.white,
    fontSize: 28,
    fontWeight: '300',
    lineHeight: 32,
  },
  createCopy: {
    flex: 1,
  },
  createHint: {
    color: 'rgba(255, 254, 247, 0.84)',
    fontSize: 11,
    marginTop: 4,
  },
  createArrow: {
    color: authPalette.white,
    fontSize: 28,
    fontWeight: '300',
  },
  createText: {
    color: authPalette.white,
    fontSize: 16,
    fontWeight: '600',
  },
  title: {
    color: authPalette.charcoal,
    fontSize: 32,
    fontWeight: '400',
    marginTop: 6,
  },
  subtitle: {
    color: authPalette.sage,
    fontSize: 18,
    fontWeight: '600',
    marginTop: 5,
  },
  filterCard: {
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 15,
    borderWidth: 1,
    marginTop: 22,
    padding: 12,
  },
  searchInput: {
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    color: authPalette.charcoal,
    fontSize: 13,
    minHeight: 44,
    paddingHorizontal: 12,
  },
  chipList: {
    gap: 7,
    paddingVertical: 12,
  },
  chip: {
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 16,
    borderWidth: 1,
    paddingHorizontal: 10,
    paddingVertical: 8,
  },
  chipSelected: {
    backgroundColor: authPalette.charcoal,
    borderColor: authPalette.charcoal,
  },
  chipText: {
    color: authPalette.charcoal,
    fontSize: 10,
  },
  chipTextSelected: {
    color: authPalette.white,
  },
  filterActions: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 10,
  },
  sortButton: {
    alignItems: 'center',
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    height: 40,
    justifyContent: 'center',
    width: 44,
  },
  sortIcon: {
    color: authPalette.charcoal,
    fontSize: 23,
  },
  resultCount: {
    color: authPalette.muted,
    fontSize: 11,
  },
  stateCard: {
    alignItems: 'center',
    backgroundColor: authPalette.softSurface,
    borderRadius: 16,
    gap: 11,
    marginTop: 20,
    padding: 24,
  },
  emptyTitle: {
    color: authPalette.charcoal,
    fontSize: 18,
    fontWeight: '500',
    textAlign: 'center',
  },
  mutedText: {
    color: authPalette.muted,
    fontSize: 12,
    lineHeight: 18,
    textAlign: 'center',
  },
  retryButton: {
    alignSelf: 'flex-start',
    borderColor: authPalette.border,
    borderRadius: 8,
    borderWidth: 1,
    marginTop: 10,
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  retryText: {
    color: authPalette.charcoal,
    fontSize: 9,
    fontWeight: '600',
  },
  outfitList: {
    gap: 14,
    marginTop: 15,
  },
  outfitCard: {
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 17,
    borderWidth: 1,
    padding: 11,
  },
  outfitInfo: {
    marginTop: 11,
  },
  viewOutfitButton: {
    alignItems: 'center',
    alignSelf: 'flex-start',
    borderColor: authPalette.border,
    borderRadius: 8,
    borderWidth: 1,
    marginTop: 10,
    paddingHorizontal: 11,
    paddingVertical: 8,
  },
  viewOutfitText: {
    color: authPalette.charcoal,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 0.8,
  },
  outfitTitleRow: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  outfitName: {
    color: authPalette.charcoal,
    flex: 1,
    fontSize: 17,
    fontWeight: '500',
    marginRight: 8,
  },
  pieceCount: {
    color: authPalette.muted,
    fontSize: 10,
  },
  occasion: {
    color: authPalette.coffee,
    fontSize: 11,
    marginTop: 4,
  },
  laundryWarning: {
    color: authPalette.warning,
    fontSize: 12,
    fontWeight: '600',
    marginTop: 8,
  },
  dateText: {
    color: authPalette.muted,
    fontSize: 10,
    marginTop: 4,
  },
  cardActions: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 8,
    justifyContent: 'flex-end',
    marginTop: 10,
  },
  heartButton: {
    alignItems: 'center',
    borderColor: authPalette.border,
    borderRadius: 8,
    borderWidth: 1,
    height: 34,
    justifyContent: 'center',
    minWidth: 38,
  },
  heart: {
    color: authPalette.charcoal,
    fontSize: 21,
  },
  heartActive: {
    color: authPalette.coffee,
  },
  smallAction: {
    borderColor: authPalette.border,
    borderRadius: 7,
    borderWidth: 1,
    paddingHorizontal: 10,
    paddingVertical: 8,
  },
  smallActionText: {
    color: authPalette.charcoal,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 0.7,
  },
  deleteText: {
    color: authPalette.error,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 0.7,
  },
  menuOverlay: {
    flex: 1,
  },
  sortMenu: {
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 13,
    borderWidth: 1,
    elevation: 8,
    padding: 7,
    position: 'absolute',
    shadowColor: authPalette.charcoal,
    shadowOffset: { width: 0, height: 5 },
    shadowOpacity: 0.15,
    shadowRadius: 10,
  },
  sortOption: {
    alignItems: 'center',
    borderRadius: 8,
    flexDirection: 'row',
    justifyContent: 'space-between',
    minHeight: 43,
    paddingHorizontal: 10,
  },
  sortOptionSelected: {
    backgroundColor: authPalette.background,
  },
  sortOptionText: {
    color: authPalette.charcoal,
    fontSize: 12,
  },
  sortOptionTextSelected: {
    color: authPalette.coffee,
    fontWeight: '600',
  },
  checkmark: {
    color: authPalette.coffee,
    fontSize: 16,
    fontWeight: '600',
  },
  confirmOverlay: {
    alignItems: 'center',
    backgroundColor: 'rgba(71, 56, 53, 0.45)',
    flex: 1,
    justifyContent: 'center',
    padding: 22,
  },
  confirmCard: {
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 17,
    borderWidth: 1,
    padding: 20,
    width: '100%',
  },
  confirmTitle: {
    color: authPalette.charcoal,
    fontSize: 19,
    fontWeight: '500',
  },
  confirmDescription: {
    color: authPalette.muted,
    fontSize: 13,
    lineHeight: 19,
    marginTop: 9,
  },
  confirmActions: {
    flexDirection: 'row',
    gap: 10,
    justifyContent: 'flex-end',
    marginTop: 18,
  },
  cancelButton: {
    alignItems: 'center',
    borderColor: authPalette.border,
    borderRadius: 8,
    borderWidth: 1,
    justifyContent: 'center',
    minHeight: 42,
    paddingHorizontal: 13,
  },
  cancelText: {
    color: authPalette.charcoal,
    fontSize: 9,
    fontWeight: '600',
  },
  deleteButton: {
    alignItems: 'center',
    backgroundColor: authPalette.error,
    borderRadius: 8,
    justifyContent: 'center',
    minHeight: 42,
    paddingHorizontal: 13,
  },
  deleteButtonText: {
    color: authPalette.white,
    fontSize: 9,
    fontWeight: '600',
  },
});
