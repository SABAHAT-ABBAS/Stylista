import { router, useFocusEffect, useLocalSearchParams } from 'expo-router';
import { useCallback, useState } from 'react';
import {
  ActivityIndicator,
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { AppNavigationDrawer } from '@/components/app-navigation-drawer';
import { AuthenticatedClothingImage } from '@/components/authenticated-clothing-image';
import { OutfitFlatLay } from '@/components/outfit-flat-lay';
import { AuthMessage, authPalette } from '@/components/auth-ui';
import {
  ApiError,
  Outfit,
  deleteOutfit,
  getApiErrorMessage,
  getOutfit,
  updateOutfitFavorite,
} from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';

export default function OutfitDetailsScreen() {
  const { outfitId: outfitIdParam } = useLocalSearchParams<{
    outfitId: string;
  }>();
  const outfitId = Number(outfitIdParam);
  const [outfit, setOutfit] = useState<Outfit | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [savingFavorite, setSavingFavorite] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  const loadOutfit = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const savedToken = await getAuthToken();
      if (!savedToken) {
        router.replace('/login');
        return;
      }
      if (!Number.isSafeInteger(outfitId) || outfitId <= 0) {
        throw new Error('This outfit could not be found.');
      }
      const loadedOutfit = await getOutfit(savedToken, outfitId);
      setToken(savedToken);
      setOutfit(loadedOutfit);
    } catch (loadError) {
      if (loadError instanceof ApiError && loadError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
      } else {
        setError(getApiErrorMessage(loadError));
      }
    } finally {
      setLoading(false);
    }
  }, [outfitId]);

  useFocusEffect(
    useCallback(() => {
      void loadOutfit();
    }, [loadOutfit])
  );

  async function toggleFavorite(): Promise<void> {
    if (!token || !outfit || savingFavorite) {
      return;
    }
    const previous = outfit;
    const optimistic = { ...outfit, IsFavorite: !outfit.IsFavorite };
    setOutfit(optimistic);
    setSavingFavorite(true);
    setError('');
    try {
      const updated = await updateOutfitFavorite(
        token,
        outfit.OutfitId,
        optimistic.IsFavorite
      );
      setOutfit(updated);
      setNotice(
        updated.IsFavorite ? 'Added to favourites.' : 'Removed from favourites.'
      );
      setTimeout(() => setNotice(''), 2200);
    } catch (favoriteError) {
      setOutfit(previous);
      if (favoriteError instanceof ApiError && favoriteError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
      } else {
        setError(getApiErrorMessage(favoriteError));
      }
    } finally {
      setSavingFavorite(false);
    }
  }

  async function handleDelete(): Promise<void> {
    if (!token || !outfit || deleting) {
      return;
    }
    setDeleting(true);
    setError('');
    try {
      await deleteOutfit(token, outfit.OutfitId);
      router.replace({
        pathname: '/outfits',
        params: { notice: 'Outfit deleted successfully.' },
      });
    } catch (deleteError) {
      if (deleteError instanceof ApiError && deleteError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
      } else {
        setError(getApiErrorMessage(deleteError));
      }
    } finally {
      setDeleting(false);
      setConfirmOpen(false);
    }
  }

  const createdDate = outfit?.CreatedAt
    ? new Date(outfit.CreatedAt).toLocaleDateString()
    : 'Date unavailable';

  return (
    <SafeAreaView style={styles.container}>
      <ScrollView contentContainerStyle={styles.content}>
        <View style={styles.header}>
          <AppNavigationDrawer />
          <Pressable
            accessibilityRole="button"
            onPress={() => router.back()}
            style={styles.backButton}
          >
            <Text style={styles.backText}>BACK</Text>
          </Pressable>
          <Text style={styles.logo}>stylista.</Text>
          {outfit ? (
            <Pressable
              accessibilityRole="button"
              onPress={() =>
                router.push({
                  pathname: '/outfit-builder',
                  params: { outfitId: String(outfit.OutfitId) },
                })
              }
              style={styles.editButton}
            >
              <Text style={styles.editText}>EDIT</Text>
            </Pressable>
          ) : (
            <View style={styles.headerSpacer} />
          )}
        </View>

        {loading ? (
          <View style={styles.stateCard}>
            <ActivityIndicator color={authPalette.coffee} size="large" />
            <Text style={styles.mutedText}>Loading outfit...</Text>
          </View>
        ) : error && !outfit ? (
          <View style={styles.stateCard}>
            <AuthMessage message={error} />
            <Pressable
              accessibilityRole="button"
              onPress={() => void loadOutfit()}
              style={styles.secondaryButton}
            >
              <Text style={styles.actionText}>TRY AGAIN</Text>
            </Pressable>
          </View>
        ) : outfit && token ? (
          <>
            <Text style={styles.eyebrow}>
              {(outfit.Occasions ?? [outfit.Occasion]).join(' · ')}
            </Text>
            <Text style={styles.title}>
              {outfit.OutfitName || 'Untitled outfit'}
            </Text>
            <Text style={styles.meta}>
              {outfit.PieceCount} {outfit.PieceCount === 1 ? 'piece' : 'pieces'} ·{' '}
              {createdDate}
            </Text>
            {outfit.Items.some((item) => item.IsInLaundry) ? (
              <View accessibilityRole="alert" style={styles.laundryWarning}>
                <Text style={styles.laundryWarningText}>
                  This saved outfit includes items currently In Laundry. Mark them
                  Available in your wardrobe before wearing this look.
                </Text>
              </View>
            ) : null}

            {notice ? (
              <AuthMessage message={notice} type="success" />
            ) : null}
            {error ? <AuthMessage message={error} /> : null}

            <View style={styles.previewSection}>
              <OutfitFlatLay boardOnly items={outfit.Items} token={token} />
            </View>

            {outfit.Description ? (
              <View style={styles.descriptionCard}>
                <Text style={styles.descriptionLabel}>NOTES</Text>
                <Text style={styles.description}>{outfit.Description}</Text>
              </View>
            ) : null}

            <View style={styles.sectionHeading}>
              <Text style={styles.sectionTitle}>Pieces in this look</Text>
              <Text style={styles.meta}>{outfit.Items.length}</Text>
            </View>
            <View style={styles.itemList}>
              {outfit.Items.map((item) => (
                <Pressable
                  accessibilityRole="button"
                  key={item.ItemId}
                  onPress={() =>
                    router.push({
                      pathname: '/clothing/[itemId]',
                      params: { itemId: String(item.ItemId) },
                    })
                  }
                  style={styles.itemCard}
                >
                  <AuthenticatedClothingImage
                    item={item}
                    token={token}
                    style={styles.itemImage}
                  />
                  <View style={styles.itemDetails}>
                    <Text style={styles.itemCategory}>
                      {item.CategoryName}
                    </Text>
                    <Text numberOfLines={1} style={styles.itemName}>
                      {item.ItemName || 'Untitled piece'}
                    </Text>
                    <Text style={styles.itemMeta}>
                      {[item.Color, item.Style].filter(Boolean).join(' · ') ||
                        'No colour or style specified'}
                    </Text>
                  </View>
                  <Text style={styles.itemArrow}>›</Text>
                </Pressable>
              ))}
            </View>

            <View style={styles.actions}>
              <Pressable
                accessibilityLabel={
                  outfit.IsFavorite
                    ? 'Remove outfit from favourites'
                    : 'Add outfit to favourites'
                }
                accessibilityRole="button"
                accessibilityState={{
                  checked: outfit.IsFavorite,
                  disabled: savingFavorite,
                }}
                disabled={savingFavorite}
                onPress={() => void toggleFavorite()}
                style={styles.favoriteButton}
              >
                {savingFavorite ? (
                  <ActivityIndicator color={authPalette.coffee} />
                ) : (
                  <Text
                    style={[
                      styles.favoriteHeart,
                      outfit.IsFavorite && styles.favoriteHeartActive,
                    ]}
                  >
                    {outfit.IsFavorite ? '♥' : '♡'}
                  </Text>
                )}
                <Text style={styles.favoriteLabel}>
                  {outfit.IsFavorite ? 'FAVOURITED' : 'ADD TO FAVOURITES'}
                </Text>
              </Pressable>
              <Pressable
                accessibilityRole="button"
                onPress={() => setConfirmOpen(true)}
                style={styles.deleteButton}
              >
                <Text style={styles.deleteText}>DELETE OUTFIT</Text>
              </Pressable>
            </View>
          </>
        ) : null}
      </ScrollView>

      <Modal
        animationType="fade"
        onRequestClose={() => {
          if (!deleting) setConfirmOpen(false);
        }}
        transparent
        visible={confirmOpen}
      >
        <View style={styles.confirmOverlay}>
          <Pressable
            accessibilityLabel="Cancel deletion"
            disabled={deleting}
            onPress={() => setConfirmOpen(false)}
            style={StyleSheet.absoluteFill}
          />
          <View style={styles.confirmCard}>
            <Text style={styles.confirmTitle}>Delete this outfit?</Text>
            <Text style={styles.confirmDescription}>
              {outfit?.OutfitName} will be removed. Its clothing items and
              uploaded images will remain in your wardrobe.
            </Text>
            <View style={styles.confirmActions}>
              <Pressable
                accessibilityRole="button"
                disabled={deleting}
                onPress={() => setConfirmOpen(false)}
                style={styles.cancelButton}
              >
                <Text style={styles.cancelText}>CANCEL</Text>
              </Pressable>
              <Pressable
                accessibilityRole="button"
                disabled={deleting}
                onPress={() => void handleDelete()}
                style={styles.confirmDeleteButton}
              >
                {deleting ? (
                  <ActivityIndicator color={authPalette.white} />
                ) : (
                  <Text style={styles.confirmDeleteText}>DELETE OUTFIT</Text>
                )}
              </Pressable>
            </View>
          </View>
        </View>
      </Modal>
    </SafeAreaView>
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
    marginBottom: 28,
  },
  backButton: {
    borderColor: authPalette.border,
    borderRadius: 9,
    borderWidth: 1,
    paddingHorizontal: 12,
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
    fontSize: 23,
    fontWeight: '600',
    letterSpacing: -1,
  },
  editButton: {
    borderColor: authPalette.coffee,
    borderRadius: 9,
    borderWidth: 1,
    paddingHorizontal: 13,
    paddingVertical: 9,
  },
  editText: {
    color: authPalette.coffee,
    fontSize: 9,
    fontWeight: '600',
  },
  headerSpacer: {
    width: 52,
  },
  stateCard: {
    alignItems: 'center',
    backgroundColor: authPalette.softSurface,
    borderRadius: 16,
    gap: 12,
    marginTop: 34,
    padding: 24,
  },
  mutedText: {
    color: authPalette.muted,
    fontSize: 13,
  },
  secondaryButton: {
    borderColor: authPalette.border,
    borderRadius: 9,
    borderWidth: 1,
    marginTop: 6,
    paddingHorizontal: 14,
    paddingVertical: 10,
  },
  actionText: {
    color: authPalette.charcoal,
    fontSize: 10,
    fontWeight: '600',
  },
  eyebrow: {
    color: authPalette.coffee,
    fontSize: 10,
    letterSpacing: 1.5,
    textTransform: 'uppercase',
  },
  title: {
    color: authPalette.charcoal,
    fontSize: 31,
    fontWeight: '400',
    marginTop: 5,
  },
  meta: {
    color: authPalette.muted,
    fontSize: 12,
    marginTop: 7,
  },
  laundryWarning: {
    backgroundColor: authPalette.warningBackground,
    borderColor: authPalette.warning,
    borderRadius: 10,
    borderWidth: 1,
    marginTop: 14,
    padding: 12,
  },
  laundryWarningText: {
    color: authPalette.warning,
    fontSize: 13,
    lineHeight: 19,
  },
  previewSection: {
    marginTop: 22,
  },
  descriptionCard: {
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 14,
    borderWidth: 1,
    marginTop: 15,
    padding: 16,
  },
  descriptionLabel: {
    color: authPalette.muted,
    fontSize: 9,
    letterSpacing: 1.3,
  },
  description: {
    color: authPalette.charcoal,
    fontSize: 13,
    lineHeight: 20,
    marginTop: 8,
  },
  sectionHeading: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 12,
    marginTop: 24,
  },
  sectionTitle: {
    color: authPalette.charcoal,
    fontSize: 18,
    fontWeight: '500',
  },
  itemList: {
    gap: 9,
  },
  itemCard: {
    alignItems: 'center',
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 13,
    borderWidth: 1,
    flexDirection: 'row',
    gap: 11,
    padding: 9,
  },
  itemImage: {
    height: 74,
    width: 65,
  },
  itemDetails: {
    flex: 1,
  },
  itemCategory: {
    color: authPalette.coffee,
    fontSize: 9,
    letterSpacing: 1,
    textTransform: 'uppercase',
  },
  itemName: {
    color: authPalette.charcoal,
    fontSize: 14,
    fontWeight: '500',
    marginTop: 4,
  },
  itemMeta: {
    color: authPalette.muted,
    fontSize: 10,
    marginTop: 4,
  },
  itemArrow: {
    color: authPalette.coffee,
    fontSize: 23,
    paddingHorizontal: 4,
  },
  actions: {
    gap: 10,
    marginTop: 22,
  },
  favoriteButton: {
    alignItems: 'center',
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    flexDirection: 'row',
    gap: 9,
    justifyContent: 'center',
    minHeight: 48,
  },
  favoriteHeart: {
    color: authPalette.charcoal,
    fontSize: 22,
  },
  favoriteHeartActive: {
    color: authPalette.coffee,
  },
  favoriteLabel: {
    color: authPalette.charcoal,
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 0.8,
  },
  deleteButton: {
    alignItems: 'center',
    justifyContent: 'center',
    minHeight: 42,
  },
  deleteText: {
    color: authPalette.error,
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 1,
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
  confirmDeleteButton: {
    alignItems: 'center',
    backgroundColor: authPalette.error,
    borderRadius: 8,
    justifyContent: 'center',
    minHeight: 42,
    paddingHorizontal: 13,
  },
  confirmDeleteText: {
    color: authPalette.white,
    fontSize: 9,
    fontWeight: '600',
  },
});
