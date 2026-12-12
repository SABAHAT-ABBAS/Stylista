import { router, useLocalSearchParams } from 'expo-router';
import { File, Paths } from 'expo-file-system';
import { useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Image,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { AppNavigationDrawer } from '@/components/app-navigation-drawer';
import { AuthMessage, authPalette } from '@/components/auth-ui';
import {
  ApiError,
  ClothingItem,
  deleteClothingItem,
  getApiErrorMessage,
  getClothingImageUrl,
  getClothingItem,
} from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';

export default function ClothingDetailScreen() {
  const { itemId } = useLocalSearchParams<{ itemId: string }>();
  const [item, setItem] = useState<ClothingItem | null>(null);
  const [imageUri, setImageUri] = useState<string | null>(null);
  const [imageError, setImageError] = useState('');
  const [loading, setLoading] = useState(true);
  const [imageLoading, setImageLoading] = useState(false);
  const [error, setError] = useState('');
  const [token, setToken] = useState<string | null>(null);
  const [retryCount, setRetryCount] = useState(0);

  useEffect(() => {
    let active = true;

    async function loadItem(): Promise<void> {
      setLoading(true);
      setError('');
      try {
        const savedToken = await getAuthToken();
        if (!savedToken) {
          router.replace('/login');
          return;
        }
        if (!Number.isSafeInteger(Number(itemId)) || Number(itemId) <= 0) {
          throw new Error('This clothing item could not be found.');
        }
        const loadedItem = await getClothingItem(
          savedToken,
          Number(itemId)
        );

        if (active) {
          setToken(savedToken);
          setItem(loadedItem);
          setImageUri(null);
          setImageError('');
        }

        if (loadedItem.ImageUrl || loadedItem.ImagePath) {
          setImageLoading(true);
          const imageUrl = getClothingImageUrl(
            loadedItem.ImageUrl ?? loadedItem.ImagePath ?? ''
          );
          const filename = loadedItem.ImagePath?.split('/').pop();
          if (!filename || !/^[0-9a-f]{32}\.(jpg|png|webp)$/.test(filename)) {
            if (active) {
              setImageError('The saved image path is invalid.');
            }
          } else {
            try {
              const cachedImage = await File.downloadFileAsync(
                imageUrl,
                new File(
                  Paths.cache,
                  `wardrobe-detail-${loadedItem.ItemId}-${filename}`
                ),
                {
                  headers: { Authorization: `Bearer ${savedToken}` },
                  idempotent: true,
                }
              );
              if (active) {
                setImageUri(cachedImage.uri);
              }
            } catch (downloadError) {
              if (active) {
                setImageError(getApiErrorMessage(downloadError));
              }
            }
          }
        }
      } catch (loadError) {
        if (active) {
          if (loadError instanceof ApiError && loadError.status === 401) {
            await clearAuthToken();
            router.replace('/login');
            return;
          }
          setError(getApiErrorMessage(loadError));
        }
      } finally {
        if (active) {
          setLoading(false);
          setImageLoading(false);
        }
      }
    }

    void loadItem();
    return () => {
      active = false;
    };
  }, [itemId, retryCount]);

  async function handleDelete(): Promise<void> {
    if (!token || !item) {
      return;
    }
    try {
      await deleteClothingItem(token, item.ItemId);
      Alert.alert('Item removed', 'The clothing item was deleted.');
      router.replace('/wardrobe');
    } catch (deleteError) {
      if (deleteError instanceof ApiError && deleteError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
        return;
      }
      setError(getApiErrorMessage(deleteError));
    }
  }

  function confirmDelete(): void {
    Alert.alert(
      'Remove this item?',
      'This will permanently remove the item from your wardrobe.',
      [
        { text: 'CANCEL', style: 'cancel' },
        {
          text: 'DELETE',
          style: 'destructive',
          onPress: () => void handleDelete(),
        },
      ]
    );
  }

  const createdDate = item?.CreatedAt
    ? new Date(item.CreatedAt).toLocaleDateString()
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
        </View>

        {loading ? (
          <View style={styles.status}>
            <ActivityIndicator color={authPalette.coffee} size="large" />
            <Text style={styles.mutedText}>Loading clothing details...</Text>
          </View>
        ) : error && !item ? (
          <View style={styles.status}>
            <AuthMessage message={error} />
            <Pressable
              accessibilityRole="button"
              onPress={() => setRetryCount((current) => current + 1)}
              style={styles.secondaryButton}
            >
              <Text style={styles.actionText}>TRY AGAIN</Text>
            </Pressable>
          </View>
        ) : item ? (
          <>
            <View style={styles.photoFrame}>
              {imageLoading ? (
                <ActivityIndicator
                  color={authPalette.coffee}
                  style={styles.imageLoading}
                />
              ) : null}
              {imageUri ? (
                <Image
                  accessibilityLabel={
                    item.ItemName ?? `${item.CategoryName} photograph`
                  }
                  onError={(event) => {
                    setImageError(event.nativeEvent.error);
                    setImageUri(null);
                  }}
                  onLoad={() => setImageError('')}
                  source={{ uri: imageUri }}
                  style={styles.photo}
                />
              ) : (
                <Text style={styles.photoFallback}>
                  {imageError || 'No photograph uploaded'}
                </Text>
              )}
            </View>
            <View style={styles.detailsCard}>
              <Text style={styles.eyebrow}>{item.CategoryName}</Text>
              <Text style={styles.title}>
                {item.ItemName || 'Untitled piece'}
              </Text>
              <DetailRow label="COLOUR" value={item.Color} />
              <DetailRow label="STYLE" value={item.Style} />
              <DetailRow label="DATE ADDED" value={createdDate} />
            </View>
            {error ? <AuthMessage message={error} /> : null}
            <View style={styles.actions}>
              <Pressable
                accessibilityRole="button"
                onPress={() =>
                  router.push(`/wardrobe?editItemId=${item.ItemId}`)
                }
                style={styles.primaryButton}
              >
                <Text style={styles.primaryText}>EDIT ITEM</Text>
              </Pressable>
              <Pressable
                accessibilityRole="button"
                onPress={confirmDelete}
                style={styles.deleteButton}
              >
                <Text style={styles.deleteText}>DELETE ITEM</Text>
              </Pressable>
            </View>
          </>
        ) : null}
      </ScrollView>
    </SafeAreaView>
  );
}

function DetailRow({ label, value }: { label: string; value: string | null }) {
  return (
    <View style={styles.detailRow}>
      <Text style={styles.detailLabel}>{label}</Text>
      <Text style={styles.detailValue}>{value || 'Not specified'}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    backgroundColor: authPalette.background,
    flex: 1,
  },
  content: {
    padding: 24,
    paddingBottom: 48,
  },
  header: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 24,
  },
  backButton: {
    borderColor: authPalette.border,
    borderRadius: 9,
    borderWidth: 1,
    paddingHorizontal: 13,
    paddingVertical: 10,
  },
  backText: {
    color: authPalette.charcoal,
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 1,
  },
  logo: {
    color: authPalette.charcoal,
    fontSize: 25,
    fontWeight: '600',
    letterSpacing: -1,
  },
  status: {
    alignItems: 'center',
    gap: 18,
    marginTop: 60,
  },
  mutedText: {
    color: authPalette.muted,
    fontSize: 14,
  },
  photoFrame: {
    alignItems: 'center',
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 18,
    borderWidth: 1,
    height: 360,
    justifyContent: 'center',
    overflow: 'hidden',
    width: '100%',
  },
  imageLoading: {
    position: 'absolute',
    zIndex: 1,
  },
  photo: {
    height: '100%',
    width: '100%',
  },
  photoFallback: {
    color: authPalette.muted,
    fontSize: 13,
    padding: 24,
    textAlign: 'center',
  },
  detailsCard: {
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 18,
    borderWidth: 1,
    marginTop: 18,
    padding: 20,
  },
  eyebrow: {
    color: authPalette.coffee,
    fontSize: 10,
    letterSpacing: 1.5,
    textTransform: 'uppercase',
  },
  title: {
    color: authPalette.charcoal,
    fontSize: 28,
    fontWeight: '500',
    marginBottom: 18,
    marginTop: 6,
  },
  detailRow: {
    borderTopColor: authPalette.border,
    borderTopWidth: 1,
    paddingVertical: 12,
  },
  detailLabel: {
    color: authPalette.muted,
    fontSize: 9,
    letterSpacing: 1.2,
  },
  detailValue: {
    color: authPalette.charcoal,
    fontSize: 14,
    marginTop: 5,
  },
  actions: {
    gap: 10,
    marginTop: 18,
  },
  primaryButton: {
    alignItems: 'center',
    backgroundColor: authPalette.charcoal,
    borderRadius: 10,
    justifyContent: 'center',
    minHeight: 50,
  },
  primaryText: {
    color: authPalette.white,
    fontSize: 11,
    fontWeight: '600',
    letterSpacing: 1.2,
  },
  secondaryButton: {
    alignItems: 'center',
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    justifyContent: 'center',
    minHeight: 48,
    paddingHorizontal: 16,
  },
  actionText: {
    color: authPalette.charcoal,
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 1.1,
  },
  deleteButton: {
    alignItems: 'center',
    justifyContent: 'center',
    minHeight: 44,
  },
  deleteText: {
    color: authPalette.error,
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 1.1,
  },
});
