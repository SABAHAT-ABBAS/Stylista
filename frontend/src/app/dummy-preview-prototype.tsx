import { router, useLocalSearchParams } from 'expo-router';
import { useEffect, useMemo, useState } from 'react';
import {
  ActivityIndicator,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { DummyOutfitComposition } from '@/components/dummy-outfit-composition';
import { AppNavigationDrawer } from '@/components/app-navigation-drawer';
import { AuthMessage, authPalette } from '@/components/auth-ui';
import {
  ApiError,
  ClothingItem,
  getApiErrorMessage,
  getClothingItems,
} from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';

export default function DummyOutfitPreviewScreen() {
  const params = useLocalSearchParams<{ itemIds?: string | string[] }>();
  const rawItemIds = Array.isArray(params.itemIds)
    ? params.itemIds[0] ?? ''
    : params.itemIds ?? '';
  const itemIds = useMemo(
    () =>
      [...new Set(
        rawItemIds
          .split(',')
          .map(Number)
          .filter((id) => Number.isSafeInteger(id) && id > 0),
      )],
    [rawItemIds],
  );
  const itemIdsKey = itemIds.join(',');
  const [items, setItems] = useState<ClothingItem[]>([]);
  const [token, setToken] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;

    async function loadSelectedItems(): Promise<void> {
      setLoading(true);
      setError('');
      setItems([]);
      setToken('');
      if (!itemIdsKey) {
        setError('Open this preview from an outfit with selected wardrobe items.');
        setLoading(false);
        return;
      }

      try {
        const savedToken = await getAuthToken();
        if (!savedToken) {
          router.replace('/login');
          return;
        }
        const wardrobe = await getClothingItems(savedToken);
        const byId = new Map(wardrobe.map((item) => [item.ItemId, item]));
        const selected = itemIds.flatMap((id) => {
          const item = byId.get(id);
          return item ? [item] : [];
        });
        if (active) {
          setToken(savedToken);
          setItems(selected);
          if (selected.length !== itemIds.length) {
            setError('Some selected wardrobe items are no longer available.');
          }
        }
      } catch (loadError) {
        if (loadError instanceof ApiError && loadError.status === 401) {
          await clearAuthToken();
          router.replace('/login');
          return;
        }
        if (active) {
          setError(getApiErrorMessage(loadError));
        }
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    }

    void loadSelectedItems();
    return () => {
      active = false;
    };
  }, [itemIdsKey, itemIds]);

  return (
    <SafeAreaView style={styles.safeArea}>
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

        <Text style={styles.eyebrow}>YOUR WARDROBE, STYLED TOGETHER</Text>
        <Text style={styles.title}>Outfit Preview on a Dummy</Text>
        <Text style={styles.subtitle}>
          See your selected wardrobe pieces composed on a neutral, headless
          tailor&apos;s display form.
        </Text>

        {loading ? (
          <View style={styles.loadingCard}>
            <ActivityIndicator color={authPalette.rose} />
            <Text style={styles.loadingText}>Loading selected wardrobe items…</Text>
          </View>
        ) : (
          <>
            {error ? <AuthMessage message={error} /> : null}
            <DummyOutfitComposition items={items} token={token} />
          </>
        )}

        <Pressable
          accessibilityRole="button"
          onPress={() => router.back()}
          style={styles.returnButton}
        >
          <Text style={styles.returnButtonText}>RETURN TO OUTFIT BUILDER</Text>
        </Pressable>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    backgroundColor: '#FAF7F2',
    flex: 1,
  },
  content: {
    gap: 16,
    padding: 20,
    paddingBottom: 36,
  },
  header: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  backButton: {
    paddingHorizontal: 10,
    paddingVertical: 8,
  },
  backText: {
    color: authPalette.charcoal,
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.6,
  },
  logo: {
    color: authPalette.charcoal,
    fontSize: 20,
    fontWeight: '700',
  },
  eyebrow: {
    color: authPalette.rose,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 1,
    marginTop: 16,
  },
  title: {
    color: authPalette.charcoal,
    fontSize: 26,
    fontWeight: '700',
  },
  subtitle: {
    color: authPalette.muted,
    fontSize: 14,
    lineHeight: 20,
  },
  loadingCard: {
    alignItems: 'center',
    backgroundColor: '#FFFFFF',
    borderColor: '#E8DED4',
    borderRadius: 16,
    borderWidth: 1,
    flexDirection: 'row',
    gap: 12,
    padding: 18,
  },
  loadingText: {
    color: authPalette.muted,
    fontSize: 12,
  },
  returnButton: {
    alignItems: 'center',
    backgroundColor: authPalette.charcoal,
    borderRadius: 12,
    marginTop: 2,
    paddingHorizontal: 16,
    paddingVertical: 13,
  },
  returnButtonText: {
    color: '#FFFFFF',
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.5,
  },
});
