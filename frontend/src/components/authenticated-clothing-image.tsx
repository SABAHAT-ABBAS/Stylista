import { File, Paths } from 'expo-file-system';
import { useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Image,
  StyleSheet,
  Text,
  View,
  type StyleProp,
  type ViewStyle,
} from 'react-native';

import { authPalette } from '@/components/auth-ui';
import {
  ClothingItem,
  getApiErrorMessage,
  getClothingCutoutUrl,
  getClothingImageUrl,
} from '@/lib/api';

const cutoutCache = new Map<string, Promise<string | null>>();

export function AuthenticatedClothingImage({
  item,
  token,
  style,
  preferCutout = false,
}: {
  item: ClothingItem;
  token: string;
  style?: StyleProp<ViewStyle>;
  preferCutout?: boolean;
}) {
  const [imageUri, setImageUri] = useState<string | null>(null);
  const [loading, setLoading] = useState(
    Boolean(item.ImagePath || item.ImageUrl)
  );
  const [error, setError] = useState('');
  const [cutoutFallback, setCutoutFallback] = useState(false);

  useEffect(() => {
    let active = true;

    if (!item.ImagePath && !item.ImageUrl) {
      return () => {
        active = false;
      };
    }

    async function downloadImage(): Promise<void> {
      setLoading(true);
      setError('');
      setCutoutFallback(false);
      setImageUri(null);
      try {
        const imagePath = item.ImagePath ?? item.ImageUrl ?? '';
        const filename = imagePath.split('/').pop();
        if (!filename || !/^[0-9a-f]{32}\.(jpg|png|webp)$/i.test(filename)) {
          throw new Error('The saved image path is invalid.');
        }

        const headers = { Authorization: `Bearer ${token}` };
        if (preferCutout) {
          const cacheKey = `${item.ItemId}:${filename}`;
          let cachedCutout = cutoutCache.get(cacheKey);
          if (!cachedCutout) {
            cachedCutout = File.downloadFileAsync(
              getClothingCutoutUrl(item.ItemId),
              new File(
                Paths.cache,
                `outfit-cutout-${item.ItemId}-${filename}.png`
              ),
              { headers, idempotent: true }
            )
              .then((file) => file.uri)
              .catch(() => null);
            cutoutCache.set(cacheKey, cachedCutout);
          }
          const cutoutUri = await cachedCutout;
          if (cutoutUri) {
            if (active) {
              setImageUri(cutoutUri);
            }
            return;
          }
          if (active) {
            setCutoutFallback(true);
          }
        }

        const cached = await File.downloadFileAsync(
          getClothingImageUrl(item.ImageUrl ?? imagePath),
          new File(Paths.cache, `outfit-clothing-${item.ItemId}-${filename}`),
          { headers, idempotent: true }
        );
        if (active) {
          setImageUri(cached.uri);
        }
      } catch (imageError) {
        if (active) {
          setError(getApiErrorMessage(imageError));
        }
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    }

    void downloadImage();
    return () => {
      active = false;
    };
  }, [item.ImagePath, item.ImageUrl, item.ItemId, preferCutout, token]);

  const hasImage = Boolean(item.ImagePath || item.ImageUrl);

  return (
    <View style={[styles.frame, preferCutout && styles.flatLayFrame, style]}>
      {hasImage && imageUri ? (
        <Image
          accessibilityLabel={item.ItemName ?? item.CategoryName}
          resizeMode="contain"
          source={{ uri: imageUri }}
          style={styles.image}
        />
      ) : hasImage && loading ? (
        <ActivityIndicator color={authPalette.rose} />
      ) : (
        <Text style={styles.fallback}>{error || 'No image'}</Text>
      )}
      {preferCutout && cutoutFallback ? (
        <Text style={styles.cutoutNotice}>
          Original photo shown; isolation unavailable
        </Text>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  frame: {
    alignItems: 'center',
    backgroundColor: '#FFFFFF',
    borderRadius: 12,
    justifyContent: 'center',
    overflow: 'hidden',
  },
  flatLayFrame: {
    backgroundColor: 'transparent',
    borderRadius: 0,
    overflow: 'visible',
  },
  image: {
    height: '100%',
    width: '100%',
  },
  fallback: {
    color: authPalette.muted,
    fontSize: 10,
    padding: 8,
    textAlign: 'center',
  },
  cutoutNotice: {
    color: authPalette.muted,
    fontSize: 8,
    marginTop: 2,
    textAlign: 'center',
  },
});
