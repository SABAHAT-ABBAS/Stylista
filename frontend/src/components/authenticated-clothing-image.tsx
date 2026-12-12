import { Image as ExpoImage } from 'expo-image';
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

// At most a few downloads at once: each new cut-out makes the server run an AI
// model, and opening the wardrobe used to fire dozens of them together.
const MAX_PARALLEL_DOWNLOADS = 3;
let activeDownloads = 0;
const waitingDownloads: (() => void)[] = [];

async function withDownloadSlot<T>(task: () => Promise<T>): Promise<T> {
  if (activeDownloads >= MAX_PARALLEL_DOWNLOADS) {
    await new Promise<void>((resolve) => waitingDownloads.push(resolve));
  }
  activeDownloads += 1;
  try {
    return await task();
  } finally {
    activeDownloads -= 1;
    waitingDownloads.shift()?.();
  }
}

// Retry a dropped connection (cut-outs are generated on first request and can
// take a few seconds each).
function downloadWithRetry(
  url: string,
  target: File,
  headers: Record<string, string>
): Promise<File> {
  if (target.exists) {
    return Promise.resolve(target);
  }
  return withDownloadSlot(() => downloadOnce(url, target, headers));
}

async function downloadOnce(
  url: string,
  target: File,
  headers: Record<string, string>
): Promise<File> {
  if (target.exists) {
    return target;
  }
  for (let attempt = 1; ; attempt += 1) {
    try {
      return await File.downloadFileAsync(url, target, { headers, idempotent: true });
    } catch (error) {
      if (attempt >= 3) throw error;
      await new Promise((resolve) => setTimeout(resolve, 800 * attempt));
    }
  }
}

export function AuthenticatedClothingImage({
  item,
  token,
  style,
  preferCutout = false,
  cutoutOnly = false,
  align,
  onAspectRatio,
}: {
  item: ClothingItem;
  token: string;
  style?: StyleProp<ViewStyle>;
  preferCutout?: boolean;
  cutoutOnly?: boolean;
  /** Pin the garment to the top/bottom of its box (used by the on-body view). */
  align?: 'top' | 'bottom' | 'center';
  /** Reports the loaded photo's width / height. */
  onAspectRatio?: (ratio: number) => void;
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
            cachedCutout = downloadWithRetry(
              getClothingCutoutUrl(item.ItemId),
              new File(
                Paths.cache,
                `outfit-cutout3-${item.ItemId}-${filename}.png`
              ),
              headers
            )
              .then((file) => file.uri)
            .catch(() => {
              cutoutCache.delete(cacheKey);
              return null;
            });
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
          if (cutoutOnly) {
            if (active) setError('Cut-out unavailable');
            return;
          }
        }

        const cached = await downloadWithRetry(
          getClothingImageUrl(item.ImageUrl ?? imagePath),
          new File(Paths.cache, `outfit-clothing-${item.ItemId}-${filename}`),
          headers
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
  }, [item.ImagePath, item.ImageUrl, item.ItemId, preferCutout, cutoutOnly, token]);

  const hasImage = Boolean(item.ImagePath || item.ImageUrl);

  return (
    <View style={[styles.frame, preferCutout && styles.flatLayFrame, style]}>
      {hasImage && imageUri && align ? (
        <ExpoImage
          accessibilityLabel={item.ItemName ?? item.CategoryName}
          contentFit="contain"
          contentPosition={align}
          onLoad={(event) => {
            const { width, height } = event.source;
            if (onAspectRatio && width > 0 && height > 0) {
              onAspectRatio(width / height);
            }
          }}
          source={{ uri: imageUri }}
          style={styles.image}
        />
      ) : hasImage && imageUri ? (
        <Image
          accessibilityLabel={item.ItemName ?? item.CategoryName}
          resizeMode="contain"
          source={{ uri: imageUri }}
          style={styles.image}
        />
      ) : hasImage && loading ? (
        <ActivityIndicator color={authPalette.coffee} />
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
    backgroundColor: authPalette.white,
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
