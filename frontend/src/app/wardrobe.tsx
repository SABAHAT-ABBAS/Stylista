import { router, useLocalSearchParams } from 'expo-router';
import * as ImagePicker from 'expo-image-picker';
import { File, Paths } from 'expo-file-system';
import { useEffect, useRef, useState } from 'react';
import { MaterialCommunityIcons } from '@expo/vector-icons';
import {
  ActivityIndicator,
  Alert,
  BackHandler,
  Image,
  KeyboardAvoidingView,
  Modal,
  Pressable,
  Platform,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  Vibration,
  View,
  useWindowDimensions,
  type ViewInstance,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { AuthMessage, authPalette } from '@/components/auth-ui';
import { AppNavigationDrawer } from '@/components/app-navigation-drawer';
import {
  ApiError,
  ClothingCategory,
  ClothingImageUpload,
  ClothingItem,
  bulkDeleteClothingItems,
  createClothingItem,
  deleteClothingItem,
  getApiErrorMessage,
  getClothingCategories,
  getClothingImageUrl,
  getClothingItems,
  getCurrentUser,
  getSeasonSuggestion,
  updateClothingFavorite,
  updateClothingLaundryStatus,
  updateClothingItem,
  detectClothing,
  createClothingFromPhoto,
  updateClothingCategory,
  type AutoClothingResult,
} from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';
import {
  filterAndSortClothingItems,
  matchesClothingSearch,
  type ClothingSortOrder,
} from '@/lib/wardrobe-search';

const MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024;
const LONG_PRESS_DELAY_MS = 350;
const SORT_MENU_WIDTH = 248;
const SORT_MENU_HEIGHT = 232;
type FavoriteToastState = {
  itemId: number;
  isFavorite: boolean;
  placement: 'card' | 'bottom';
};

const SORT_OPTIONS: { label: string; value: ClothingSortOrder }[] = [
  { label: 'Recently Added', value: 'recent' },
  { label: 'Oldest First', value: 'oldest' },
  { label: 'Name A–Z', value: 'name-asc' },
  { label: 'Name Z–A', value: 'name-desc' },
];

const CLOTHING_STYLE_OPTIONS = [
  ['casual', 'Casual'],
  ['semi-formal', 'Semi-formal'],
  ['formal', 'Formal'],
  ['festive', 'Festive'],
  ['bridal', 'Bridal'],
] as const;

const CATEGORY_NOUNS: Record<string, string> = {
  Tops: 'top',
  Bottoms: 'trousers',
  Dresses: 'dress',
  Outerwear: 'jacket',
  Shoes: 'shoes',
  Bags: 'bag',
  Accessories: 'accessory',
  'Kurta (Men)': 'kurta',
  'Saree Blouse': 'blouse',
};

function categoryNoun(categoryName: string): string {
  return CATEGORY_NOUNS[categoryName] ?? categoryName.toLowerCase();
}

export default function WardrobeScreen() {
  const { height: windowHeight, width: windowWidth } = useWindowDimensions();
  const { editItemId } = useLocalSearchParams<{ editItemId?: string }>();
  const [categories, setCategories] = useState<ClothingCategory[]>([]);
  const [items, setItems] = useState<ClothingItem[]>([]);
  const [token, setToken] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [feedback, setFeedback] = useState('');
  const [feedbackType, setFeedbackType] = useState<'error' | 'success'>('success');
  const [favoriteToast, setFavoriteToast] =
    useState<FavoriteToastState | null>(null);
  const [imageErrors, setImageErrors] = useState<Record<number, string>>({});
  const [loadingImages, setLoadingImages] = useState<Record<number, boolean>>(
    {}
  );
  const [imageUris, setImageUris] = useState<Record<number, string>>({});
  const [editingItemId, setEditingItemId] = useState<number | null>(null);
  const [categoryId, setCategoryId] = useState<number | null>(null);
  const [itemName, setItemName] = useState('');
  const [color, setColor] = useState('');
  const [style, setStyle] = useState('');
  const [season, setSeason] = useState<'summer' | 'winter' | 'all_seasons'>('all_seasons');
  const [seasonWasManuallySelected, setSeasonWasManuallySelected] = useState(false);
  const [seasonSuggestionReason, setSeasonSuggestionReason] = useState('');
  const seasonSuggestionRequest = useRef(0);
  const [selectedImage, setSelectedImage] =
    useState<ClothingImageUpload | null>(null);
  const [editCategoryId, setEditCategoryId] = useState<number | null>(null);
  const [editItemName, setEditItemName] = useState('');
  const [editColor, setEditColor] = useState('');
  const [editStyle, setEditStyle] = useState('');
  const [editSeason, setEditSeason] = useState<'summer' | 'winter' | 'all_seasons'>('all_seasons');
  const [editSelectedImage, setEditSelectedImage] =
    useState<ClothingImageUpload | null>(null);
  const [editSaving, setEditSaving] = useState(false);
  const [autoProgress, setAutoProgress] = useState('');
  const [recentAdds, setRecentAdds] = useState<
    (AutoClothingResult & { localUri: string })[]
  >([]);
  const [showManualForm, setShowManualForm] = useState(false);
  const [fixingItemId, setFixingItemId] = useState<number | null>(null);
  const [allTypesFor, setAllTypesFor] = useState<number | null>(null);
  const [recentEditId, setRecentEditId] = useState<number | null>(null);
  const [recentEditName, setRecentEditName] = useState('');
  const [recentEditCategoryId, setRecentEditCategoryId] = useState<number | null>(null);
  const [recentEditStyle, setRecentEditStyle] = useState('');
  const [recentEditSeason, setRecentEditSeason] =
    useState<'summer' | 'winter' | 'all_seasons'>('all_seasons');
  const [recentSavingIds, setRecentSavingIds] = useState<Set<number>>(
    () => new Set()
  );
  const [searchText, setSearchText] = useState('');
  const [filterCategoryId, setFilterCategoryId] = useState<number | null>(null);
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [seasonFilter, setSeasonFilter] = useState<'all' | 'summer' | 'winter' | 'all_seasons'>('all');
  const [favoriteSavingIds, setFavoriteSavingIds] = useState<Set<number>>(
    () => new Set()
  );
  const [laundrySavingIds, setLaundrySavingIds] = useState<Set<number>>(
    () => new Set()
  );
  const favoriteToastTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(
    null
  );
  const [sortOrder, setSortOrder] = useState<ClothingSortOrder>('recent');
  const [sortMenuOpen, setSortMenuOpen] = useState(false);
  const [sortMenuPosition, setSortMenuPosition] = useState({ top: 0, left: 0 });
  const sortButtonRef = useRef<ViewInstance>(null);
  const [selectionMode, setSelectionMode] = useState(false);
  const [selectedItemIds, setSelectedItemIds] = useState<Set<number>>(
    () => new Set()
  );
  const suppressNextPressRef = useRef<number | null>(null);
  const [bulkDeleting, setBulkDeleting] = useState(false);

  const editingItem = items.find((item) => item.ItemId === editingItemId);
  const favoriteCount = items.filter((item) => item.IsFavorite).length;
  const selectedItems = items.filter((item) =>
    selectedItemIds.has(item.ItemId)
  );
  const visibleItems = filterAndSortClothingItems(items, {
    categoryId: filterCategoryId,
    favoritesOnly,
    searchText,
    sortOrder,
    season: seasonFilter,
  });
  useEffect(() => {
    if (!token || !showManualForm || seasonWasManuallySelected) {
      return;
    }
    const requestId = seasonSuggestionRequest.current + 1;
    seasonSuggestionRequest.current = requestId;
    const timeout = setTimeout(() => {
      void getSeasonSuggestion(token, {
        category_id: categoryId ?? undefined,
        item_name: itemName,
        color,
        style,
      }).then((suggestion) => {
        if (seasonSuggestionRequest.current !== requestId) return;
        setSeason(suggestion.season);
        setSeasonSuggestionReason(suggestion.reason);
      }).catch((suggestionError: unknown) => {
        if (seasonSuggestionRequest.current === requestId) {
          setError(getApiErrorMessage(suggestionError));
        }
      });
    }, 300);
    return () => {
      clearTimeout(timeout);
      if (seasonSuggestionRequest.current === requestId) {
        seasonSuggestionRequest.current += 1;
      }
    };
  }, [
    categoryId,
    color,
    itemName,
    seasonWasManuallySelected,
    showManualForm,
    style,
    token,
  ]);
  useEffect(() => {
    if (!editItemId || loading) {
      return;
    }

    const item = items.find((candidate) => candidate.ItemId === Number(editItemId));
    if (item) {
      startEditing(item);
    }
    router.setParams({ editItemId: undefined });
  }, [editItemId, items, loading]);

  useEffect(
    () => () => {
      if (favoriteToastTimeoutRef.current) {
        clearTimeout(favoriteToastTimeoutRef.current);
      }
    },
    []
  );

  useEffect(() => {
    if (!selectionMode) {
      return undefined;
    }
    const subscription = BackHandler.addEventListener(
      'hardwareBackPress',
      () => {
        setSelectionMode(false);
        setSelectedItemIds(new Set());
        return true;
      }
    );
    return () => subscription.remove();
  }, [selectionMode]);

  async function retrieveWardrobe(): Promise<{
    token: string;
    categories: ClothingCategory[];
    items: ClothingItem[];
  } | null> {
    const savedToken = await getAuthToken();
    if (!savedToken) {
      router.replace('/login');
      return null;
    }

    try {
      await getCurrentUser(savedToken);
      const [categories, items] = await Promise.all([
        getClothingCategories(savedToken),
        getClothingItems(savedToken),
      ]);
      return { token: savedToken, categories, items };
    } catch (requestError) {
      if (requestError instanceof ApiError && requestError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
        return null;
      }

      throw requestError;
    }
  }

  useEffect(() => {
    let active = true;

    void retrieveWardrobe()
      .then((wardrobe) => {
        if (active && wardrobe) {
          setToken(wardrobe.token);
          setCategories(wardrobe.categories);
          setItems(wardrobe.items);
          setError('');
        }
      })
      .catch((requestError: unknown) => {
        if (active) {
          setError(getApiErrorMessage(requestError));
        }
      })
      .finally(() => {
        if (active) {
          setLoading(false);
        }
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;

    async function downloadImages(): Promise<void> {
      if (!token) {
        return;
      }

      const itemsWithImages = items.filter(
        (item) => item.ImageUrl || item.ImagePath
      );
      // Download at most 4 photos at a time (22 at once overloads phone Wi-Fi),
      // reuse photos already on the phone, and retry a dropped connection.
      async function downloadOne(item: ClothingItem): Promise<void> {
          const imageUrl = getClothingImageUrl(
            item.ImageUrl ?? item.ImagePath ?? ''
          );
          const filename = item.ImagePath?.split('/').pop();

          setLoadingImages((current) => ({
            ...current,
            [item.ItemId]: true,
          }));
          setImageErrors((current) => ({ ...current, [item.ItemId]: '' }));
          console.info('[WardrobeImage] authenticated download started', {
            itemId: item.ItemId,
            imageUrl,
            hasBearerToken: true,
          });

          try {
            if (!filename || !/^[0-9a-f]{32}\.(jpg|png|webp)$/.test(filename)) {
              throw new Error('The saved image path is invalid.');
            }

            const target = new File(Paths.cache, `wardrobe-${item.ItemId}-${filename}`);
            let cachedImage: File | null = target.exists ? target : null;
            for (let attempt = 1; !cachedImage; attempt += 1) {
              try {
                cachedImage = await File.downloadFileAsync(imageUrl, target, {
                  headers: {
                    Authorization: `Bearer ${token}`,
                  },
                  idempotent: true,
                });
              } catch (downloadError) {
                if (attempt >= 3) {
                  throw downloadError;
                }
                await new Promise((resolve) => setTimeout(resolve, 700 * attempt));
              }
            }

            if (active) {
              console.info('[WardrobeImage] authenticated download complete', {
                itemId: item.ItemId,
                localUri: cachedImage.uri,
              });
              setImageUris((current) => ({
                ...current,
                [item.ItemId]: cachedImage.uri,
              }));
            }
          } catch (imageError) {
            if (active) {
              const message = getApiErrorMessage(imageError);
              console.warn('[WardrobeImage] authenticated download failed', {
                itemId: item.ItemId,
                imageUrl,
                message,
              });
              setImageUris((current) => {
                const next = { ...current };
                delete next[item.ItemId];
                return next;
              });
              setImageErrors((current) => ({
                ...current,
                [item.ItemId]: message,
              }));
            }
          } finally {
            if (active) {
              setLoadingImages((current) => ({
                ...current,
                [item.ItemId]: false,
              }));
            }
          }
      }

      const queue = [...itemsWithImages];
      await Promise.all(
        Array.from({ length: Math.min(4, queue.length) }, async () => {
          for (let next = queue.shift(); next; next = queue.shift()) {
            await downloadOne(next);
          }
        })
      );
    }

    void downloadImages();
    return () => {
      active = false;
    };
  }, [items, token]);

  async function handleRetry(): Promise<void> {
    setError('');
    setLoading(true);

    try {
      const wardrobe = await retrieveWardrobe();
      if (wardrobe) {
        setToken(wardrobe.token);
        setCategories(wardrobe.categories);
        setItems(wardrobe.items);
      }
    } catch (requestError) {
      setError(getApiErrorMessage(requestError));
    } finally {
      setLoading(false);
    }
  }

  async function handleChooseImage(target: 'add' | 'edit'): Promise<void> {
    if (target === 'edit') {
      setFeedback('');
    } else {
      setError('');
    }

    try {
      const result = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ['images'],
        allowsEditing: true,
        quality: 0.8,
      });

      if (result.canceled) {
        return;
      }

      const asset = result.assets[0];
      if (asset.fileSize && asset.fileSize > MAX_IMAGE_SIZE_BYTES) {
        if (target === 'edit') {
          setFeedback('Choose an image that is 5 MB or smaller.');
          setFeedbackType('error');
        } else {
          setError('Choose an image that is 5 MB or smaller.');
        }
        return;
      }

      const image = {
        uri: asset.uri,
        fileName: asset.fileName ?? null,
        mimeType: asset.mimeType ?? null,
      };
      if (target === 'edit') {
        setEditSelectedImage(image);
      } else {
        setSelectedImage(image);
        void prefillFromPhoto(image);
      }
    } catch (pickerError) {
      if (target === 'edit') {
        setFeedback(getApiErrorMessage(pickerError));
        setFeedbackType('error');
      } else {
        setError(getApiErrorMessage(pickerError));
      }
    }
  }

  // Suggest a category and colour from the photo. Only fills fields the user
  // has not chosen yet, so the user always has the final say.
  async function prefillFromPhoto(image: ClothingImageUpload): Promise<void> {
    if (!token) {
      return;
    }
    try {
      const detected = await detectClothing(token, image);
      const best = detected.suggestions[0];
      if (best && best.confidence >= 0.35) {
        setCategoryId((current) => current ?? best.category_id);
      }
      if (detected.color_name) {
        setColor((current) => current || detected.color_name || '');
      }
      if (detected.item_name) {
        setItemName((current) => current || detected.item_name || '');
      }
      if (detected.formality) {
        setStyle((current) => current || detected.formality || '');
      }
    } catch {
      // Detection is optional; the user can still pick the category manually.
    }
  }

  // Photo-first adding: pick one or more photos; the garment model recognises
  // type, colour and style and saves each item straight away.
  async function handleAddPhotos(): Promise<void> {
    if (!token) {
      router.replace('/login');
      return;
    }
    setError('');
    let picked: ImagePicker.ImagePickerResult;
    try {
      picked = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ['images'],
        allowsMultipleSelection: true,
        selectionLimit: 10,
        quality: 0.8,
      });
    } catch (pickerError) {
      setError(getApiErrorMessage(pickerError));
      return;
    }
    if (picked.canceled || picked.assets.length === 0) {
      return;
    }

    const added: (AutoClothingResult & { localUri: string })[] = [];
    const failures: string[] = [];
    const assets = picked.assets;
    for (let index = 0; index < assets.length; index += 1) {
      const asset = assets[index];
      setAutoProgress(
        assets.length > 1
          ? `Recognising photo ${index + 1} of ${assets.length}…`
          : 'Recognising your item…'
      );
      if (asset.fileSize && asset.fileSize > MAX_IMAGE_SIZE_BYTES) {
        failures.push(`Photo ${index + 1} is larger than 5 MB.`);
        continue;
      }
      try {
        const result = await createClothingFromPhoto(token, {
          uri: asset.uri,
          fileName: asset.fileName ?? null,
          mimeType: asset.mimeType ?? null,
        });
        added.push({ ...result, localUri: asset.uri });
      } catch (uploadError) {
        if (uploadError instanceof ApiError && uploadError.status === 401) {
          await clearAuthToken();
          router.replace('/login');
          return;
        }
        failures.push(`Photo ${index + 1}: ${getApiErrorMessage(uploadError)}`);
      }
    }
    setAutoProgress('');
    setRecentAdds((current) => [...added, ...current].slice(0, 10));
    if (failures.length > 0) {
      setError(failures.join('\n'));
    }
    if (added.length > 0) {
      setFeedback(
        `Added ${added.length} item${added.length === 1 ? '' : 's'}. Check the details below — tap to fix anything.`
      );
      setFeedbackType('success');
      try {
        setItems(await getClothingItems(token));
      } catch {
        // The list refreshes on the next visit.
      }
    }
  }

  async function changeDetectedCategory(
    itemId: number,
    categoryId: number
  ): Promise<void> {
    if (!token) {
      return;
    }
    setFixingItemId(itemId);
    try {
      // Keep the detected colour, but rename "Silver palazzo" -> "Silver kurti".
      const entry = recentAdds.find((added) => added.item.ItemId === itemId);
      const category = categories.find((c) => c.CategoryId === categoryId);
      const colour = entry?.item.Color;
      const newName =
        colour && category
          ? `${colour.charAt(0).toUpperCase()}${colour.slice(1)} ${categoryNoun(category.CategoryName)}`
          : undefined;
      const updated = await updateClothingCategory(token, itemId, categoryId, newName);
      setAllTypesFor(null);
      setRecentAdds((current) =>
        current.map((entry) =>
          entry.item.ItemId === itemId
            ? {
                ...entry,
                item: updated,
                detection: { ...entry.detection, needs_review: false },
              }
            : entry
        )
      );
      setItems(await getClothingItems(token));
    } catch (fixError) {
      setError(getApiErrorMessage(fixError));
    } finally {
      setFixingItemId(null);
    }
  }

  function startRecentEditing(item: ClothingItem): void {
    setRecentEditId(item.ItemId);
    setRecentEditName(item.ItemName ?? '');
    setRecentEditCategoryId(item.CategoryId);
    setRecentEditStyle(item.Style ?? '');
    setRecentEditSeason(item.Season ?? 'all_seasons');
  }

  function cancelRecentEditing(): void {
    setRecentEditId(null);
    setRecentEditName('');
    setRecentEditCategoryId(null);
    setRecentEditStyle('');
    setRecentEditSeason('all_seasons');
  }

  async function confirmRecentItem(item: ClothingItem): Promise<void> {
    if (!token) {
      router.replace('/login');
      return;
    }

    const isEditing = recentEditId === item.ItemId;
    const trimmedName = isEditing
      ? recentEditName.trim()
      : (item.ItemName ?? '').trim();
    const categoryId = isEditing ? recentEditCategoryId : item.CategoryId;
    const itemStyle = isEditing ? recentEditStyle : item.Style;
    const itemSeason = isEditing ? recentEditSeason : item.Season;

    if (!trimmedName) {
      setError('Add a name before confirming this item.');
      return;
    }
    if (categoryId === null) {
      setError('Choose a category before confirming this item.');
      return;
    }

    setRecentSavingIds((current) => new Set(current).add(item.ItemId));
    try {
      await updateClothingItem(token, item.ItemId, {
        categoryId,
        itemName: trimmedName,
        color: item.Color ?? '',
        style: itemStyle ?? '',
        season: itemSeason ?? 'all_seasons',
      });
      setRecentAdds((current) =>
        current.filter((entry) => entry.item.ItemId !== item.ItemId)
      );
      setItems(await getClothingItems(token));
      cancelRecentEditing();
      setFeedback('Item confirmed and added to your wardrobe.');
      setFeedbackType('success');
    } catch (confirmError) {
      setError(getApiErrorMessage(confirmError));
    } finally {
      setRecentSavingIds((current) => {
        const next = new Set(current);
        next.delete(item.ItemId);
        return next;
      });
    }
  }

  async function confirmAllRecentItems(): Promise<void> {
    for (const entry of [...recentAdds]) {
      await confirmRecentItem(entry.item);
    }
  }

  function resetForm(): void {
    setCategoryId(null);
    setItemName('');
    setColor('');
    setStyle('');
    setSelectedImage(null);
    setSeason('all_seasons');
    setSeasonWasManuallySelected(false);
    setSeasonSuggestionReason('');
  }

  async function handleSave(): Promise<void> {
    if (!token) {
      router.replace('/login');
      return;
    }
    if (categoryId === null) {
      setError('Choose a clothing category.');
      return;
    }

    const trimmedItemName = itemName.trim();
    const trimmedColor = color.trim();
    const trimmedStyle = style.trim();
    const hasImage = selectedImage !== null;
    if (!trimmedItemName && !trimmedColor && !trimmedStyle && !hasImage) {
      setError('Add an item name, colour, style, or image.');
      return;
    }

    setSaving(true);
    setError('');

    try {
      const payload = {
        categoryId,
        itemName: trimmedItemName,
        color: trimmedColor,
        style: trimmedStyle,
        season,
      };

      await createClothingItem(token, payload, selectedImage);
      setItems(await getClothingItems(token));
      resetForm();
    } catch (saveError) {
      if (saveError instanceof ApiError && saveError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
        return;
      }
      setError(getApiErrorMessage(saveError));
    } finally {
      setSaving(false);
    }
  }

  function cancelEditing(): void {
    setEditingItemId(null);
    setEditCategoryId(null);
    setEditItemName('');
    setEditColor('');
    setEditStyle('');
    setEditSelectedImage(null);
    setEditSeason('all_seasons');
    setEditSaving(false);
  }

  async function handleSaveEdit(): Promise<void> {
    if (!token) {
      router.replace('/login');
      return;
    }
    if (!editingItem || editCategoryId === null) {
      setFeedback('Choose a clothing category.');
      setFeedbackType('error');
      return;
    }

    const trimmedItemName = editItemName.trim();
    const trimmedColor = editColor.trim();
    const trimmedStyle = editStyle.trim();
    const hasImage = editSelectedImage !== null || editingItem.ImagePath !== null;
    if (!trimmedItemName && !trimmedColor && !trimmedStyle && !hasImage) {
      setFeedback('Add an item name, colour, style, or image.');
      setFeedbackType('error');
      return;
    }

    setEditSaving(true);
    setFeedback('');
    try {
      const updatedItem = await updateClothingItem(
        token,
        editingItem.ItemId,
        {
          categoryId: editCategoryId,
          itemName: trimmedItemName,
          color: trimmedColor,
          style: trimmedStyle,
          season: editSeason,
        },
        editSelectedImage
      );
      if (editSelectedImage) {
        setImageUris((current) => {
          const next = { ...current };
          delete next[updatedItem.ItemId];
          return next;
        });
      }
      setItems((current) =>
        current.map((item) =>
          item.ItemId === updatedItem.ItemId ? updatedItem : item
        )
      );
      cancelEditing();
      setFeedback('Changes saved.');
      setFeedbackType('success');
    } catch (saveError) {
      if (saveError instanceof ApiError && saveError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
        return;
      }
      setFeedback(getApiErrorMessage(saveError));
      setFeedbackType('error');
    } finally {
      setEditSaving(false);
    }
  }

  async function toggleFavorite(item: ClothingItem): Promise<void> {
    if (!token) {
      router.replace('/login');
      return;
    }
    if (favoriteSavingIds.has(item.ItemId)) {
      return;
    }

    setFavoriteSavingIds((current) => new Set(current).add(item.ItemId));
    setError('');
    const nextFavorite = !item.IsFavorite;
    setItems((current) =>
      current.map((currentItem) =>
        currentItem.ItemId === item.ItemId
          ? { ...currentItem, IsFavorite: nextFavorite }
          : currentItem
      )
    );
    try {
      const updatedItem = await updateClothingFavorite(
        token,
        item.ItemId,
        nextFavorite
      );
      setItems((current) =>
        current.map((currentItem) =>
          currentItem.ItemId === updatedItem.ItemId
            ? updatedItem
            : currentItem
        )
      );
      if (favoriteToastTimeoutRef.current) {
        clearTimeout(favoriteToastTimeoutRef.current);
      }
      const remainsVisible =
        matchesClothingSearch(updatedItem, searchText) &&
        (filterCategoryId === null ||
          updatedItem.CategoryId === filterCategoryId) &&
        (!favoritesOnly || updatedItem.IsFavorite);
      setFavoriteToast({
        itemId: item.ItemId,
        isFavorite: updatedItem.IsFavorite,
        placement: remainsVisible ? 'card' : 'bottom',
      });
      favoriteToastTimeoutRef.current = setTimeout(
        () => setFavoriteToast(null),
        2000
      );
    } catch (favoriteError) {
      setItems((current) =>
        current.map((currentItem) =>
          currentItem.ItemId === item.ItemId
            ? { ...currentItem, IsFavorite: item.IsFavorite }
            : currentItem
        )
      );
      if (favoriteError instanceof ApiError && favoriteError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
        return;
      }
      setError(getApiErrorMessage(favoriteError));
    } finally {
      setFavoriteSavingIds((current) => {
        const next = new Set(current);
        next.delete(item.ItemId);
        return next;
      });
    }
  }

  async function toggleLaundryStatus(item: ClothingItem): Promise<void> {
    if (!token) {
      router.replace('/login');
      return;
    }
    if (laundrySavingIds.has(item.ItemId)) return;

    const nextIsInLaundry = !item.IsInLaundry;
    setLaundrySavingIds((current) => new Set(current).add(item.ItemId));
    setError('');
    setFeedback('');
    try {
      const updatedItem = await updateClothingLaundryStatus(
        token,
        item.ItemId,
        nextIsInLaundry,
      );
      setItems((current) =>
        current.map((currentItem) =>
          currentItem.ItemId === updatedItem.ItemId ? updatedItem : currentItem
        )
      );
      if (nextIsInLaundry) {
        setSelectedItemIds((current) => {
          const next = new Set(current);
          next.delete(item.ItemId);
          return next;
        });
      }
      setFeedback(
        nextIsInLaundry
          ? `${item.ItemName || item.CategoryName} moved to Laundry.`
          : `${item.ItemName || item.CategoryName} is Available again.`,
      );
      setFeedbackType('success');
    } catch (laundryError) {
      if (laundryError instanceof ApiError && laundryError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
        return;
      }
      setError(getApiErrorMessage(laundryError));
    } finally {
      setLaundrySavingIds((current) => {
        const next = new Set(current);
        next.delete(item.ItemId);
        return next;
      });
    }
  }

  async function performDelete(item: ClothingItem): Promise<void> {
    if (!token) {
      router.replace('/login');
      return;
    }

    setError('');
    try {
      await deleteClothingItem(token, item.ItemId);
      setItems((current) =>
        current.filter((currentItem) => currentItem.ItemId !== item.ItemId)
      );
      setSelectedItemIds((current) => {
        const next = new Set(current);
        next.delete(item.ItemId);
        return next;
      });
      if (editingItemId === item.ItemId) {
        cancelEditing();
      }
    } catch (deleteError) {
      if (deleteError instanceof ApiError && deleteError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
        return;
      }
      setError(getApiErrorMessage(deleteError));
    }
  }

  function confirmDelete(item: ClothingItem): void {
    Alert.alert(
      'Remove this item?',
      'This will remove the item from your digital wardrobe.',
      [
        { text: 'CANCEL', style: 'cancel' },
        {
          text: 'DELETE',
          style: 'destructive',
          onPress: () => void performDelete(item),
        },
      ]
    );
  }

  function exitSelectionMode(): void {
    setSelectionMode(false);
    setSelectedItemIds(new Set());
  }

  function handleItemLongPress(itemId: number): void {
    if (items.find((item) => item.ItemId === itemId)?.IsInLaundry) return;
    suppressNextPressRef.current = itemId;
    if (Platform.OS !== 'web') {
      try {
        Vibration.vibrate(25);
      } catch {
        // Ignore vibration failures on devices without haptic motor.
      }
    }
    setSelectionMode(true);
    setSelectedItemIds((current) => {
      const next = new Set(current);
      next.add(itemId);
      return next;
    });
  }

  function handleItemPressOut(itemId: number): void {
    if (suppressNextPressRef.current === itemId) {
      setTimeout(() => {
        if (suppressNextPressRef.current === itemId) {
          suppressNextPressRef.current = null;
        }
      }, 50);
    }
  }

  function handleItemPress(itemId: number): void {
    if (suppressNextPressRef.current === itemId) {
      suppressNextPressRef.current = null;
      return;
    }
    if (selectionMode) {
      toggleSelection(itemId);
    } else {
      router.push({
        pathname: '/clothing/[itemId]',
        params: { itemId: String(itemId) },
      });
    }
  }

  function handleCreateOutfitFromSelection(): void {
    const ids = Array.from(selectedItemIds);
    if (ids.length === 0) {
      return;
    }
    router.push({
      pathname: '/generated-outfits',
      params: { itemIds: ids.join(',') },
    });
  }

  function toggleSelection(itemId: number): void {
    if (items.find((item) => item.ItemId === itemId)?.IsInLaundry) return;
    setSelectedItemIds((current) => {
      const next = new Set(current);
      if (next.has(itemId)) {
        next.delete(itemId);
      } else {
        next.add(itemId);
      }
      return next;
    });
  }

  function toggleSelectAllVisible(): void {
    const visibleIds = visibleItems
      .filter((item) => !item.IsInLaundry)
      .map((item) => item.ItemId);
    const allVisibleSelected =
      visibleIds.length > 0 &&
      visibleIds.every((itemId) => selectedItemIds.has(itemId));
    setSelectedItemIds((current) => {
      const next = new Set(current);
      if (allVisibleSelected) {
        visibleIds.forEach((itemId) => next.delete(itemId));
      } else {
        visibleIds.forEach((itemId) => next.add(itemId));
      }
      return next;
    });
  }

  async function performBulkDelete(): Promise<void> {
    if (!token) {
      router.replace('/login');
      return;
    }

    const itemIds = Array.from(selectedItemIds);
    if (itemIds.length === 0) {
      return;
    }

    setBulkDeleting(true);
    setError('');
    try {
      const result = await bulkDeleteClothingItems(token, itemIds);
      const deletedIds = new Set(result.deleted_item_ids);
      setItems((current) =>
        current.filter((item) => !deletedIds.has(item.ItemId))
      );
      if (editingItemId !== null && deletedIds.has(editingItemId)) {
        cancelEditing();
      }
      if (result.deleted_item_ids.length > 0) {
        setSelectedItemIds(new Set());
        setSelectionMode(false);
      }

      const failedSummary = result.failed_items
        .map((failure) => `#${failure.item_id}: ${failure.reason}`)
        .join('\n');
      Alert.alert(
        result.failed_items.length === 0 ? 'Items deleted' : 'Deletion results',
        `${result.deleted_item_ids.length} of ${itemIds.length} items deleted.${
          failedSummary ? `\n\nNot deleted:\n${failedSummary}` : ''
        }`
      );
      if (result.failed_items.length > 0 && result.deleted_item_ids.length === 0) {
        setError('No selected items could be deleted. Review the results and try again.');
      }
    } catch (deleteError) {
      if (deleteError instanceof ApiError && deleteError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
        return;
      }
      setError(getApiErrorMessage(deleteError));
    } finally {
      setBulkDeleting(false);
    }
  }

  function confirmBulkDelete(): void {
    const count = selectedItemIds.size;
    if (count === 0) {
      return;
    }

    Alert.alert(
      `Delete ${count} ${count === 1 ? 'item' : 'items'}?`,
      'Only the selected pieces in your wardrobe will be deleted. This cannot be undone.',
      [
        { text: 'CANCEL', style: 'cancel' },
        {
          text: 'DELETE SELECTED',
          style: 'destructive',
          onPress: () => void performBulkDelete(),
        },
      ]
    );
  }

  function toggleSortMenu(): void {
    if (sortMenuOpen) {
      setSortMenuOpen(false);
      return;
    }

    sortButtonRef.current?.measureInWindow((x, y, width, height) => {
      const menuWidth = Math.min(SORT_MENU_WIDTH, windowWidth - 24);
      setSortMenuPosition({
        left: Math.max(
          12,
          Math.min(x + width - menuWidth, windowWidth - menuWidth - 12)
        ),
        top:
          y + height + SORT_MENU_HEIGHT + 6 > windowHeight - 12
            ? Math.max(12, y - SORT_MENU_HEIGHT - 6)
            : y + height + 6,
      });
      setSortMenuOpen(true);
    });
  }

  function clearFilters(): void {
    setSearchText('');
    setFilterCategoryId(null);
    setFavoritesOnly(false);
    setSeasonFilter('all');
  }

  function startEditing(item: ClothingItem): void {
    setEditingItemId(item.ItemId);
    setEditCategoryId(item.CategoryId);
    setEditItemName(item.ItemName ?? '');
    setEditColor(item.Color ?? '');
    setEditStyle(item.Style ?? '');
    setEditSelectedImage(null);
    setEditSeason(item.Season ?? 'all_seasons');
    setFeedback('');
  }

  function handleImageError(itemId: number, message: string): void {
    const item = items.find((currentItem) => currentItem.ItemId === itemId);
    console.error('[WardrobeImage] local render failed', {
      itemId,
      imageUrl: item?.ImageUrl ?? item?.ImagePath ?? '',
      message,
    });
    setImageErrors((current) => ({ ...current, [itemId]: message }));
  }

  const editPreviewUri = editSelectedImage?.uri ??
    (editingItem?.ImagePath
      ? imageUris[editingItem.ItemId] ??
        getClothingImageUrl(editingItem.ImagePath)
      : null);

  return (
    <SafeAreaView style={styles.container}>
      {selectionMode ? (
        <View accessibilityRole="toolbar" style={styles.selectionTopBar}>
          <View style={styles.selectionTopRow}>
            <View style={styles.selectionTopLeft}>
              <Pressable
                accessibilityLabel="Exit selection mode"
                accessibilityRole="button"
                onPress={exitSelectionMode}
                style={styles.selectionBackButton}
              >
                <Text style={styles.selectionBackIcon}>←</Text>
              </Pressable>
              <Text style={styles.selectionTopCount}>
                {selectedItemIds.size} selected
              </Text>
            </View>
            <Pressable
              accessibilityRole="button"
              accessibilityState={{
                disabled: selectedItemIds.size === 0 || bulkDeleting,
              }}
              disabled={selectedItemIds.size === 0 || bulkDeleting}
              onPress={handleCreateOutfitFromSelection}
              style={[
                styles.createOutfitButton,
                (selectedItemIds.size === 0 || bulkDeleting) &&
                  styles.disabledButton,
              ]}
            >
              <Text style={styles.createOutfitText}>CREATE OUTFIT</Text>
            </Pressable>
          </View>
          <View style={styles.selectionTopActions}>
            <Pressable
              accessibilityRole="button"
              disabled={visibleItems.length === 0 || bulkDeleting}
              onPress={toggleSelectAllVisible}
              style={styles.selectionTopChip}
            >
              <Text style={styles.selectionTopChipText}>
                {visibleItems.length > 0 &&
                visibleItems.every((item) => selectedItemIds.has(item.ItemId))
                  ? 'DESELECT ALL'
                  : 'SELECT ALL'}
              </Text>
            </Pressable>
            <Pressable
              accessibilityRole="button"
              disabled={bulkDeleting}
              onPress={exitSelectionMode}
              style={styles.selectionTopChip}
            >
              <Text style={styles.selectionTopChipText}>CLEAR SELECTION</Text>
            </Pressable>
          </View>
        </View>
      ) : null}
      <ScrollView
        contentContainerStyle={[
          styles.content,
          selectionMode && styles.contentWithSelectionFooter,
        ]}
        keyboardShouldPersistTaps="handled"
      >
        <View style={styles.header}>
          <AppNavigationDrawer />
          <Text style={styles.logo}>stylista.</Text>
          <View style={styles.headerSpacer} />
        </View>

        <Text style={styles.title}>Digital Wardrobe</Text>
        <Text style={styles.eyebrow}>— YOUR STYLE, REIMAGINED</Text>

        {!loading && (
          <View style={styles.statsSummary}>
            <Pressable
              accessibilityRole="button"
              accessibilityState={{ selected: !favoritesOnly }}
              onPress={() => setFavoritesOnly(false)}
              style={[
                styles.statCell,
                !favoritesOnly && styles.statCellSelected,
              ]}
            >
              <Text style={styles.statNumber}>{items.length}</Text>
              <Text style={styles.statLabel}>TOTAL PIECES</Text>
            </Pressable>
            <Pressable
              accessibilityRole="button"
              accessibilityState={{ selected: favoritesOnly }}
              onPress={() => setFavoritesOnly(true)}
              style={[
                styles.statCell,
                favoritesOnly && styles.statCellSelected,
              ]}
            >
              <Text style={styles.statNumber}>{favoriteCount}</Text>
              <Text style={styles.statLabel}>FAVOURITES</Text>
            </Pressable>
          </View>
        )}

        {loading ? (
          <View style={styles.status}>
            <ActivityIndicator color={authPalette.coffee} size="large" />
            <Text style={styles.statusText}>Loading your wardrobe...</Text>
          </View>
        ) : (
          <>
            <AuthMessage message={error} />
            {error ? (
              <Pressable
                accessibilityRole="button"
                onPress={() => void handleRetry()}
                style={styles.retryButton}
              >
                <Text style={styles.retryText}>TRY AGAIN</Text>
              </Pressable>
            ) : null}
            {!editingItemId ? (
              <AuthMessage message={feedback} type={feedbackType} />
            ) : null}

            <View style={styles.formCard}>
              <Text style={styles.sectionTitle}>Add to your wardrobe</Text>
              <Text style={styles.autoHint}>
                Turn your favourite pieces into a digital wardrobe.
              </Text>
              <Pressable
                accessibilityRole="button"
                disabled={Boolean(autoProgress) || !token}
                onPress={() => void handleAddPhotos()}
                style={[styles.saveButton, autoProgress ? styles.disabledButton : undefined]}
              >
                {autoProgress ? (
                  <ActivityIndicator color={authPalette.white} />
                ) : (
                  <Text style={styles.saveButtonText}>ADD PHOTOS</Text>
                )}
              </Pressable>
              {autoProgress ? (
                <Text style={styles.autoHint}>
                  {autoProgress} The first photo can take a little longer.
                </Text>
              ) : null}

              {recentAdds.map(({ item, detection, localUri }) => (
                <View key={item.ItemId} style={styles.autoRow}>
                  <Image source={{ uri: localUri }} style={styles.autoThumb} />
                  <View style={styles.autoInfo}>
                    {recentEditId === item.ItemId ? (
                      <View style={styles.recentEditForm}>
                        <Text style={styles.fieldLabel}>ITEM NAME</Text>
                        <TextInput
                          accessibilityLabel="Recently added item name"
                          maxLength={100}
                          onChangeText={setRecentEditName}
                          placeholder="Item name"
                          placeholderTextColor={authPalette.muted}
                          style={styles.recentEditInput}
                          value={recentEditName}
                        />
                        <Text style={styles.fieldLabel}>CATEGORY</Text>
                        <View style={styles.recentCategoryList}>
                          {categories.map((category) => (
                            <Pressable
                              accessibilityRole="button"
                              accessibilityState={{
                                selected: recentEditCategoryId === category.CategoryId,
                              }}
                              disabled={fixingItemId === item.ItemId}
                              key={category.CategoryId}
                              onPress={() => setRecentEditCategoryId(category.CategoryId)}
                              style={[
                                styles.categoryButton,
                                recentEditCategoryId === category.CategoryId &&
                                  styles.categoryButtonSelected,
                              ]}
                            >
                              <Text
                                style={[
                                  styles.categoryText,
                                  recentEditCategoryId === category.CategoryId &&
                                    styles.categoryTextSelected,
                                ]}
                              >
                                {category.CategoryName}
                              </Text>
                            </Pressable>
                          ))}
                        </View>
                        <Text style={styles.fieldLabel}>TYPE</Text>
                        <View style={styles.recentCategoryList}>
                          {CLOTHING_STYLE_OPTIONS.map(([value, label]) => (
                            <Pressable
                              accessibilityRole="button"
                              accessibilityState={{ selected: recentEditStyle === value }}
                              key={value}
                              onPress={() => setRecentEditStyle(value)}
                              style={[
                                styles.categoryButton,
                                recentEditStyle === value && styles.categoryButtonSelected,
                              ]}
                            >
                              <Text
                                style={[
                                  styles.categoryText,
                                  recentEditStyle === value && styles.categoryTextSelected,
                                ]}
                              >
                                {label}
                              </Text>
                            </Pressable>
                          ))}
                        </View>
                        <Text style={styles.fieldLabel}>SEASON</Text>
                        <View style={styles.recentCategoryList}>
                          {([
                            ['summer', 'Summer'],
                            ['winter', 'Winter'],
                            ['all_seasons', 'All Seasons'],
                          ] as const).map(([value, label]) => (
                            <Pressable
                              accessibilityRole="button"
                              accessibilityState={{ selected: recentEditSeason === value }}
                              key={value}
                              onPress={() => setRecentEditSeason(value)}
                              style={[
                                styles.categoryButton,
                                recentEditSeason === value && styles.categoryButtonSelected,
                              ]}
                            >
                              <Text
                                style={[
                                  styles.categoryText,
                                  recentEditSeason === value && styles.categoryTextSelected,
                                ]}
                              >
                                {label}
                              </Text>
                            </Pressable>
                          ))}
                        </View>
                      </View>
                    ) : (
                      <>
                        <Text style={styles.autoName}>{item.ItemName}</Text>
                        <Text style={styles.autoMeta}>
                          {item.CategoryName} · {item.Color} · {item.Style}
                        </Text>
                        <View style={styles.autoSeasonRow}>
                          <Text style={styles.autoSeasonLabel}>SUGGESTED SEASON</Text>
                          <View style={styles.autoSeasonBadge}>
                            <Text style={styles.autoSeasonText}>
                              {item.Season === 'summer'
                                ? 'Summer'
                                : item.Season === 'winter'
                                  ? 'Winter'
                                  : 'All Seasons'}
                            </Text>
                          </View>
                        </View>
                      </>
                    )}
                    {detection.needs_review ? (
                      <Text style={styles.autoQuestion}>
                        Not sure — is it one of these?
                      </Text>
                    ) : (
                      <Text style={styles.autoMeta}>Wrong type? Tap the right one:</Text>
                    )}
                    <View style={styles.autoChips}>
                      {detection.alternatives.map((alternative) => (
                        <Pressable
                          accessibilityRole="button"
                          disabled={fixingItemId === item.ItemId}
                          key={alternative.category_id}
                          onPress={() =>
                            void changeDetectedCategory(
                              item.ItemId,
                              alternative.category_id
                            )
                          }
                          style={[
                            styles.categoryButton,
                            item.CategoryId === alternative.category_id &&
                              styles.categoryButtonSelected,
                          ]}
                        >
                          <Text
                            style={[
                              styles.categoryText,
                              item.CategoryId === alternative.category_id &&
                                styles.categoryTextSelected,
                            ]}
                          >
                            {alternative.category_name}
                          </Text>
                        </Pressable>
                      ))}
                      <Pressable
                        accessibilityRole="button"
                        onPress={() =>
                          setAllTypesFor((current) =>
                            current === item.ItemId ? null : item.ItemId
                          )
                        }
                        style={styles.categoryButton}
                      >
                        <Text style={styles.categoryText}>
                          {allTypesFor === item.ItemId ? 'Less' : 'Other…'}
                        </Text>
                      </Pressable>
                    </View>
                    {allTypesFor === item.ItemId ? (
                      <View style={styles.autoChips}>
                        {categories
                          .filter(
                            (category) =>
                              !detection.alternatives.some(
                                (alternative) =>
                                  alternative.category_id === category.CategoryId
                              )
                          )
                          .map((category) => (
                            <Pressable
                              accessibilityRole="button"
                              disabled={fixingItemId === item.ItemId}
                              key={category.CategoryId}
                              onPress={() =>
                                void changeDetectedCategory(
                                  item.ItemId,
                                  category.CategoryId
                                )
                              }
                              style={[
                                styles.categoryButton,
                                item.CategoryId === category.CategoryId &&
                                  styles.categoryButtonSelected,
                              ]}
                            >
                              <Text
                                style={[
                                  styles.categoryText,
                                  item.CategoryId === category.CategoryId &&
                                    styles.categoryTextSelected,
                                ]}
                              >
                                {category.CategoryName}
                              </Text>
                            </Pressable>
                          ))}
                      </View>
                    ) : null}
                    <View style={styles.recentActions}>
                      {recentEditId === item.ItemId ? (
                        <Pressable
                          accessibilityRole="button"
                          onPress={cancelRecentEditing}
                          style={styles.recentCancelButton}
                        >
                          <Text style={styles.recentCancelText}>CANCEL</Text>
                        </Pressable>
                      ) : (
                        <Pressable
                          accessibilityRole="button"
                          onPress={() => startRecentEditing(item)}
                          style={styles.recentEditButton}
                        >
                          <Text style={styles.recentEditText}>EDIT</Text>
                        </Pressable>
                      )}
                      <Pressable
                        accessibilityRole="button"
                        disabled={recentSavingIds.has(item.ItemId)}
                        onPress={() => void confirmRecentItem(item)}
                        style={[
                          styles.recentConfirmButton,
                          recentSavingIds.has(item.ItemId) && styles.disabledButton,
                        ]}
                      >
                        {recentSavingIds.has(item.ItemId) ? (
                          <ActivityIndicator color={authPalette.white} size="small" />
                        ) : (
                          <Text style={styles.recentConfirmText}>CONFIRM</Text>
                        )}
                      </Pressable>
                    </View>
                  </View>
                </View>
              ))}

              {recentAdds.length > 1 ? (
                <Pressable
                  accessibilityRole="button"
                  disabled={recentSavingIds.size > 0}
                  onPress={() => void confirmAllRecentItems()}
                  style={[
                    styles.confirmAllButton,
                    recentSavingIds.size > 0 && styles.disabledButton,
                  ]}
                >
                  <Text style={styles.confirmAllText}>CONFIRM ALL ITEMS</Text>
                </Pressable>
              ) : null}

              <Pressable
                accessibilityRole="button"
                onPress={() => setShowManualForm((current) => !current)}
                style={styles.manualToggle}
              >
                <Text style={styles.manualToggleText}>
                  {showManualForm ? 'Hide manual entry' : 'Or add an item manually'}
                </Text>
              </Pressable>
            </View>

            {showManualForm ? (
            <View style={styles.formCard}>
              <Text style={styles.sectionTitle}>Add manually</Text>
              <Text style={styles.fieldLabel}>CATEGORY · REQUIRED</Text>
              {categoryId === null ? (
                <Text style={styles.categoryPrompt}>
                  Select a category for this item before saving.
                </Text>
              ) : null}
              <ScrollView
                horizontal
                showsHorizontalScrollIndicator={false}
                contentContainerStyle={styles.categoryList}
              >
                {categories.map((category) => (
                  <Pressable
                    accessibilityRole="button"
                    accessibilityState={{
                      selected: categoryId === category.CategoryId,
                    }}
                    key={category.CategoryId}
                    onPress={() => {
                      setCategoryId(category.CategoryId);
                      if (error === 'Choose a clothing category.') {
                        setError('');
                      }
                    }}
                    style={[
                      styles.categoryButton,
                      categoryId === category.CategoryId &&
                        styles.categoryButtonSelected,
                    ]}
                  >
                    <Text
                      style={[
                        styles.categoryText,
                        categoryId === category.CategoryId &&
                          styles.categoryTextSelected,
                      ]}
                    >
                      {category.CategoryName}
                    </Text>
                  </Pressable>
                ))}
              </ScrollView>

              <TextInput
                accessibilityLabel="Item name"
                maxLength={100}
                onChangeText={setItemName}
                placeholder="Item name"
                placeholderTextColor={authPalette.muted}
                style={styles.input}
                value={itemName}
              />
              <TextInput
                accessibilityLabel="Colour"
                maxLength={50}
                onChangeText={setColor}
                placeholder="Colour"
                placeholderTextColor={authPalette.muted}
                style={styles.input}
                value={color}
              />
              <TextInput
                accessibilityLabel="Style"
                maxLength={50}
                onChangeText={setStyle}
                placeholder="Style (e.g. casual)"
                placeholderTextColor={authPalette.muted}
                style={styles.input}
                value={style}
              />

              <Text style={styles.fieldLabel}>SEASON</Text>
              {seasonSuggestionReason ? (
                <Text style={styles.autoHint}>{seasonSuggestionReason}</Text>
              ) : null}
              <View style={styles.categoryList}>
                {([
                  ['summer', 'Summer'],
                  ['winter', 'Winter'],
                  ['all_seasons', 'All Seasons'],
                ] as const).map(([value, label]) => (
                  <Pressable
                    key={value}
                    onPress={() => {
                      setSeasonWasManuallySelected(true);
                      setSeason(value);
                    }}
                    style={[styles.categoryButton, season === value && styles.categoryButtonSelected]}
                  >
                    <Text style={[styles.categoryText, season === value && styles.categoryTextSelected]}>{label}</Text>
                  </Pressable>
                ))}
              </View>

              {selectedImage ? (
                <Image
                  accessibilityLabel="New clothing item image preview"
                  source={{ uri: selectedImage.uri }}
                  style={styles.previewImage}
                />
              ) : null}

              <Pressable
                accessibilityRole="button"
                disabled={saving}
                onPress={() => void handleChooseImage('add')}
                style={styles.imageButton}
              >
                <Text style={styles.imageButtonText}>
                  {selectedImage ? 'CHANGE IMAGE' : 'ADD IMAGE'}
                </Text>
              </Pressable>

              <Pressable
                accessibilityRole="button"
                disabled={saving || categories.length === 0}
                onPress={() => void handleSave()}
                style={[styles.saveButton, saving && styles.disabledButton]}
              >
                {saving ? (
                  <ActivityIndicator color={authPalette.white} />
                ) : (
                  <Text style={styles.saveButtonText}>ADD TO WARDROBE</Text>
                )}
              </Pressable>
            </View>
            ) : null}

            <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.categoryList}>
              {([
                ['all', 'All'],
                ['summer', 'Summer'],
                ['winter', 'Winter'],
                ['all_seasons', 'All Seasons'],
              ] as const).map(([value, label]) => (
                <Pressable
                  key={value}
                  onPress={() => setSeasonFilter(value)}
                  style={[styles.categoryButton, seasonFilter === value && styles.categoryButtonSelected]}
                >
                  <Text style={[styles.categoryText, seasonFilter === value && styles.categoryTextSelected]}>{label}</Text>
                </Pressable>
              ))}
            </ScrollView>

            <View style={styles.itemsHeader}>
              <View style={styles.piecesTitle}>
                <Text style={styles.sectionTitle}>Your pieces</Text>
                <Text style={styles.itemCount}>
                  {visibleItems.length} / {items.length}
                </Text>
              </View>
              <Pressable
                accessibilityRole="button"
                onPress={() => {
                  if (selectionMode) {
                    exitSelectionMode();
                  } else {
                    setSelectionMode(true);
                  }
                }}
                style={styles.smallAction}
              >
                <Text style={styles.smallActionText}>
                  {selectionMode ? 'DONE' : 'SELECT'}
                </Text>
              </Pressable>
            </View>
            <View style={styles.filterCard}>
              <View style={styles.searchRow}>
                <TextInput
                  accessibilityLabel="Search wardrobe"
                  onChangeText={setSearchText}
                  placeholder="Search name, colour or style"
                  placeholderTextColor={authPalette.muted}
                  style={styles.searchInput}
                  value={searchText}
                />
                {searchText ? (
                  <Pressable
                    accessibilityLabel="Clear search"
                    accessibilityRole="button"
                    onPress={() => setSearchText('')}
                    style={styles.clearSearchButton}
                  >
                    <Text style={styles.clearSearchIcon}>×</Text>
                  </Pressable>
                ) : null}
              </View>
              <Text style={styles.fieldLabel}>CATEGORY</Text>
              <ScrollView
                horizontal
                showsHorizontalScrollIndicator={false}
                contentContainerStyle={styles.categoryList}
              >
                <FilterChip
                  label="All"
                  selected={filterCategoryId === null}
                  onPress={() => setFilterCategoryId(null)}
                />
                {categories.map((category) => (
                  <FilterChip
                    key={category.CategoryId}
                    label={category.CategoryName}
                    selected={filterCategoryId === category.CategoryId}
                    onPress={() =>
                      setFilterCategoryId(category.CategoryId)
                    }
                  />
                ))}
              </ScrollView>

              <View style={styles.filterActions}>
                <View ref={sortButtonRef} collapsable={false}>
                  <Pressable
                    accessibilityLabel={`Sort wardrobe. Current order: ${
                      SORT_OPTIONS.find((option) => option.value === sortOrder)
                        ?.label
                    }`}
                    accessibilityRole="button"
                    accessibilityState={{ expanded: sortMenuOpen }}
                    onPress={toggleSortMenu}
                    style={[
                      styles.sortIconButton,
                      sortMenuOpen && styles.sortButtonOpen,
                    ]}
                  >
                    <Text style={styles.sortIcon}>↕</Text>
                  </Pressable>
                </View>
                <Pressable
                  accessibilityRole="button"
                  onPress={clearFilters}
                  style={styles.clearFiltersButton}
                >
                  <Text style={styles.smallActionText}>CLEAR FILTERS</Text>
                </Pressable>
              </View>
            </View>

            {items.length === 0 ? (
              <View style={styles.emptyCard}>
                <Text style={styles.wardrobeMark}>✦</Text>
                <Text style={styles.emptyTitle}>Your wardrobe starts here.</Text>
                <Text style={styles.emptyDescription}>
                  Add a piece above to begin building your digital wardrobe.
                </Text>
              </View>
            ) : visibleItems.length === 0 ? (
              <View style={styles.emptyCard}>
                <Text style={styles.emptyTitle}>
                  No matching items found.
                </Text>
                <Text style={styles.emptyDescription}>
                  Try another search or clear some filters.
                </Text>
                <Pressable
                  accessibilityRole="button"
                  onPress={clearFilters}
                  style={styles.smallAction}
                >
                  <Text style={styles.smallActionText}>CLEAR FILTERS</Text>
                </Pressable>
              </View>
            ) : (
              <View style={styles.itemList}>
                {visibleItems.map((item) => {
                  const selected = selectedItemIds.has(item.ItemId);
                  return (
                    <View
                      key={item.ItemId}
                      style={[
                        styles.itemCard,
                        selected && styles.itemCardSelected,
                      ]}
                    >
                      <Pressable
                        accessibilityHint={
                          selectionMode
                            ? 'Tap to select or deselect this item'
                            : 'Tap to view details, or press and hold to select'
                        }
                        accessibilityRole={selectionMode ? 'checkbox' : 'button'}
                        accessibilityState={
                          selectionMode
                            ? { checked: selected, disabled: item.IsInLaundry }
                            : undefined
                        }
                        disabled={selectionMode && item.IsInLaundry}
                        delayLongPress={LONG_PRESS_DELAY_MS}
                        onLongPress={() => handleItemLongPress(item.ItemId)}
                        onPress={() => handleItemPress(item.ItemId)}
                        onPressOut={() => handleItemPressOut(item.ItemId)}
                        style={styles.itemMain}
                      >
                        {selectionMode ? (
                          <View
                            style={[
                              styles.selectionIndicator,
                              selected && styles.selectionIndicatorSelected,
                            ]}
                          >
                            <Text style={styles.selectionIndicatorText}>
                              {selected ? '✓' : ''}
                            </Text>
                          </View>
                        ) : null}
                        {(item.ImageUrl || item.ImagePath) && token ? (
                          <View style={styles.itemImageFrame}>
                            {loadingImages[item.ItemId] &&
                            !imageUris[item.ItemId] ? (
                              <ActivityIndicator
                                color={authPalette.coffee}
                                style={styles.imageLoading}
                              />
                            ) : null}
                            {imageUris[item.ItemId] ? (
                              <Image
                                accessibilityLabel={
                                  item.ItemName ?? item.CategoryName
                                }
                                onError={(event) =>
                                  handleImageError(
                                    item.ItemId,
                                    event.nativeEvent.error
                                  )
                                }
                                onLoad={() => {
                                  console.info(
                                    '[WardrobeImage] cached image rendered',
                                    item.ItemId
                                  );
                                  setImageErrors((current) => ({
                                    ...current,
                                    [item.ItemId]: '',
                                  }));
                                }}
                                source={{ uri: imageUris[item.ItemId] }}
                                style={styles.itemImage}
                              />
                            ) : null}
                            {imageErrors[item.ItemId] ? (
                              <Text
                                accessibilityRole="alert"
                                style={styles.imageError}
                              >
                                Image failed to load: {imageErrors[item.ItemId]}
                              </Text>
                            ) : null}
                          </View>
                        ) : (
                          <Text style={styles.noImage}>No image uploaded</Text>
                        )}
                        <View style={styles.itemDetails}>
                          <Text style={styles.itemCategory}>
                            {item.CategoryName}
                          </Text>
                          <Text style={styles.itemName}>
                            {item.ItemName || 'Untitled piece'}
                          </Text>
                          {[item.Color, item.Style].filter(Boolean).length >
                          0 ? (
                            <Text style={styles.itemAttributes}>
                              {[item.Color, item.Style]
                                .filter(Boolean)
                                .join(' · ')}
                            </Text>
                          ) : null}
                          <Text style={styles.itemAttributes}>
                            {(item.Season ?? 'all_seasons') === 'all_seasons'
                              ? 'All Seasons'
                              : (item.Season === 'summer' ? 'Summer' : 'Winter')}
                          </Text>
                          {item.IsInLaundry ? (
                            <Text style={styles.laundryBadge}>IN LAUNDRY</Text>
                          ) : null}
                          <Text style={styles.viewDetailsText}>
                            VIEW DETAILS
                          </Text>
                        </View>
                      </Pressable>
                      <View style={styles.cardActions}>
                        <Pressable
                          accessibilityHint={
                            item.IsInLaundry
                              ? 'Tap to mark this item Available again.'
                              : 'Tap to move this item into Laundry.'
                          }
                          accessibilityLabel={
                            item.IsInLaundry
                              ? `Mark ${item.ItemName || item.CategoryName} Available`
                              : `Move ${item.ItemName || item.CategoryName} to Laundry`
                          }
                          accessibilityRole="button"
                          accessibilityState={{
                            checked: item.IsInLaundry,
                            disabled: laundrySavingIds.has(item.ItemId),
                          }}
                          disabled={laundrySavingIds.has(item.ItemId)}
                          hitSlop={8}
                          onPress={() => void toggleLaundryStatus(item)}
                          style={[
                            styles.laundryButton,
                            item.IsInLaundry && styles.laundryButtonActive,
                          ]}
                        >
                          {laundrySavingIds.has(item.ItemId) ? (
                            <ActivityIndicator
                              color={authPalette.coffee}
                              size="small"
                            />
                          ) : (
                            <MaterialCommunityIcons
                              color={
                                item.IsInLaundry
                                  ? authPalette.coffee
                                  : authPalette.muted
                              }
                              name={
                                item.IsInLaundry
                                  ? 'basket'
                                  : 'basket-outline'
                              }
                              size={21}
                            />
                          )}
                        </Pressable>
                        <Pressable
                          accessibilityRole="button"
                          onPress={() => startEditing(item)}
                          style={styles.smallAction}
                        >
                          <Text style={styles.smallActionText}>EDIT</Text>
                        </Pressable>
                        <Pressable
                          accessibilityRole="button"
                          onPress={() => confirmDelete(item)}
                          style={styles.smallAction}
                        >
                          <Text style={styles.deleteActionText}>DELETE</Text>
                        </Pressable>
                        <View style={styles.favoriteActionColumn}>
                          <Pressable
                            accessibilityLabel={
                              item.IsFavorite
                                ? 'Remove from favourites'
                                : 'Add to favourites'
                            }
                            accessibilityRole="button"
                            accessibilityState={{
                              checked: item.IsFavorite,
                              disabled: favoriteSavingIds.has(item.ItemId),
                            }}
                            disabled={favoriteSavingIds.has(item.ItemId)}
                            onPress={() => void toggleFavorite(item)}
                            style={styles.favoriteButton}
                          >
                            <Text
                              style={[
                                styles.favoriteIcon,
                                item.IsFavorite && styles.favoriteIconActive,
                              ]}
                            >
                              {item.IsFavorite ? '♥' : '♡'}
                            </Text>
                          </Pressable>
                          {favoriteToast?.itemId === item.ItemId &&
                          favoriteToast.placement === 'card' ? (
                            <FavoriteToast isFavorite={favoriteToast.isFavorite} />
                          ) : null}
                        </View>
                      </View>
                    </View>
                  );
                })}
              </View>
            )}
            {favoriteToast &&
            (favoriteToast.placement === 'bottom' ||
              !visibleItems.some(
                (item) => item.ItemId === favoriteToast.itemId
              )) ? (
              <View style={styles.bottomToastContainer}>
                <FavoriteToast isFavorite={favoriteToast.isFavorite} />
              </View>
            ) : null}
          </>
        )}
      </ScrollView>
      {selectionMode ? (
        <View style={styles.selectionFooter}>
          {selectedItems.length > 0 ? (
            <View style={styles.selectionReviewHeader}>
              <Text style={styles.selectionReviewTitle}>SELECTED ITEMS</Text>
              <Text style={styles.selectionReviewCount}>
                {selectedItems.length}
              </Text>
            </View>
          ) : null}
          {selectedItems.length > 0 ? (
            <ScrollView
              horizontal
              showsHorizontalScrollIndicator={false}
              contentContainerStyle={styles.selectionReviewList}
            >
              {selectedItems.map((item) => (
                <View key={item.ItemId} style={styles.selectedReviewChip}>
                  {imageUris[item.ItemId] ? (
                    <Image
                      accessibilityLabel={item.ItemName ?? item.CategoryName}
                      source={{ uri: imageUris[item.ItemId] }}
                      style={styles.selectedReviewImage}
                    />
                  ) : (
                    <View style={styles.selectedReviewImagePlaceholder}>
                      <Text style={styles.selectedReviewMark}>✦</Text>
                    </View>
                  )}
                  <Pressable
                    accessibilityLabel={`Unselect ${
                      item.ItemName || item.CategoryName
                    }`}
                    accessibilityRole="button"
                    onPress={() => toggleSelection(item.ItemId)}
                    style={styles.selectedReviewRemove}
                  >
                    <Text style={styles.selectedReviewRemoveText}>×</Text>
                  </Pressable>
                </View>
              ))}
            </ScrollView>
          ) : (
            <Text style={styles.selectionEmptyText}>No items selected</Text>
          )}
          <View style={styles.selectionFooterActions}>
            <Pressable
              accessibilityRole="button"
              disabled={selectedItemIds.size === 0 || bulkDeleting}
              onPress={confirmBulkDelete}
              style={[
                styles.deleteSelectedButton,
                (selectedItemIds.size === 0 || bulkDeleting) &&
                  styles.disabledButton,
              ]}
            >
              {bulkDeleting ? (
                <ActivityIndicator color={authPalette.white} />
              ) : (
                <Text style={styles.deleteSelectedText}>DELETE ({selectedItemIds.size})</Text>
              )}
            </Pressable>
            <Pressable
              accessibilityRole="button"
              accessibilityState={{
                disabled: selectedItemIds.size === 0 || bulkDeleting,
              }}
              disabled={selectedItemIds.size === 0 || bulkDeleting}
              onPress={handleCreateOutfitFromSelection}
              style={[
                styles.createOutfitButton,
                (selectedItemIds.size === 0 || bulkDeleting) &&
                  styles.disabledButton,
              ]}
            >
              <Text style={styles.createOutfitText}>
                CREATE OUTFIT ({selectedItemIds.size})
              </Text>
            </Pressable>
          </View>
        </View>
      ) : null}
      <Modal
        animationType="fade"
        onRequestClose={() => {
          if (!editSaving) {
            cancelEditing();
          }
        }}
        statusBarTranslucent
        transparent
        visible={editingItemId !== null}
      >
        <KeyboardAvoidingView
          behavior={Platform.OS === 'ios' ? 'padding' : 'height'}
          style={styles.editModalBackdrop}
        >
          <Pressable
            accessibilityLabel="Cancel editing"
            disabled={editSaving}
            onPress={cancelEditing}
            style={StyleSheet.absoluteFill}
          />
          <ScrollView
            contentContainerStyle={styles.editModalScrollContent}
            keyboardShouldPersistTaps="handled"
          >
            <View
              style={[
                styles.editModalCard,
                { maxHeight: windowHeight * 0.9 },
              ]}
            >
              <Text style={styles.editModalEyebrow}>YOUR WARDROBE</Text>
              <Text style={styles.editModalTitle}>Edit clothing item</Text>
              <ScrollView
                keyboardShouldPersistTaps="handled"
                style={[
                  styles.editModalFormScroll,
                  { maxHeight: windowHeight * 0.68 },
                ]}
              >
                {editingItem ? (
                  <>
                    {feedback ? (
                      <AuthMessage message={feedback} type={feedbackType} />
                    ) : null}
                    {editPreviewUri && token ? (
                      <Image
                        accessibilityLabel="Existing clothing image preview"
                        source={{
                          uri: editPreviewUri,
                          headers: editSelectedImage
                            ? undefined
                            : { Authorization: `Bearer ${token}` },
                        }}
                        style={styles.previewImage}
                      />
                    ) : null}
                    <Pressable
                      accessibilityRole="button"
                      disabled={editSaving}
                      onPress={() => void handleChooseImage('edit')}
                      style={styles.imageButton}
                    >
                      <Text style={styles.imageButtonText}>
                        {editSelectedImage || editingItem.ImagePath
                          ? 'CHANGE IMAGE'
                          : 'ADD IMAGE'}
                      </Text>
                    </Pressable>
                    <Text style={styles.fieldLabel}>CATEGORY</Text>
                    <ScrollView
                      horizontal
                      showsHorizontalScrollIndicator={false}
                      contentContainerStyle={styles.categoryList}
                    >
                      {categories.map((category) => (
                        <Pressable
                          accessibilityRole="button"
                          accessibilityState={{
                            selected: editCategoryId === category.CategoryId,
                          }}
                          key={category.CategoryId}
                          onPress={() => setEditCategoryId(category.CategoryId)}
                          style={[
                            styles.categoryButton,
                            editCategoryId === category.CategoryId &&
                              styles.categoryButtonSelected,
                          ]}
                        >
                          <Text
                            style={[
                              styles.categoryText,
                              editCategoryId === category.CategoryId &&
                                styles.categoryTextSelected,
                            ]}
                          >
                            {category.CategoryName}
                          </Text>
                        </Pressable>
                      ))}
                    </ScrollView>
                    <TextInput
                      accessibilityLabel="Edit item name"
                      maxLength={100}
                      onChangeText={setEditItemName}
                      placeholder="Item name"
                      placeholderTextColor={authPalette.muted}
                      style={styles.input}
                      value={editItemName}
                    />
                    <TextInput
                      accessibilityLabel="Edit colour"
                      maxLength={50}
                      onChangeText={setEditColor}
                      placeholder="Colour"
                      placeholderTextColor={authPalette.muted}
                      style={styles.input}
                      value={editColor}
                    />
                    <TextInput
                      accessibilityLabel="Edit style"
                      maxLength={50}
                      onChangeText={setEditStyle}
                      placeholder="Style (e.g. casual)"
                      placeholderTextColor={authPalette.muted}
                      style={styles.input}
                      value={editStyle}
                    />
                    <Text style={styles.fieldLabel}>SEASON</Text>
                    <View style={styles.categoryList}>
                      {([
                        ['summer', 'Summer'],
                        ['winter', 'Winter'],
                        ['all_seasons', 'All Seasons'],
                      ] as const).map(([value, label]) => (
                        <Pressable
                          key={value}
                          onPress={() => setEditSeason(value)}
                          style={[styles.categoryButton, editSeason === value && styles.categoryButtonSelected]}
                        >
                          <Text style={[styles.categoryText, editSeason === value && styles.categoryTextSelected]}>{label}</Text>
                        </Pressable>
                      ))}
                    </View>
                    <Pressable
                      accessibilityRole="button"
                      disabled={editSaving || categories.length === 0}
                      onPress={() => void handleSaveEdit()}
                      style={[
                        styles.saveButton,
                        editSaving && styles.disabledButton,
                      ]}
                    >
                      {editSaving ? (
                        <ActivityIndicator color={authPalette.white} />
                      ) : (
                        <Text style={styles.saveButtonText}>SAVE CHANGES</Text>
                      )}
                    </Pressable>
                    <Pressable
                      accessibilityRole="button"
                      disabled={editSaving}
                      onPress={cancelEditing}
                      style={styles.cancelButton}
                    >
                      <Text style={styles.cancelButtonText}>CANCEL</Text>
                    </Pressable>
                  </>
                ) : null}
              </ScrollView>
            </View>
          </ScrollView>
        </KeyboardAvoidingView>
      </Modal>
      <Modal
        animationType="fade"
        onRequestClose={() => setSortMenuOpen(false)}
        statusBarTranslucent
        transparent
        visible={sortMenuOpen}
      >
        <View style={styles.sortModal}>
          <Pressable
            accessibilityLabel="Close sorting menu"
            onPress={() => setSortMenuOpen(false)}
            style={StyleSheet.absoluteFill}
          />
          <View
            style={[
              styles.sortMenu,
              {
                left: sortMenuPosition.left,
                top: sortMenuPosition.top,
                width: Math.min(SORT_MENU_WIDTH, windowWidth - 24),
              },
            ]}
          >
            <Text style={styles.sortMenuTitle}>SORT BY</Text>
            {SORT_OPTIONS.map((option) => {
              const selected = sortOrder === option.value;
              return (
                <Pressable
                  accessibilityRole="button"
                  accessibilityState={{ selected }}
                  key={option.value}
                  onPress={() => {
                    setSortOrder(option.value);
                    setSortMenuOpen(false);
                  }}
                  style={[
                    styles.sortMenuOption,
                    selected && styles.sortMenuOptionSelected,
                  ]}
                >
                  <Text
                    style={[
                      styles.sortMenuOptionText,
                      selected && styles.sortMenuOptionTextSelected,
                    ]}
                  >
                    {option.label}
                  </Text>
                  {selected ? (
                    <Text style={styles.sortMenuCheck}>✓</Text>
                  ) : null}
                </Pressable>
              );
            })}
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
      style={[
        styles.categoryButton,
        selected && styles.categoryButtonSelected,
      ]}
    >
      <Text
        style={[
          styles.categoryText,
          selected && styles.categoryTextSelected,
        ]}
      >
        {label}
      </Text>
    </Pressable>
  );
}

function FavoriteToast({ isFavorite }: { isFavorite: boolean }) {
  return (
    <View
      accessibilityLiveRegion="polite"
      accessibilityRole="alert"
      style={styles.favoriteToast}
    >
      <Text style={styles.favoriteToastHeart}>♥</Text>
      <Text style={styles.favoriteToastText}>
        {isFavorite ? 'Added to favourites' : 'Removed from favourites'}
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    backgroundColor: authPalette.background,
    flex: 1,
  },
  content: {
    padding: 28,
    paddingTop: 20,
    paddingBottom: 52,
  },
  contentWithSelectionFooter: {
    paddingBottom: 24,
  },
  header: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 36,
  },
  headerSpacer: {
    width: 42,
  },
  logo: {
    color: authPalette.charcoal,
    fontSize: 22,
    fontWeight: '600',
    letterSpacing: -1,
  },
  eyebrow: {
    color: authPalette.sage,
    fontSize: 16,
    fontWeight: '600',
    letterSpacing: 1.6,
    marginTop: 6,
  },
  title: {
    color: authPalette.charcoal,
    fontSize: 36,
    fontWeight: '400',
    letterSpacing: -0.7,
  },
  description: {
    color: authPalette.muted,
    fontSize: 14,
    lineHeight: 22,
    marginTop: 12,
    maxWidth: 320,
  },
  statsCard: {
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 16,
    borderWidth: 1,
    marginTop: 24,
    paddingHorizontal: 18,
    paddingVertical: 14,
  },
  statsSummary: {
    flexDirection: 'row',
    gap: 10,
    marginTop: 24,
  },
  statCell: {
    alignItems: 'center',
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 14,
    borderWidth: 1,
    flex: 1,
    justifyContent: 'center',
    minHeight: 72,
    paddingHorizontal: 10,
    paddingVertical: 11,
  },
  statCellSelected: {
    backgroundColor: authPalette.butter,
    borderColor: authPalette.sage,
    borderWidth: 1.5,
  },
  statNumber: {
    color: authPalette.charcoal,
    fontSize: 24,
    fontWeight: '500',
  },
  statLabel: {
    color: authPalette.muted,
    fontSize: 9,
    letterSpacing: 1.2,
    marginTop: 3,
  },
  status: {
    alignItems: 'center',
    backgroundColor: authPalette.softSurface,
    borderRadius: 18,
    gap: 16,
    marginTop: 32,
    padding: 32,
  },
  statusText: {
    color: authPalette.muted,
    fontSize: 14,
  },
  retryButton: {
    alignItems: 'center',
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    justifyContent: 'center',
    marginTop: 14,
    minHeight: 46,
  },
  retryText: {
    color: authPalette.charcoal,
    fontSize: 12,
    fontWeight: '600',
    letterSpacing: 1.5,
  },
  autoHint: {
    color: authPalette.muted,
    fontSize: 13,
    lineHeight: 19,
    marginBottom: 10,
  },
  autoRow: {
    flexDirection: 'row',
    gap: 12,
    paddingVertical: 12,
    borderTopWidth: 1,
    borderTopColor: authPalette.border,
  },
  autoThumb: {
    width: 64,
    height: 80,
    borderRadius: 10,
    backgroundColor: authPalette.background,
  },
  autoInfo: { flex: 1, gap: 3 },
  autoName: { fontSize: 15, fontWeight: '700', color: authPalette.charcoal },
  autoMeta: { fontSize: 12, color: authPalette.muted, textTransform: 'capitalize' },
  autoSeasonRow: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 8,
    marginTop: 4,
  },
  autoSeasonLabel: {
    color: authPalette.muted,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.6,
  },
  autoSeasonBadge: {
    backgroundColor: authPalette.softSurface,
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    paddingHorizontal: 10,
    paddingVertical: 5,
  },
  autoSeasonText: {
    color: authPalette.coffee,
    fontSize: 12,
    fontWeight: '700',
  },
  autoQuestion: { fontSize: 12, color: authPalette.coffee, fontWeight: '700' },
  autoChips: { flexDirection: 'row', flexWrap: 'wrap', gap: 6, marginTop: 4 },
  manualToggle: { alignSelf: 'center', paddingVertical: 10, marginTop: 6 },
  manualToggleText: { color: authPalette.coffee, fontWeight: '600' },
  recentEditForm: {
    gap: 8,
  },
  recentEditInput: {
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    color: authPalette.charcoal,
    fontSize: 14,
    minHeight: 44,
    paddingHorizontal: 12,
  },
  recentCategoryList: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
  },
  recentActions: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 8,
    justifyContent: 'flex-end',
    marginTop: 10,
  },
  recentEditButton: {
    alignItems: 'center',
    borderColor: authPalette.sage,
    borderRadius: 9,
    borderWidth: 1,
    justifyContent: 'center',
    minHeight: 38,
    paddingHorizontal: 14,
  },
  recentEditText: {
    color: authPalette.coffee,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.8,
  },
  recentCancelButton: {
    alignItems: 'center',
    borderRadius: 9,
    justifyContent: 'center',
    minHeight: 38,
    paddingHorizontal: 10,
  },
  recentCancelText: {
    color: authPalette.muted,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.8,
  },
  recentConfirmButton: {
    alignItems: 'center',
    backgroundColor: authPalette.sage,
    borderRadius: 9,
    justifyContent: 'center',
    minHeight: 38,
    minWidth: 94,
    paddingHorizontal: 14,
  },
  recentConfirmText: {
    color: authPalette.charcoal,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.8,
  },
  confirmAllButton: {
    alignItems: 'center',
    alignSelf: 'stretch',
    backgroundColor: authPalette.charcoal,
    borderRadius: 10,
    justifyContent: 'center',
    marginTop: 12,
    minHeight: 48,
  },
  confirmAllText: {
    color: authPalette.white,
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 1.2,
  },
  formCard: {
    backgroundColor: authPalette.softSurface,
    borderColor: authPalette.sage,
    borderRadius: 18,
    borderWidth: 1,
    elevation: 3,
    marginTop: 32,
    padding: 20,
    shadowColor: authPalette.sage,
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.22,
    shadowRadius: 10,
  },
  categoryPrompt: {
    color: authPalette.muted,
    fontSize: 12,
    marginTop: 6,
  },
  editModalBackdrop: {
    backgroundColor: authPalette.overlay,
    flex: 1,
    justifyContent: 'center',
    paddingHorizontal: 18,
    paddingVertical: 24,
  },
  editModalScrollContent: {
    flexGrow: 1,
    justifyContent: 'center',
  },
  editModalCard: {
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 20,
    borderWidth: 1,
    elevation: 12,
    padding: 20,
    shadowColor: authPalette.charcoal,
    shadowOffset: { width: 0, height: 8 },
    shadowOpacity: 0.18,
    shadowRadius: 18,
  },
  editModalEyebrow: {
    color: authPalette.coffee,
    fontSize: 9,
    letterSpacing: 1.8,
    marginBottom: 6,
  },
  editModalTitle: {
    color: authPalette.charcoal,
    fontSize: 22,
    fontWeight: '500',
    marginBottom: 6,
  },
  editModalFormScroll: {
    flexShrink: 1,
  },
  sectionTitle: {
    color: authPalette.charcoal,
    fontSize: 20,
    fontWeight: '500',
  },
  fieldLabel: {
    color: authPalette.muted,
    fontSize: 10,
    letterSpacing: 1.4,
    marginTop: 22,
  },
  categoryList: {
    gap: 8,
    paddingVertical: 12,
  },
  categoryButton: {
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 18,
    borderWidth: 1,
    paddingHorizontal: 13,
    paddingVertical: 9,
  },
  categoryButtonSelected: {
    backgroundColor: authPalette.charcoal,
    borderColor: authPalette.charcoal,
  },
  sortButtonOpen: {
    borderColor: authPalette.coffee,
  },
  categoryText: {
    color: authPalette.charcoal,
    fontSize: 12,
  },
  categoryTextSelected: {
    color: authPalette.white,
  },
  input: {
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    color: authPalette.charcoal,
    fontSize: 14,
    marginTop: 12,
    minHeight: 48,
    paddingHorizontal: 14,
  },
  previewImage: {
    alignSelf: 'center',
    borderRadius: 12,
    height: 190,
    marginTop: 16,
    width: 150,
  },
  imageButton: {
    alignItems: 'center',
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    justifyContent: 'center',
    marginTop: 14,
    minHeight: 46,
  },
  imageButtonText: {
    color: authPalette.charcoal,
    fontSize: 11,
    fontWeight: '600',
    letterSpacing: 1.2,
  },
  saveButton: {
    alignItems: 'center',
    backgroundColor: authPalette.charcoal,
    borderRadius: 10,
    justifyContent: 'center',
    marginTop: 12,
    minHeight: 50,
  },
  disabledButton: {
    opacity: 0.65,
  },
  saveButtonText: {
    color: authPalette.white,
    fontSize: 11,
    fontWeight: '600',
    letterSpacing: 1.3,
  },
  cancelButton: {
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 12,
    minHeight: 40,
  },
  cancelButtonText: {
    color: authPalette.muted,
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 1.2,
  },
  itemsHeader: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 14,
    marginTop: 36,
  },
  piecesTitle: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 10,
  },
  itemCount: {
    color: authPalette.muted,
    fontSize: 13,
  },
  selectionReview: {
    backgroundColor: authPalette.softSurface,
    borderColor: authPalette.sage,
    borderRadius: 16,
    borderWidth: 1,
    marginBottom: 16,
    padding: 12,
  },
  selectionReviewHeader: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 8,
  },
  selectionReviewTitle: {
    color: authPalette.charcoal,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 1.4,
  },
  selectionReviewCount: {
    color: authPalette.charcoal,
    fontSize: 12,
    fontWeight: '700',
  },
  selectionReviewList: {
    gap: 8,
  },
  selectedReviewChip: {
    alignItems: 'center',
    height: 64,
    justifyContent: 'center',
    marginRight: 4,
    position: 'relative',
    width: 64,
  },
  selectedReviewImage: {
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    height: 60,
    width: 60,
  },
  selectedReviewImagePlaceholder: {
    alignItems: 'center',
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    height: 60,
    justifyContent: 'center',
    width: 60,
  },
  selectedReviewMark: {
    color: authPalette.sage,
    fontSize: 18,
  },
  selectedReviewRemove: {
    alignItems: 'center',
    backgroundColor: authPalette.white,
    borderColor: authPalette.sage,
    borderRadius: 12,
    borderWidth: 1,
    height: 24,
    justifyContent: 'center',
    position: 'absolute',
    right: -2,
    top: -2,
    width: 24,
  },
  selectedReviewRemoveText: {
    color: authPalette.charcoal,
    fontSize: 20,
    lineHeight: 22,
  },
  filterCard: {
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 16,
    borderWidth: 1,
    marginBottom: 16,
    padding: 14,
  },
  searchRow: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 8,
  },
  searchInput: {
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    color: authPalette.charcoal,
    flex: 1,
    fontSize: 13,
    minHeight: 46,
    paddingHorizontal: 12,
  },
  clearSearchButton: {
    alignItems: 'center',
    height: 44,
    justifyContent: 'center',
    paddingHorizontal: 6,
    width: 36,
  },
  clearSearchIcon: {
    color: authPalette.coffee,
    fontSize: 28,
    lineHeight: 32,
  },
  filterActions: {
    alignItems: 'center',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
    marginTop: 12,
  },
  sortIconButton: {
    alignItems: 'center',
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 12,
    borderWidth: 1,
    height: 42,
    justifyContent: 'center',
    width: 44,
  },
  sortIcon: {
    color: authPalette.charcoal,
    fontSize: 24,
    lineHeight: 28,
  },
  sortModal: {
    flex: 1,
  },
  sortMenu: {
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 14,
    borderWidth: 1,
    elevation: 10,
    padding: 8,
    position: 'absolute',
    shadowColor: authPalette.charcoal,
    shadowOffset: { width: 0, height: 6 },
    shadowOpacity: 0.14,
    shadowRadius: 12,
  },
  sortMenuTitle: {
    color: authPalette.muted,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 1.4,
    paddingHorizontal: 10,
    paddingTop: 8,
    paddingBottom: 6,
  },
  sortMenuOption: {
    alignItems: 'center',
    borderRadius: 9,
    flexDirection: 'row',
    justifyContent: 'space-between',
    minHeight: 44,
    paddingHorizontal: 10,
  },
  sortMenuOptionSelected: {
    backgroundColor: authPalette.background,
  },
  sortMenuOptionText: {
    color: authPalette.charcoal,
    fontSize: 13,
  },
  sortMenuOptionTextSelected: {
    color: authPalette.coffee,
    fontWeight: '600',
  },
  sortMenuCheck: {
    color: authPalette.coffee,
    fontSize: 17,
    fontWeight: '600',
  },
  clearFiltersButton: {
    paddingHorizontal: 8,
    paddingVertical: 10,
  },
  selectionTopBar: {
    backgroundColor: authPalette.white,
    borderBottomColor: authPalette.border,
    borderBottomWidth: 1,
    elevation: 4,
    gap: 10,
    paddingHorizontal: 18,
    paddingVertical: 12,
    shadowColor: authPalette.charcoal,
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.08,
    shadowRadius: 6,
    zIndex: 10,
  },
  selectionTopRow: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    gap: 10,
  },
  selectionTopLeft: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 10,
  },
  selectionBackButton: {
    alignItems: 'center',
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    height: 36,
    justifyContent: 'center',
    width: 36,
  },
  selectionBackIcon: {
    color: authPalette.charcoal,
    fontSize: 18,
    fontWeight: '600',
  },
  selectionTopCount: {
    color: authPalette.charcoal,
    fontSize: 16,
    fontWeight: '600',
  },
  selectionTopActions: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 8,
  },
  selectionTopChip: {
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 999,
    borderWidth: 1,
    paddingHorizontal: 12,
    paddingVertical: 7,
  },
  selectionTopChipText: {
    color: authPalette.charcoal,
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 0.8,
  },
  selectionActions: {
    alignItems: 'center',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
    justifyContent: 'space-between',
    marginBottom: 14,
  },
  selectionFooter: {
    backgroundColor: authPalette.white,
    borderTopColor: authPalette.border,
    borderTopWidth: 1,
    paddingHorizontal: 20,
    paddingVertical: 11,
  },
  selectionFooterActions: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginTop: 8,
  },
  selectionEmptyText: {
    color: authPalette.muted,
    fontSize: 12,
    paddingVertical: 8,
  },
  footerSelectedCount: {
    color: authPalette.charcoal,
    fontSize: 14,
    fontWeight: '600',
  },
  selectedCount: {
    color: authPalette.charcoal,
    fontSize: 13,
    fontWeight: '500',
  },
  createOutfitButton: {
    alignItems: 'center',
    backgroundColor: authPalette.coffee,
    borderRadius: 9,
    justifyContent: 'center',
    minHeight: 38,
    paddingHorizontal: 12,
  },
  createOutfitText: {
    color: authPalette.white,
    fontSize: 9,
    fontWeight: '700',
    letterSpacing: 0.6,
  },
  deleteSelectedButton: {
    alignItems: 'center',
    backgroundColor: authPalette.error,
    borderRadius: 8,
    justifyContent: 'center',
    minHeight: 36,
    paddingHorizontal: 12,
  },
  deleteSelectedText: {
    color: authPalette.white,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 0.8,
  },
  emptyCard: {
    alignItems: 'center',
    backgroundColor: authPalette.softSurface,
    borderRadius: 18,
    paddingHorizontal: 24,
    paddingVertical: 38,
  },
  wardrobeMark: {
    color: authPalette.coffee,
    fontSize: 30,
    marginBottom: 14,
  },
  emptyTitle: {
    color: authPalette.charcoal,
    fontSize: 21,
    fontWeight: '500',
    textAlign: 'center',
  },
  emptyDescription: {
    color: authPalette.muted,
    fontSize: 13,
    lineHeight: 21,
    marginTop: 12,
    maxWidth: 300,
    textAlign: 'center',
  },
  itemList: {
    gap: 12,
  },
  itemCard: {
    backgroundColor: authPalette.white,
    borderRadius: 16,
    padding: 12,
  },
  itemCardSelected: {
    backgroundColor: authPalette.butter,
    borderColor: authPalette.sage,
    borderWidth: 2,
  },
  itemMain: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 14,
  },
  selectionIndicator: {
    alignItems: 'center',
    backgroundColor: authPalette.white,
    borderColor: authPalette.muted,
    borderRadius: 12,
    borderWidth: 1.5,
    height: 24,
    justifyContent: 'center',
    width: 24,
  },
  selectionIndicatorSelected: {
    backgroundColor: authPalette.sage,
    borderColor: authPalette.sage,
  },
  selectionIndicatorText: {
    color: authPalette.charcoal,
    fontSize: 15,
    fontWeight: '700',
  },
  itemImage: {
    backgroundColor: authPalette.background,
    borderRadius: 11,
    height: 142,
    width: 112,
  },
  itemImageFrame: {
    alignItems: 'center',
    height: 142,
    justifyContent: 'center',
    width: 112,
  },
  imageLoading: {
    position: 'absolute',
    zIndex: 1,
  },
  imageError: {
    color: authPalette.error,
    fontSize: 10,
    textAlign: 'center',
  },
  noImage: {
    color: authPalette.muted,
    fontSize: 11,
    textAlign: 'center',
    width: 112,
  },
  itemDetails: {
    flex: 1,
    justifyContent: 'center',
  },
  viewDetailsText: {
    color: authPalette.coffee,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 1,
    marginTop: 12,
  },
  itemCategory: {
    color: authPalette.coffee,
    fontSize: 10,
    letterSpacing: 1.2,
    textTransform: 'uppercase',
  },
  itemName: {
    color: authPalette.charcoal,
    fontSize: 17,
    fontWeight: '500',
    marginTop: 6,
  },
  itemAttributes: {
    color: authPalette.muted,
    fontSize: 12,
    marginTop: 5,
  },
  laundryBadge: {
    alignSelf: 'flex-start',
    backgroundColor: authPalette.butter,
    borderRadius: 6,
    color: authPalette.coffee,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.6,
    marginTop: 8,
    overflow: 'hidden',
    paddingHorizontal: 8,
    paddingVertical: 4,
  },
  cardActions: {
    alignItems: 'center',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
    justifyContent: 'flex-end',
    marginTop: 10,
  },
  laundryButton: {
    alignItems: 'center',
    borderColor: authPalette.border,
    borderRadius: 7,
    borderWidth: 1,
    height: 34,
    justifyContent: 'center',
    minWidth: 38,
    paddingHorizontal: 7,
  },
  laundryButtonActive: {
    backgroundColor: authPalette.butter,
    borderColor: authPalette.sage,
  },
  favoriteActionColumn: {
    alignItems: 'flex-end',
    gap: 6,
  },
  favoriteButton: {
    alignItems: 'center',
    borderColor: authPalette.border,
    borderRadius: 7,
    borderWidth: 1,
    height: 34,
    justifyContent: 'center',
    minWidth: 38,
    paddingHorizontal: 7,
  },
  favoriteIcon: {
    color: authPalette.charcoal,
    fontSize: 22,
    lineHeight: 26,
  },
  favoriteIconActive: {
    color: authPalette.coffee,
  },
  favoriteToast: {
    alignItems: 'center',
    backgroundColor: authPalette.errorBackground,
    borderColor: authPalette.errorBorder,
    borderRadius: 9,
    borderWidth: 1,
    flexDirection: 'row',
    gap: 5,
    maxWidth: 188,
    paddingHorizontal: 9,
    paddingVertical: 6,
    shadowColor: authPalette.charcoal,
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 4,
    elevation: 2,
  },
  favoriteToastHeart: {
    color: authPalette.coffee,
    fontSize: 12,
  },
  favoriteToastText: {
    color: authPalette.charcoal,
    fontSize: 10,
    fontWeight: '500',
  },
  bottomToastContainer: {
    alignItems: 'center',
    marginTop: 8,
  },
  smallAction: {
    borderColor: authPalette.border,
    borderRadius: 7,
    borderWidth: 1,
    paddingHorizontal: 10,
    paddingVertical: 7,
  },
  smallActionText: {
    color: authPalette.charcoal,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 1,
  },
  deleteActionText: {
    color: authPalette.error,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 1,
  },
});
