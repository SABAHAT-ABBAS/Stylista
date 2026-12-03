import { router, useLocalSearchParams } from 'expo-router';
import * as ImagePicker from 'expo-image-picker';
import { File, Paths } from 'expo-file-system';
import { useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Image,
  KeyboardAvoidingView,
  Modal,
  Pressable,
  Platform,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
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
  updateClothingFavorite,
  updateClothingItem,
} from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';
import {
  filterAndSortClothingItems,
  matchesClothingSearch,
  type ClothingSortOrder,
} from '@/lib/wardrobe-search';

const MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024;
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
  const [selectedImage, setSelectedImage] =
    useState<ClothingImageUpload | null>(null);
  const [editCategoryId, setEditCategoryId] = useState<number | null>(null);
  const [editItemName, setEditItemName] = useState('');
  const [editColor, setEditColor] = useState('');
  const [editStyle, setEditStyle] = useState('');
  const [editSelectedImage, setEditSelectedImage] =
    useState<ClothingImageUpload | null>(null);
  const [editSaving, setEditSaving] = useState(false);
  const [searchText, setSearchText] = useState('');
  const [filterCategoryId, setFilterCategoryId] = useState<number | null>(null);
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [favoriteSavingIds, setFavoriteSavingIds] = useState<Set<number>>(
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
  const [bulkDeleting, setBulkDeleting] = useState(false);

  const editingItem = items.find((item) => item.ItemId === editingItemId);
  const favoriteCount = items.filter((item) => item.IsFavorite).length;
  const visibleItems = filterAndSortClothingItems(items, {
    categoryId: filterCategoryId,
    favoritesOnly,
    searchText,
    sortOrder,
  });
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
      await Promise.all(
        itemsWithImages.map(async (item) => {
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

            const cachedImage = await File.downloadFileAsync(
              imageUrl,
              new File(Paths.cache, `wardrobe-${item.ItemId}-${filename}`),
              {
                headers: {
                  Authorization: `Bearer ${token}`,
                },
                idempotent: true,
              }
            );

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
              console.error('[WardrobeImage] authenticated download failed', {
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

  function resetForm(): void {
    setCategoryId(null);
    setItemName('');
    setColor('');
    setStyle('');
    setSelectedImage(null);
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

  function toggleSelection(itemId: number): void {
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
    const visibleIds = visibleItems.map((item) => item.ItemId);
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
  }

  function startEditing(item: ClothingItem): void {
    setEditingItemId(item.ItemId);
    setEditCategoryId(item.CategoryId);
    setEditItemName(item.ItemName ?? '');
    setEditColor(item.Color ?? '');
    setEditStyle(item.Style ?? '');
    setEditSelectedImage(null);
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
      <ScrollView
        contentContainerStyle={[
          styles.content,
          selectionMode && styles.contentWithSelectionFooter,
        ]}
        keyboardShouldPersistTaps="handled"
      >
        <View style={styles.header}>
          <AppNavigationDrawer />
          <View>
            <Text style={styles.logo}>stylista.</Text>
            <Text style={styles.tagline}>YOUR PERSONAL STYLE SPACE</Text>
          </View>
          <View style={styles.headerSpacer} />
        </View>

        <Text style={styles.eyebrow}>YOUR STYLE, REIMAGINED</Text>
        <Text style={styles.title}>Digital Wardrobe</Text>
        <Text style={styles.description}>
          A thoughtful home for the pieces you own and the outfits you create.
        </Text>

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
            <ActivityIndicator color={authPalette.rose} size="large" />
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
                  <ActivityIndicator color="#FFFFFF" />
                ) : (
                  <Text style={styles.saveButtonText}>ADD TO WARDROBE</Text>
                )}
              </Pressable>
            </View>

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
                  setSelectionMode((current) => !current);
                  setSelectedItemIds(new Set());
                }}
                style={styles.smallAction}
              >
                <Text style={styles.smallActionText}>
                  {selectionMode ? 'CANCEL SELECT' : 'SELECT'}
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

            {selectionMode ? (
              <View style={styles.selectionActions}>
                <Text style={styles.selectedCount}>
                  {selectedItemIds.size} selected
                </Text>
                <Pressable
                  accessibilityRole="button"
                  disabled={visibleItems.length === 0 || bulkDeleting}
                  onPress={toggleSelectAllVisible}
                  style={styles.smallAction}
                >
                  <Text style={styles.smallActionText}>
                    {visibleItems.length > 0 &&
                    visibleItems.every((item) =>
                      selectedItemIds.has(item.ItemId)
                    )
                      ? 'DESELECT ALL'
                      : 'SELECT ALL'}
                  </Text>
                </Pressable>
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
                    <ActivityIndicator color="#FFFFFF" />
                  ) : (
                    <Text style={styles.deleteSelectedText}>
                      DELETE SELECTED
                    </Text>
                  )}
                </Pressable>
              </View>
            ) : null}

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
                        accessibilityRole={selectionMode ? 'checkbox' : 'button'}
                        accessibilityState={
                          selectionMode ? { checked: selected } : undefined
                        }
                        onPress={() =>
                          selectionMode
                            ? toggleSelection(item.ItemId)
                            : router.push({
                                pathname: '/clothing/[itemId]',
                                params: { itemId: String(item.ItemId) },
                              })
                        }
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
                                color={authPalette.rose}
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
                          <Text style={styles.viewDetailsText}>
                            VIEW DETAILS
                          </Text>
                        </View>
                      </Pressable>
                      <View style={styles.cardActions}>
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
          <Text style={styles.footerSelectedCount}>
            {selectedItemIds.size} selected
          </Text>
          <Pressable
            accessibilityRole="button"
            accessibilityState={{
              disabled: selectedItemIds.size === 0 || bulkDeleting,
            }}
            disabled={selectedItemIds.size === 0 || bulkDeleting}
            onPress={() =>
              router.push({
                pathname: '/outfit-builder',
                params: { itemIds: Array.from(selectedItemIds).join(',') },
              })
            }
            style={[
              styles.createOutfitButton,
              (selectedItemIds.size === 0 || bulkDeleting) &&
                styles.disabledButton,
            ]}
          >
            <Text style={styles.createOutfitText}>CREATE OUTFIT</Text>
          </Pressable>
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
                        <ActivityIndicator color="#FFFFFF" />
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
    backgroundColor: '#FAF7F2',
    flex: 1,
  },
  content: {
    padding: 28,
    paddingBottom: 52,
  },
  contentWithSelectionFooter: {
    paddingBottom: 24,
  },
  header: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 52,
  },
  headerSpacer: {
    width: 42,
  },
  logo: {
    color: authPalette.charcoal,
    fontSize: 28,
    fontWeight: '600',
    letterSpacing: -1.5,
  },
  tagline: {
    color: authPalette.muted,
    fontSize: 8,
    letterSpacing: 1.7,
    marginTop: 4,
  },
  eyebrow: {
    color: authPalette.rose,
    fontSize: 10,
    letterSpacing: 2,
    marginBottom: 12,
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
    backgroundColor: '#FFFFFF',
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
    backgroundColor: '#FFFFFF',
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
    backgroundColor: '#F0E8DF',
    borderColor: authPalette.rose,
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
    backgroundColor: '#F0E8DF',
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
  formCard: {
    backgroundColor: '#F0E8DF',
    borderRadius: 18,
    marginTop: 32,
    padding: 20,
  },
  categoryPrompt: {
    color: authPalette.muted,
    fontSize: 12,
    marginTop: 6,
  },
  editModalBackdrop: {
    backgroundColor: 'rgba(41, 39, 37, 0.48)',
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
    backgroundColor: '#FAF7F2',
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
    color: authPalette.rose,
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
    backgroundColor: '#FAF7F2',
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
    borderColor: authPalette.rose,
  },
  categoryText: {
    color: authPalette.charcoal,
    fontSize: 12,
  },
  categoryTextSelected: {
    color: '#FFFFFF',
  },
  input: {
    backgroundColor: '#FAF7F2',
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
    color: '#FFFFFF',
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
  filterCard: {
    backgroundColor: '#FFFFFF',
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
    backgroundColor: '#FAF7F2',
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
    color: authPalette.rose,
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
    backgroundColor: '#FAF7F2',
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
    backgroundColor: '#FFFFFF',
    borderColor: '#E8DED4',
    borderRadius: 14,
    borderWidth: 1,
    elevation: 10,
    padding: 8,
    position: 'absolute',
    shadowColor: '#292725',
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
    backgroundColor: '#FAF7F2',
  },
  sortMenuOptionText: {
    color: authPalette.charcoal,
    fontSize: 13,
  },
  sortMenuOptionTextSelected: {
    color: authPalette.rose,
    fontWeight: '600',
  },
  sortMenuCheck: {
    color: authPalette.rose,
    fontSize: 17,
    fontWeight: '600',
  },
  clearFiltersButton: {
    paddingHorizontal: 8,
    paddingVertical: 10,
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
    alignItems: 'center',
    backgroundColor: '#FFFFFF',
    borderTopColor: authPalette.border,
    borderTopWidth: 1,
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingHorizontal: 20,
    paddingVertical: 11,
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
    backgroundColor: authPalette.rose,
    borderRadius: 9,
    justifyContent: 'center',
    minHeight: 38,
    paddingHorizontal: 12,
  },
  createOutfitText: {
    color: '#FFFFFF',
    fontSize: 9,
    fontWeight: '700',
    letterSpacing: 0.6,
  },
  deleteSelectedButton: {
    alignItems: 'center',
    backgroundColor: '#9B514D',
    borderRadius: 8,
    justifyContent: 'center',
    minHeight: 36,
    paddingHorizontal: 12,
  },
  deleteSelectedText: {
    color: '#FFFFFF',
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 0.8,
  },
  emptyCard: {
    alignItems: 'center',
    backgroundColor: '#F0E8DF',
    borderRadius: 18,
    paddingHorizontal: 24,
    paddingVertical: 38,
  },
  wardrobeMark: {
    color: authPalette.rose,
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
    backgroundColor: '#F0E8DF',
    borderRadius: 16,
    padding: 12,
  },
  itemCardSelected: {
    borderColor: authPalette.rose,
    borderWidth: 2,
  },
  itemMain: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 14,
  },
  selectionIndicator: {
    alignItems: 'center',
    borderColor: authPalette.muted,
    borderRadius: 5,
    borderWidth: 1,
    height: 22,
    justifyContent: 'center',
    width: 22,
  },
  selectionIndicatorSelected: {
    backgroundColor: authPalette.rose,
    borderColor: authPalette.rose,
  },
  selectionIndicatorText: {
    color: '#FFFFFF',
    fontSize: 15,
    fontWeight: '700',
  },
  itemImage: {
    backgroundColor: '#FAF7F2',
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
    color: '#9B514D',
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
    color: authPalette.rose,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 1,
    marginTop: 12,
  },
  itemCategory: {
    color: authPalette.rose,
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
  cardActions: {
    alignItems: 'center',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
    justifyContent: 'flex-end',
    marginTop: 10,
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
    color: authPalette.rose,
  },
  favoriteToast: {
    alignItems: 'center',
    backgroundColor: '#F0E4E2',
    borderColor: '#E4CFCC',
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
    color: authPalette.rose,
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
    color: '#9B514D',
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 1,
  },
});
