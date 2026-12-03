import { router, useFocusEffect, useLocalSearchParams } from 'expo-router';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Modal,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { AppNavigationDrawer } from '@/components/app-navigation-drawer';
import { AuthenticatedClothingImage } from '@/components/authenticated-clothing-image';
import { OutfitFlatLay } from '@/components/outfit-flat-lay';
import { AuthMessage, authPalette } from '@/components/auth-ui';
import {
  ApiError,
  ClothingCategory,
  ClothingItem,
  OutfitCompatibilityResponse,
  OutfitOccasion,
  OutfitPayload,
  checkOutfitCompatibility,
  createOutfit,
  getApiErrorMessage,
  getClothingCategories,
  getClothingItems,
  getOutfit,
  updateOutfit,
} from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';
import { deriveCompatibilityDisplay } from '@/lib/outfit-compatibility';
import { matchesClothingSearch } from '@/lib/wardrobe-search';

const OCCASIONS: OutfitOccasion[] = [
  'Casual',
  'University',
  'Office',
  'Formal',
  'Party',
  'Wedding',
  'Daily Wear',
  'Festive',
  'Travel',
  'Other',
];

const PREFERRED_PICKER_CATEGORIES = [
  'Tops',
  'Bottoms',
  'Dresses',
  'Outerwear',
  'Shoes',
  'Bags',
  'Accessories',
  'Kurti',
  'Kameez',
  'Shalwar',
  'Dupatta',
  'Shalwar Kameez',
  'Traditional Wear',
];

export default function OutfitBuilderScreen() {
  const params = useLocalSearchParams<{
    outfitId?: string;
    itemIds?: string | string[];
  }>();
  const { outfitId: outfitIdParam, itemIds: itemIdsParam } = params;
  const outfitId = outfitIdParam ? Number(outfitIdParam) : null;
  const isEditing = outfitId !== null;
  const requestedItemIds = Array.isArray(itemIdsParam)
    ? itemIdsParam[0]
    : itemIdsParam;
  const initializedRef = useRef(false);
  const [token, setToken] = useState<string | null>(null);
  const [wardrobeItems, setWardrobeItems] = useState<ClothingItem[]>([]);
  const [categories, setCategories] = useState<ClothingCategory[]>([]);
  const [selectedItemIds, setSelectedItemIds] = useState<number[]>([]);
  const [outfitName, setOutfitName] = useState('');
  const [occasions, setOccasions] = useState<OutfitOccasion[]>([]);
  const [legacyOccasions, setLegacyOccasions] = useState<string[]>([]);
  const [description, setDescription] = useState('');
  const [isFavorite, setIsFavorite] = useState(false);
  const [sizeAdjustments, setSizeAdjustments] = useState<
    Record<number, number>
  >({});
  const [dismissedSuggestions, setDismissedSuggestions] = useState<string[]>(
    []
  );
  const [searchText, setSearchText] = useState('');
  const [selectedCategory, setSelectedCategory] = useState('All');
  const [selectionOpen, setSelectionOpen] = useState(false);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [checkingCompatibility, setCheckingCompatibility] = useState(false);
  const [compatibilityState, setCompatibilityState] = useState<{
    selectionKey: string;
    result: OutfitCompatibilityResponse | null;
    error: string;
  }>({
    selectionKey: '',
    result: null,
    error: '',
  });
  const compatibilityRequestIdRef = useRef(0);

  const selectedItems = useMemo(() => {
    const itemsById = new Map(
      wardrobeItems.map((item) => [item.ItemId, item] as const)
    );
    return selectedItemIds.flatMap((id) => {
      const item = itemsById.get(id);
      return item ? [item] : [];
    });
  }, [selectedItemIds, wardrobeItems]);
  const selectionKey = useMemo(
    () =>
      [...selectedItems.map((item) => item.ItemId)]
        .sort((left, right) => left - right)
        .join(','),
    [selectedItems]
  );
  const compatibilityResult =
    compatibilityState.selectionKey === selectionKey
      ? compatibilityState.result
      : null;
  const compatibilityError =
    compatibilityState.selectionKey === selectionKey
      ? compatibilityState.error
      : '';

  useEffect(
    () => () => {
      compatibilityRequestIdRef.current += 1;
    },
    []
  );
  const stylingSuggestions = useMemo(() => {
    if (selectedItems.length === 0) {
      return [];
    }
    const categoriesText = selectedItems
      .map((item) => `${item.CategoryName} ${item.ItemName ?? ''}`.toLowerCase())
      .join(' ');
    const suggestions = [
      {
        key: 'shoes',
        label: 'Shoes could balance the look.',
        missing: !categoriesText.includes('shoe'),
      },
      {
        key: 'bag',
        label: 'A bag could complement the outfit.',
        missing: !categoriesText.includes('bag'),
      },
      {
        key: 'dupatta',
        label: 'A dupatta could add a traditional accent.',
        missing:
          categoriesText.includes('traditional') &&
          !categoriesText.includes('dupatta'),
      },
      {
        key: 'accessory',
        label: 'A small accessory could finish the styling.',
        missing:
          !categoriesText.includes('accessor') &&
          !categoriesText.includes('watch') &&
          !categoriesText.includes('jewellery') &&
          !categoriesText.includes('jewelry'),
      },
    ];
    return suggestions.filter(
      (suggestion) =>
        suggestion.missing && !dismissedSuggestions.includes(suggestion.key)
    );
  }, [dismissedSuggestions, selectedItems]);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const savedToken = await getAuthToken();
      if (!savedToken) {
        router.replace('/login');
        return;
      }
      const [items, loadedCategories, existingOutfit] = await Promise.all([
        getClothingItems(savedToken),
        getClothingCategories(savedToken),
        outfitId ? getOutfit(savedToken, outfitId) : Promise.resolve(null),
      ]);
      setToken(savedToken);
      setWardrobeItems(items);
      setCategories(loadedCategories);
      if (!initializedRef.current && existingOutfit) {
        setOutfitName(existingOutfit.OutfitName ?? '');
        const savedOccasions =
          existingOutfit.Occasions?.length > 0
            ? existingOutfit.Occasions
            : existingOutfit.Occasion.split(', ');
        setOccasions(OCCASIONS.filter((option) => savedOccasions.includes(option)));
        setLegacyOccasions(
          savedOccasions.filter(
            (value) => !OCCASIONS.includes(value as OutfitOccasion)
          )
        );
        setDescription(existingOutfit.Description ?? '');
        setIsFavorite(existingOutfit.IsFavorite);
        setSelectedItemIds(existingOutfit.Items.map((item) => item.ItemId));
        initializedRef.current = true;
      } else if (!initializedRef.current) {
        const requestedIdSet = new Set(
          (requestedItemIds ?? '')
            .split(',')
            .map(Number)
            .filter((id) => Number.isSafeInteger(id) && id > 0)
        );
        setSelectedItemIds(
          items
            .filter((item) => requestedIdSet.has(item.ItemId))
            .map((item) => item.ItemId)
        );
        initializedRef.current = true;
      }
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
  }, [outfitId, requestedItemIds]);

  useFocusEffect(
    useCallback(() => {
      void loadData();
    }, [loadData])
  );

  const pickerCategories = useMemo(() => {
    const preferredOrder = new Map(
      PREFERRED_PICKER_CATEGORIES.map(
        (name, index) => [name.toLowerCase(), index] as const
      )
    );
    const orderedNames = [...categories]
      .sort((left, right) => {
        const leftOrder =
          preferredOrder.get(left.CategoryName.toLowerCase()) ??
          Number.MAX_SAFE_INTEGER;
        const rightOrder =
          preferredOrder.get(right.CategoryName.toLowerCase()) ??
          Number.MAX_SAFE_INTEGER;
        if (leftOrder !== rightOrder) {
          return leftOrder - rightOrder;
        }
        return left.CategoryName.localeCompare(right.CategoryName);
      })
      .map((category) => category.CategoryName);
    return ['All', ...orderedNames];
  }, [categories]);

  const visiblePickerItems = useMemo(
    () =>
      wardrobeItems.filter(
        (item) =>
          matchesClothingSearch(item, searchText) &&
          (selectedCategory === 'All' ||
            item.CategoryName.toLowerCase() ===
              selectedCategory.toLowerCase())
      ),
    [searchText, selectedCategory, wardrobeItems]
  );

  function toggleItem(itemId: number): void {
    compatibilityRequestIdRef.current += 1;
    setCheckingCompatibility(false);
    setSelectedItemIds((current) =>
      current.includes(itemId)
        ? current.filter((id) => id !== itemId)
        : [...current, itemId]
    );
  }

  function moveItemInSelection(itemId: number, direction: -1 | 1): void {
    setSelectedItemIds((current) => {
      const currentIndex = current.indexOf(itemId);
      const targetIndex = currentIndex + direction;
      if (currentIndex < 0 || targetIndex < 0 || targetIndex >= current.length) {
        return current;
      }
      const reordered = [...current];
      [reordered[currentIndex], reordered[targetIndex]] = [
        reordered[targetIndex],
        reordered[currentIndex],
      ];
      return reordered;
    });
  }

  function adjustItemSize(itemId: number, step: number): void {
    setSizeAdjustments((current) => {
      const currentScale = current[itemId] ?? 1;
      const nextScale = Math.min(1.25, Math.max(0.75, currentScale + step));
      if (nextScale === 1) {
        const next = { ...current };
        delete next[itemId];
        return next;
      }
      return { ...current, [itemId]: nextScale };
    });
  }

  function handleCancelSelection(): void {
    setSelectionOpen(false);
    setSearchText('');
    setSelectedCategory('All');
  }

  async function handleCheckCompatibility(): Promise<void> {
    if (!token) {
      router.replace('/login');
      return;
    }

    const itemIds = selectedItems.map((item) => item.ItemId);
    if (itemIds.length < 2) {
      setCompatibilityState({
        selectionKey,
        result: null,
        error: 'Select at least 2 wardrobe items to check AI compatibility.',
      });
      return;
    }

    const requestSelectionKey = selectionKey;
    const requestId = compatibilityRequestIdRef.current + 1;
    compatibilityRequestIdRef.current = requestId;
    setCheckingCompatibility(true);
    setCompatibilityState({
      selectionKey: requestSelectionKey,
      result: null,
      error: '',
    });

    try {
      const result = await checkOutfitCompatibility(token, {
        item_ids: itemIds,
      });
      if (compatibilityRequestIdRef.current !== requestId) {
        return;
      }
      setCompatibilityState({
        selectionKey: requestSelectionKey,
        result,
        error: '',
      });
    } catch (checkError) {
      if (compatibilityRequestIdRef.current !== requestId) {
        return;
      }
      if (checkError instanceof ApiError && checkError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
        return;
      }
      setCompatibilityState({
        selectionKey: requestSelectionKey,
        result: null,
        error: getApiErrorMessage(checkError),
      });
    } finally {
      if (compatibilityRequestIdRef.current === requestId) {
        setCheckingCompatibility(false);
      }
    }
  }

  async function handleSave(): Promise<void> {
    if (!token) {
      router.replace('/login');
      return;
    }
    const trimmedName = outfitName.trim();
    if (!trimmedName || trimmedName.length > 100) {
      setError('Enter an outfit name between 1 and 100 characters.');
      return;
    }
    if (occasions.length === 0 && (!isEditing || legacyOccasions.length === 0)) {
      setError('Choose at least one occasion for this outfit.');
      return;
    }
    if (selectedItemIds.length === 0) {
      setError('Add at least one wardrobe item to your outfit.');
      return;
    }

    const payload: OutfitPayload = {
      outfit_name: trimmedName,
      occasions,
      description: description.trim(),
      is_favorite: isFavorite,
      item_ids: selectedItemIds,
    };

    setSaving(true);
    setError('');
    try {
      const savedOutfit =
        outfitId !== null
          ? await updateOutfit(token, outfitId, payload)
          : await createOutfit(token, payload);
      router.replace({
        pathname: '/outfits',
        params: {
          notice: isEditing
            ? 'Outfit updated successfully.'
            : 'Outfit saved successfully.',
          savedOutfitId: String(savedOutfit.OutfitId),
        },
      });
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

  return (
    <SafeAreaView style={styles.container}>
      <KeyboardAvoidingView
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
        style={styles.flex}
      >
        <ScrollView
          contentContainerStyle={styles.content}
          keyboardShouldPersistTaps="handled"
        >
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
          <Text style={styles.eyebrow}>YOUR WARDROBE, YOUR WAY</Text>
          <Text style={styles.title}>
            {isEditing ? 'Edit your outfit' : 'Create an Outfit'}
          </Text>
          <Text style={styles.subtitle}>Mix and match your wardrobe.</Text>

          {error ? <AuthMessage message={error} /> : null}
          {loading ? (
            <View style={styles.stateCard}>
              <ActivityIndicator color={authPalette.rose} size="large" />
              <Text style={styles.mutedText}>Loading your wardrobe...</Text>
            </View>
          ) : wardrobeItems.length === 0 ? (
            <View style={styles.stateCard}>
              <Text style={styles.emptyTitle}>Your wardrobe is empty.</Text>
              <Text style={styles.mutedText}>
                Add clothing to your Digital Wardrobe before styling an outfit.
              </Text>
              <ActionButton
                label="OPEN DIGITAL WARDROBE"
                onPress={() => router.push('/wardrobe')}
                secondary
              />
            </View>
          ) : (
            <>
              <View style={styles.sectionHeading}>
                <Text style={styles.sectionTitle}>Flat-lay preview</Text>
                <Text style={styles.countText}>
                  {selectedItems.length} pieces
                </Text>
              </View>
              {token ? (
                <OutfitFlatLay
                  items={selectedItems}
                  sizeAdjustments={sizeAdjustments}
                  token={token}
                />
              ) : null}
              {Object.keys(sizeAdjustments).length > 0 ? (
                <Pressable
                  accessibilityRole="button"
                  onPress={() => setSizeAdjustments({})}
                  style={styles.resetLayoutButton}
                >
                  <Text style={styles.resetLayoutText}>RESET PREVIEW SIZES</Text>
                </Pressable>
              ) : null}

              <View style={styles.sectionHeading}>
                <Text style={styles.sectionTitle}>Selected pieces</Text>
                <Pressable
                  accessibilityRole="button"
                  onPress={() => setSelectionOpen(true)}
                  style={styles.addButton}
                >
                  <Text style={styles.addButtonText}>＋ ADD ITEMS</Text>
                </Pressable>
              </View>
              {selectedItems.length > 0 ? (
                <View style={styles.selectedList}>
                  {selectedItems.map((item) => (
                    <View key={item.ItemId} style={styles.selectedItem}>
                      {token ? (
                        <AuthenticatedClothingImage
                          item={item}
                          token={token}
                          style={styles.selectedImage}
                        />
                      ) : null}
                      <View style={styles.selectedDetails}>
                        <Text numberOfLines={1} style={styles.selectedName}>
                          {item.ItemName || 'Untitled piece'}
                        </Text>
                        <Text numberOfLines={1} style={styles.mutedText}>
                          {item.CategoryName}
                          {item.Color ? ` · ${item.Color}` : ''}
                        </Text>
                        <View style={styles.sizeAdjusters}>
                          <Text style={styles.sizeLabel}>POSITION</Text>
                          <Pressable
                            accessibilityLabel={`Move ${item.ItemName ?? item.CategoryName} earlier in preview`}
                            accessibilityRole="button"
                            onPress={() => moveItemInSelection(item.ItemId, -1)}
                            style={styles.sizeButton}
                          >
                            <Text style={styles.sizeButtonText}>↑</Text>
                          </Pressable>
                          <Pressable
                            accessibilityLabel={`Move ${item.ItemName ?? item.CategoryName} later in preview`}
                            accessibilityRole="button"
                            onPress={() => moveItemInSelection(item.ItemId, 1)}
                            style={styles.sizeButton}
                          >
                            <Text style={styles.sizeButtonText}>↓</Text>
                          </Pressable>
                          <Text style={styles.sizeLabel}>SIZE</Text>
                          <Pressable
                            accessibilityLabel={`Make ${item.ItemName ?? item.CategoryName} smaller in preview`}
                            accessibilityRole="button"
                            onPress={() => adjustItemSize(item.ItemId, -0.1)}
                            style={styles.sizeButton}
                          >
                            <Text style={styles.sizeButtonText}>−</Text>
                          </Pressable>
                          <Text style={styles.sizeValue}>
                            {Math.round((sizeAdjustments[item.ItemId] ?? 1) * 100)}%
                          </Text>
                          <Pressable
                            accessibilityLabel={`Make ${item.ItemName ?? item.CategoryName} larger in preview`}
                            accessibilityRole="button"
                            onPress={() => adjustItemSize(item.ItemId, 0.1)}
                            style={styles.sizeButton}
                          >
                            <Text style={styles.sizeButtonText}>+</Text>
                          </Pressable>
                        </View>
                      </View>
                      <Pressable
                        accessibilityLabel={`Remove ${item.ItemName ?? item.CategoryName}`}
                        accessibilityRole="button"
                        onPress={() => toggleItem(item.ItemId)}
                        style={styles.removeButton}
                      >
                        <Text style={styles.removeText}>×</Text>
                      </Pressable>
                    </View>
                  ))}
                </View>
              ) : (
                <Text style={styles.helperText}>
                  Add pieces from your wardrobe to build a look.
                </Text>
              )}

              {stylingSuggestions.length > 0 ? (
                <View style={styles.suggestionsCard}>
                  <Text style={styles.suggestionsHeading}>
                    Styling ideas · not in your wardrobe
                  </Text>
                  {stylingSuggestions.map((suggestion) => (
                    <View key={suggestion.key} style={styles.suggestionRow}>
                      <Text style={styles.suggestionText}>
                        {suggestion.label}
                      </Text>
                      <Pressable
                        accessibilityLabel={`Dismiss suggestion: ${suggestion.label}`}
                        accessibilityRole="button"
                        onPress={() =>
                          setDismissedSuggestions((current) => [
                            ...current,
                            suggestion.key,
                          ])
                        }
                        style={styles.dismissSuggestion}
                      >
                        <Text style={styles.dismissSuggestionText}>×</Text>
                      </Pressable>
                    </View>
                  ))}
                </View>
              ) : null}

              <View style={styles.compatibilityCard}>
                <Text style={styles.compatibilityEyebrow}>AI COMPATIBILITY</Text>
                <Text style={styles.sectionTitle}>Outfit compatibility check</Text>
                <Text style={styles.mutedText}>
                  {selectedItems.length < 2
                    ? 'Select at least 2 wardrobe items with uploaded photos to check compatibility.'
                    : 'Evaluate how well your selected pieces pair together using the Stylista compatibility model.'}
                </Text>

                {compatibilityError ? (
                  <View style={styles.compatibilityErrorWrap}>
                    <AuthMessage message={compatibilityError} />
                  </View>
                ) : null}

                {checkingCompatibility ? (
                  <View style={styles.compatibilityLoadingBox}>
                    <ActivityIndicator color={authPalette.rose} />
                    <View style={styles.compatibilityLoadingTextWrap}>
                      <Text style={styles.compatibilityLoadingTitle}>
                        Analysing outfit compatibility...
                      </Text>
                      <Text style={styles.compatibilityLoadingHint}>
                        The first check can take around 20–30 seconds while the
                        AI model loads.
                      </Text>
                    </View>
                  </View>
                ) : null}

                {compatibilityResult && !checkingCompatibility ? (
                  <CompatibilityResultView result={compatibilityResult} />
                ) : null}

                <ActionButton
                  disabled={selectedItems.length < 2 || checkingCompatibility}
                  label={
                    checkingCompatibility
                      ? 'CHECKING COMPATIBILITY...'
                      : compatibilityResult
                        ? 'RE-CHECK COMPATIBILITY'
                        : 'CHECK AI COMPATIBILITY'
                  }
                  loading={checkingCompatibility}
                  onPress={() => void handleCheckCompatibility()}
                  secondary
                />
              </View>

              <View style={styles.formCard}>
                <Text style={styles.sectionTitle}>Outfit details</Text>
                <Text style={styles.fieldLabel}>OUTFIT NAME</Text>
                <TextInput
                  accessibilityLabel="Outfit name"
                  maxLength={100}
                  onChangeText={setOutfitName}
                  placeholder="e.g. Elegant Black Look"
                  placeholderTextColor={authPalette.muted}
                  style={styles.input}
                  value={outfitName}
                />
                <Text style={styles.fieldLabel}>OCCASIONS · SELECT ALL THAT APPLY</Text>
                <View style={styles.chipList}>
                  {OCCASIONS.map((option) => (
                    <ChoiceChip
                      key={option}
                      label={option}
                      selected={occasions.includes(option)}
                      onPress={() =>
                        setOccasions((current) =>
                          current.includes(option)
                            ? current.filter((value) => value !== option)
                            : [...current, option]
                        )
                      }
                    />
                  ))}
                </View>
                {legacyOccasions.length > 0 ? (
                  <Text style={styles.legacyOccasionNote}>
                    Existing occasion values are preserved: {legacyOccasions.join(' · ')}
                  </Text>
                ) : null}
                <Text style={styles.fieldLabel}>DESCRIPTION · OPTIONAL</Text>
                <TextInput
                  accessibilityLabel="Outfit description"
                  maxLength={500}
                  multiline
                  onChangeText={setDescription}
                  placeholder="Add a personal note..."
                  placeholderTextColor={authPalette.muted}
                  style={[styles.input, styles.descriptionInput]}
                  textAlignVertical="top"
                  value={description}
                />
                <Pressable
                  accessibilityRole="checkbox"
                  accessibilityState={{ checked: isFavorite }}
                  onPress={() => setIsFavorite((current) => !current)}
                  style={styles.favoriteToggle}
                >
                  <Text
                    style={[
                      styles.favoriteHeart,
                      isFavorite && styles.favoriteHeartActive,
                    ]}
                  >
                    {isFavorite ? '♥' : '♡'}
                  </Text>
                  <Text style={styles.favoriteText}>Save as favourite</Text>
                </Pressable>
              </View>
              <ActionButton
                label={
                  saving
                    ? 'SAVING...'
                    : isEditing
                      ? 'SAVE CHANGES'
                      : 'SAVE OUTFIT'
                }
                loading={saving}
                onPress={() => void handleSave()}
              />
            </>
          )}
        </ScrollView>
      </KeyboardAvoidingView>

      <Modal
        animationType="slide"
        onRequestClose={handleCancelSelection}
        presentationStyle="fullScreen"
        visible={selectionOpen}
      >
        <SafeAreaView style={styles.container}>
          <View style={styles.pickerHeader}>
            <Pressable
              accessibilityRole="button"
              onPress={handleCancelSelection}
              style={styles.backButton}
            >
              <Text style={styles.backText}>CANCEL</Text>
            </Pressable>
            <Text style={styles.sectionTitle}>Add wardrobe items</Text>
            <Text style={styles.countText}>
              {selectedItemIds.length} selected
            </Text>
          </View>
          <TextInput
            accessibilityLabel="Search wardrobe items"
            onChangeText={setSearchText}
            placeholder="Search name, colour or style"
            placeholderTextColor={authPalette.muted}
            style={styles.input}
            value={searchText}
          />
          <ScrollView
            horizontal
            showsHorizontalScrollIndicator={false}
            contentContainerStyle={styles.pickerChips}
          >
            {pickerCategories.map((categoryName) => (
              <ChoiceChip
                key={categoryName}
                label={categoryName}
                selected={selectedCategory === categoryName}
                onPress={() => setSelectedCategory(categoryName)}
              />
            ))}
          </ScrollView>
          <ScrollView
            contentContainerStyle={styles.pickerList}
            keyboardShouldPersistTaps="handled"
          >
            {visiblePickerItems.length === 0 ? (
              <View style={styles.stateCard}>
                <Text style={styles.emptyTitle}>
                  {wardrobeItems.length === 0
                    ? 'No wardrobe items yet.'
                    : 'No items match your search.'}
                </Text>
                <Text style={styles.mutedText}>
                  Add clothing to your wardrobe or adjust your filters.
                </Text>
              </View>
            ) : (
              visiblePickerItems.map((item) => {
                const selected = selectedItemIds.includes(item.ItemId);
                return (
                  <Pressable
                    accessibilityRole="checkbox"
                    accessibilityState={{ checked: selected }}
                    key={item.ItemId}
                    onPress={() => toggleItem(item.ItemId)}
                    style={[
                      styles.pickerItem,
                      selected && styles.pickerItemSelected,
                    ]}
                  >
                    {token ? (
                      <AuthenticatedClothingImage
                        item={item}
                        token={token}
                        style={styles.pickerImage}
                      />
                    ) : null}
                    <View style={styles.selectedDetails}>
                      <Text numberOfLines={1} style={styles.selectedName}>
                        {item.ItemName || 'Untitled piece'}
                      </Text>
                      <Text numberOfLines={1} style={styles.mutedText}>
                        {item.CategoryName}
                        {item.Color ? ` · ${item.Color}` : ''}
                      </Text>
                    </View>
                    <View
                      style={[
                        styles.selectionMark,
                        selected && styles.selectionMarkSelected,
                      ]}
                    >
                      <Text style={styles.selectionCheck}>
                        {selected ? '✓' : ''}
                      </Text>
                    </View>
                  </Pressable>
                );
              })
            )}
          </ScrollView>
          <View style={styles.pickerFooter}>
            <ActionButton
              label={`ADD SELECTED ITEMS · ${selectedItemIds.length}`}
              onPress={() => setSelectionOpen(false)}
            />
          </View>
        </SafeAreaView>
      </Modal>
    </SafeAreaView>
  );
}

function ChoiceChip({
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

function CompatibilityResultView({
  result,
}: {
  result: OutfitCompatibilityResponse;
}) {
  const display = deriveCompatibilityDisplay(result);
  const barPercent = Math.round(display.rawModelProbability * 100);
  const structural = result.structural_validation;
  const colorAnalysis = result.color_analysis;

  if (display.isStructurallyInvalid) {
    return (
      <View style={styles.compatibilityResultBox}>
        <View style={styles.invalidAssessmentBanner}>
          <View style={styles.compatibilityBadgeRow}>
            <Text style={styles.invalidAssessmentEyebrow}>
              FINAL OUTFIT ASSESSMENT
            </Text>
            <View
              style={[
                styles.compatibilityBadge,
                styles.compatibilityBadgeFail,
              ]}
            >
              <Text
                style={[
                  styles.compatibilityBadgeText,
                  styles.compatibilityBadgeFailText,
                ]}
              >
                {display.finalLabel}
              </Text>
            </View>
          </View>
          <Text style={styles.invalidAssessmentTitle}>
            {display.finalLabel}
          </Text>
          {display.structuralIssues.map((issue) => (
            <Text key={issue} style={styles.compatibilityIssueText}>
              • {issue}
            </Text>
          ))}
        </View>

        {colorAnalysis ? (
          <View
            style={[
              styles.compatibilitySection,
              styles.compatibilitySectionDivider,
            ]}
          >
            <View style={styles.compatibilityBadgeRow}>
              <Text style={styles.compatibilitySectionTitle}>
                COLOUR ANALYSIS
              </Text>
              <Text style={styles.compatibilityClassText}>
                {colorAnalysis.foreground_extraction_status === 'complete'
                  ? 'Foreground mask'
                  : colorAnalysis.foreground_extraction_status === 'partial'
                    ? 'Partial fallback'
                    : 'Raw fallback'}
              </Text>
            </View>
            <View style={styles.colorSwatchRow}>
              {colorAnalysis.items.map((colorItem, index) => (
                <View
                  key={`${colorItem.item_id ?? index}-${colorItem.dominant_hex}`}
                  style={styles.colorSwatchPill}
                >
                  <View
                    style={[
                      styles.colorSwatchDot,
                      { backgroundColor: colorItem.dominant_hex },
                    ]}
                  />
                  <Text style={styles.colorSwatchLabel}>
                    {colorItem.color_name || colorItem.dominant_hex}
                    {colorItem.source === 'raw_image_fallback' ? ' (raw)' : ''}
                  </Text>
                </View>
              ))}
            </View>
            {colorAnalysis.warnings.map((warning) => (
              <Text key={warning} style={styles.compatibilityWarningText}>
                • {warning}
              </Text>
            ))}
          </View>
        ) : null}

        <View style={styles.rawMlTransparencyBox}>
          <Text style={styles.rawMlTransparencyTitle}>
            COMPATIBILITY SCORE WITHHELD
          </Text>
          <Text style={styles.rawMlTransparencyText}>
            A compatibility score is not shown because this selection failed
            structural validation. Adjust your selected pieces to form a valid
            outfit structure.
          </Text>
        </View>
      </View>
    );
  }

  return (
    <View style={styles.compatibilityResultBox}>
      {structural ? (
        <View style={styles.compatibilitySection}>
          <View style={styles.compatibilityBadgeRow}>
            <Text style={styles.compatibilitySectionTitle}>
              STRUCTURAL VALIDATION
            </Text>
            <View
              style={[
                styles.compatibilityBadge,
                styles.compatibilityBadgePass,
              ]}
            >
              <Text
                style={[
                  styles.compatibilityBadgeText,
                  styles.compatibilityBadgePassText,
                ]}
              >
                Valid structure
              </Text>
            </View>
          </View>
          {display.structuralWarnings.map((warning) => (
            <Text key={warning} style={styles.compatibilityWarningText}>
              • {warning}
            </Text>
          ))}
        </View>
      ) : null}

      {colorAnalysis ? (
        <View
          style={[
            styles.compatibilitySection,
            structural ? styles.compatibilitySectionDivider : undefined,
          ]}
        >
          <View style={styles.compatibilityBadgeRow}>
            <Text style={styles.compatibilitySectionTitle}>
              COLOUR ANALYSIS
            </Text>
            <Text style={styles.compatibilityClassText}>
              {colorAnalysis.foreground_extraction_status === 'complete'
                ? 'Foreground mask'
                : colorAnalysis.foreground_extraction_status === 'partial'
                  ? 'Partial fallback'
                  : 'Raw fallback'}
            </Text>
          </View>
          {colorAnalysis.mean_compatibility_score !== null ? (
            <Text style={styles.compatibilityColorSummary}>
              Colour harmony:{' '}
              <Text style={styles.compatibilityColorSummaryValue}>
                {colorAnalysis.mean_compatibility_score.toFixed(1)} / 100
              </Text>
            </Text>
          ) : null}
          <View style={styles.colorSwatchRow}>
            {colorAnalysis.items.map((colorItem, index) => (
              <View
                key={`${colorItem.item_id ?? index}-${colorItem.dominant_hex}`}
                style={styles.colorSwatchPill}
              >
                <View
                  style={[
                    styles.colorSwatchDot,
                    { backgroundColor: colorItem.dominant_hex },
                  ]}
                />
                <Text style={styles.colorSwatchLabel}>
                  {colorItem.color_name || colorItem.dominant_hex}
                  {colorItem.source === 'raw_image_fallback' ? ' (raw)' : ''}
                </Text>
              </View>
            ))}
          </View>
          {colorAnalysis.warnings.map((warning) => (
            <Text key={warning} style={styles.compatibilityWarningText}>
              • {warning}
            </Text>
          ))}
        </View>
      ) : null}

      <View
        style={[
          styles.compatibilitySection,
          structural || colorAnalysis
            ? styles.compatibilitySectionDivider
            : undefined,
        ]}
      >
        <View style={styles.compatibilityBadgeRow}>
          <Text style={styles.compatibilitySectionTitle}>
            ESTIMATED ML PREDICTION
          </Text>
          <View
            style={[
              styles.compatibilityBadge,
              display.showCompatibleBadge
                ? styles.compatibilityBadgePass
                : styles.compatibilityBadgeFail,
            ]}
          >
            <Text
              style={[
                styles.compatibilityBadgeText,
                display.showCompatibleBadge
                  ? styles.compatibilityBadgePassText
                  : styles.compatibilityBadgeFailText,
              ]}
            >
              {display.finalLabel} · Class {display.rawModelClass}
            </Text>
          </View>
        </View>

        {display.showNumericalScore && display.displayScoreText !== null ? (
          <View style={styles.compatibilityScoreRow}>
            <Text style={styles.compatibilityScoreLabel}>
              ESTIMATED ML SCORE
            </Text>
            <Text style={styles.compatibilityScoreValue}>
              {display.displayScoreText}{' '}
              <Text style={styles.compatibilityScoreScale}>/ 1.00</Text>
            </Text>
          </View>
        ) : null}

        {display.showProgressBar ? (
          <View style={styles.compatibilityBarTrack}>
            <View
              style={[
                styles.compatibilityBarFill,
                {
                  backgroundColor: display.showCompatibleBadge
                    ? authPalette.success
                    : authPalette.rose,
                  width: `${barPercent}%`,
                },
              ]}
            />
          </View>
        ) : null}

        <Text style={styles.compatibilityDisclaimer}>
          This score (0.00–1.00) is an estimated ML prediction for class 1, not
          a guaranteed stylishness percentage.
        </Text>
      </View>
    </View>
  );
}

function ActionButton({
  label,
  onPress,
  loading = false,
  disabled = false,
  secondary = false,
}: {
  label: string;
  onPress: () => void;
  loading?: boolean;
  disabled?: boolean;
  secondary?: boolean;
}) {
  const isDisabled = disabled || loading;

  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ disabled: isDisabled }}
      disabled={isDisabled}
      onPress={onPress}
      style={[
        styles.actionButton,
        secondary && styles.actionButtonSecondary,
        isDisabled && styles.actionButtonDisabled,
      ]}
    >
      {loading ? (
        <ActivityIndicator
          color={secondary ? authPalette.charcoal : '#FFFFFF'}
        />
      ) : (
        <Text
          style={[
            styles.actionButtonText,
            secondary && styles.actionButtonSecondaryText,
          ]}
        >
          {label}
        </Text>
      )}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  container: {
    backgroundColor: '#FAF7F2',
    flex: 1,
  },
  flex: {
    flex: 1,
  },
  content: {
    padding: 22,
    paddingBottom: 44,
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
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 1,
  },
  logo: {
    color: authPalette.charcoal,
    fontSize: 23,
    fontWeight: '600',
    letterSpacing: -1,
  },
  eyebrow: {
    color: authPalette.rose,
    fontSize: 9,
    letterSpacing: 1.8,
  },
  title: {
    color: authPalette.charcoal,
    fontSize: 32,
    fontWeight: '400',
    marginTop: 7,
  },
  subtitle: {
    color: authPalette.muted,
    fontSize: 14,
    marginTop: 6,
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
    fontSize: 17,
    fontWeight: '500',
  },
  countText: {
    color: authPalette.muted,
    fontSize: 12,
  },
  resetLayoutButton: {
    alignSelf: 'flex-end',
    paddingHorizontal: 8,
    paddingVertical: 6,
  },
  resetLayoutText: {
    color: authPalette.rose,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 0.6,
  },
  addButton: {
    borderColor: authPalette.rose,
    borderRadius: 9,
    borderWidth: 1,
    paddingHorizontal: 11,
    paddingVertical: 9,
  },
  addButtonText: {
    color: authPalette.rose,
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 0.6,
  },
  selectedList: {
    gap: 8,
    marginTop: 10,
  },
  selectedItem: {
    alignItems: 'center',
    backgroundColor: '#FFFFFF',
    borderColor: authPalette.border,
    borderRadius: 12,
    borderWidth: 1,
    flexDirection: 'row',
    gap: 10,
    padding: 8,
  },
  selectedImage: {
    height: 58,
    width: 52,
  },
  selectedDetails: {
    flex: 1,
  },
  selectedName: {
    color: authPalette.charcoal,
    fontSize: 13,
    fontWeight: '500',
  },
  sizeAdjusters: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 5,
    marginTop: 6,
  },
  sizeLabel: {
    color: authPalette.muted,
    fontSize: 8,
    letterSpacing: 0.4,
    marginRight: 2,
  },
  sizeButton: {
    alignItems: 'center',
    backgroundColor: '#F0E8DF',
    borderRadius: 10,
    height: 20,
    justifyContent: 'center',
    width: 20,
  },
  sizeButtonText: {
    color: authPalette.charcoal,
    fontSize: 14,
    lineHeight: 16,
  },
  sizeValue: {
    color: authPalette.muted,
    fontSize: 9,
    minWidth: 29,
    textAlign: 'center',
  },
  removeButton: {
    alignItems: 'center',
    height: 36,
    justifyContent: 'center',
    width: 36,
  },
  removeText: {
    color: authPalette.rose,
    fontSize: 25,
  },
  helperText: {
    color: authPalette.muted,
    fontSize: 13,
    marginVertical: 12,
  },
  suggestionsCard: {
    backgroundColor: '#F0E8DF',
    borderRadius: 13,
    marginTop: 14,
    padding: 12,
  },
  suggestionsHeading: {
    color: authPalette.rose,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 0.6,
    marginBottom: 5,
  },
  suggestionRow: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    minHeight: 32,
  },
  suggestionText: {
    color: authPalette.charcoal,
    flex: 1,
    fontSize: 11,
  },
  dismissSuggestion: {
    alignItems: 'center',
    height: 30,
    justifyContent: 'center',
    width: 30,
  },
  dismissSuggestionText: {
    color: authPalette.muted,
    fontSize: 20,
  },
  compatibilityCard: {
    backgroundColor: '#FFFFFF',
    borderColor: authPalette.border,
    borderRadius: 16,
    borderWidth: 1,
    marginTop: 20,
    padding: 16,
  },
  compatibilityEyebrow: {
    color: authPalette.rose,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 1.5,
    marginBottom: 4,
  },
  compatibilityErrorWrap: {
    marginTop: 12,
  },
  compatibilityLoadingBox: {
    alignItems: 'center',
    backgroundColor: '#FAF7F2',
    borderColor: authPalette.border,
    borderRadius: 12,
    borderWidth: 1,
    flexDirection: 'row',
    gap: 12,
    marginTop: 14,
    padding: 12,
  },
  compatibilityLoadingTextWrap: {
    flex: 1,
    gap: 3,
  },
  compatibilityLoadingTitle: {
    color: authPalette.charcoal,
    fontSize: 13,
    fontWeight: '500',
  },
  compatibilityLoadingHint: {
    color: authPalette.muted,
    fontSize: 11,
    lineHeight: 16,
  },
  compatibilityResultBox: {
    backgroundColor: '#FAF7F2',
    borderColor: authPalette.border,
    borderRadius: 12,
    borderWidth: 1,
    marginTop: 14,
    padding: 14,
  },
  invalidAssessmentBanner: {
    backgroundColor: '#FDF6F5',
    borderColor: '#E5C5C1',
    borderRadius: 10,
    borderWidth: 1,
    gap: 6,
    padding: 12,
  },
  invalidAssessmentEyebrow: {
    color: authPalette.error,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 1.2,
  },
  invalidAssessmentTitle: {
    color: authPalette.error,
    fontSize: 16,
    fontWeight: '600',
  },
  rawMlTransparencyBox: {
    backgroundColor: '#F3EEE8',
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    gap: 4,
    marginTop: 14,
    padding: 11,
  },
  rawMlTransparencyTitle: {
    color: authPalette.muted,
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 0.4,
  },
  rawMlTransparencyText: {
    color: authPalette.muted,
    fontSize: 11,
    lineHeight: 16,
  },
  compatibilitySection: {
    gap: 6,
  },
  compatibilitySectionDivider: {
    borderTopColor: authPalette.border,
    borderTopWidth: 1,
    marginTop: 12,
    paddingTop: 12,
  },
  compatibilitySectionTitle: {
    color: authPalette.muted,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 1.2,
  },
  compatibilityIssueText: {
    color: authPalette.error,
    fontSize: 12,
    lineHeight: 17,
  },
  compatibilityWarningText: {
    color: authPalette.muted,
    fontSize: 11,
    lineHeight: 16,
  },
  compatibilityColorSummary: {
    color: authPalette.muted,
    fontSize: 12,
  },
  compatibilityColorSummaryValue: {
    color: authPalette.charcoal,
    fontWeight: '600',
  },
  colorSwatchRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
    marginTop: 2,
  },
  colorSwatchPill: {
    alignItems: 'center',
    backgroundColor: '#FFFFFF',
    borderColor: authPalette.border,
    borderRadius: 999,
    borderWidth: 1,
    flexDirection: 'row',
    gap: 6,
    paddingHorizontal: 9,
    paddingVertical: 4,
  },
  colorSwatchDot: {
    borderColor: authPalette.border,
    borderRadius: 6,
    borderWidth: 1,
    height: 12,
    width: 12,
  },
  colorSwatchLabel: {
    color: authPalette.charcoal,
    fontSize: 11,
  },
  compatibilityBadgeRow: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  compatibilityBadge: {
    borderRadius: 999,
    paddingHorizontal: 11,
    paddingVertical: 5,
  },
  compatibilityBadgePass: {
    backgroundColor: '#EAF0E8',
  },
  compatibilityBadgeFail: {
    backgroundColor: '#F6E8E6',
  },
  compatibilityBadgeText: {
    fontSize: 12,
    fontWeight: '600',
  },
  compatibilityBadgePassText: {
    color: authPalette.success,
  },
  compatibilityBadgeFailText: {
    color: authPalette.error,
  },
  compatibilityClassText: {
    color: authPalette.muted,
    fontSize: 11,
    fontWeight: '600',
    letterSpacing: 0.6,
  },
  compatibilityScoreRow: {
    alignItems: 'baseline',
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginTop: 12,
  },
  compatibilityScoreLabel: {
    color: authPalette.muted,
    fontSize: 10,
    letterSpacing: 1.2,
  },
  compatibilityScoreValue: {
    color: authPalette.charcoal,
    fontSize: 22,
    fontWeight: '600',
  },
  compatibilityScoreScale: {
    color: authPalette.muted,
    fontSize: 12,
    fontWeight: '400',
  },
  compatibilityBarTrack: {
    backgroundColor: authPalette.border,
    borderRadius: 999,
    height: 7,
    marginTop: 8,
    overflow: 'hidden',
    width: '100%',
  },
  compatibilityBarFill: {
    borderRadius: 999,
    height: '100%',
  },
  compatibilityDisclaimer: {
    color: authPalette.muted,
    fontSize: 11,
    lineHeight: 16,
    marginTop: 10,
  },
  formCard: {
    backgroundColor: '#FFFFFF',
    borderColor: authPalette.border,
    borderRadius: 16,
    borderWidth: 1,
    marginTop: 26,
    padding: 16,
  },
  fieldLabel: {
    color: authPalette.muted,
    fontSize: 9,
    letterSpacing: 1.4,
    marginTop: 17,
  },
  input: {
    backgroundColor: '#FAF7F2',
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    color: authPalette.charcoal,
    fontSize: 14,
    marginTop: 8,
    minHeight: 48,
    paddingHorizontal: 13,
    paddingVertical: 11,
  },
  descriptionInput: {
    minHeight: 92,
  },
  chipList: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
    marginTop: 10,
  },
  chip: {
    backgroundColor: '#FAF7F2',
    borderColor: authPalette.border,
    borderRadius: 18,
    borderWidth: 1,
    paddingHorizontal: 12,
    paddingVertical: 9,
  },
  chipSelected: {
    backgroundColor: authPalette.charcoal,
    borderColor: authPalette.charcoal,
  },
  legacyOccasionNote: {
    color: authPalette.muted,
    fontSize: 11,
    lineHeight: 16,
    marginTop: 10,
  },
  chipText: {
    color: authPalette.charcoal,
    fontSize: 11,
  },
  chipTextSelected: {
    color: '#FFFFFF',
  },
  favoriteToggle: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 9,
    marginTop: 18,
  },
  favoriteHeart: {
    color: authPalette.muted,
    fontSize: 23,
  },
  favoriteHeartActive: {
    color: authPalette.rose,
  },
  favoriteText: {
    color: authPalette.charcoal,
    fontSize: 13,
  },
  actionButton: {
    alignItems: 'center',
    backgroundColor: authPalette.charcoal,
    borderRadius: 10,
    justifyContent: 'center',
    marginTop: 18,
    minHeight: 50,
    paddingHorizontal: 14,
  },
  actionButtonSecondary: {
    backgroundColor: '#FAF7F2',
    borderColor: authPalette.border,
    borderWidth: 1,
  },
  actionButtonDisabled: {
    opacity: 0.65,
  },
  actionButtonText: {
    color: '#FFFFFF',
    fontSize: 11,
    fontWeight: '600',
    letterSpacing: 1,
  },
  actionButtonSecondaryText: {
    color: authPalette.charcoal,
  },
  stateCard: {
    alignItems: 'center',
    backgroundColor: '#F0E8DF',
    borderRadius: 16,
    gap: 12,
    marginTop: 24,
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
  },
  pickerHeader: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingHorizontal: 18,
    paddingVertical: 12,
  },
  pickerChips: {
    gap: 8,
    paddingHorizontal: 18,
    paddingVertical: 12,
  },
  pickerList: {
    gap: 9,
    padding: 18,
    paddingBottom: 28,
  },
  pickerItem: {
    alignItems: 'center',
    backgroundColor: '#FFFFFF',
    borderColor: authPalette.border,
    borderRadius: 12,
    borderWidth: 1,
    flexDirection: 'row',
    gap: 11,
    padding: 9,
  },
  pickerItemSelected: {
    backgroundColor: '#F4EBE9',
    borderColor: authPalette.rose,
  },
  pickerImage: {
    height: 68,
    width: 58,
  },
  selectionMark: {
    alignItems: 'center',
    borderColor: authPalette.border,
    borderRadius: 6,
    borderWidth: 1,
    height: 24,
    justifyContent: 'center',
    width: 24,
  },
  selectionMarkSelected: {
    backgroundColor: authPalette.rose,
    borderColor: authPalette.rose,
  },
  selectionCheck: {
    color: '#FFFFFF',
    fontWeight: '700',
  },
  pickerFooter: {
    backgroundColor: '#FAF7F2',
    borderTopColor: authPalette.border,
    borderTopWidth: 1,
    paddingHorizontal: 18,
    paddingBottom: 12,
  },
});
