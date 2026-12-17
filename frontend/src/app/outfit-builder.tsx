import { router, useFocusEffect, useLocalSearchParams } from 'expo-router';
import { type ComponentRef, useCallback, useEffect, useMemo, useRef, useState } from 'react';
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
import { deriveFriendlyVerdict } from '@/lib/outfit-compatibility';
import { removeItemIds, toggleItemId } from '@/lib/recommendation-results';
import { matchesClothingSearch } from '@/lib/wardrobe-search';

const OCCASIONS: OutfitOccasion[] = [
  'Casual',
  'University',
  'Office',
  'Formal',
  'Party',
  'Wedding',
  'Funeral',
  'Daily Wear',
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
    season?: string;
    occasion?: string | string[];
  }>();
  const {
    outfitId: outfitIdParam,
    itemIds: itemIdsParam,
    occasion: occasionParam,
  } = params;
  const outfitId = outfitIdParam ? Number(outfitIdParam) : null;
  const isEditing = outfitId !== null;
  const requestedItemIds = Array.isArray(itemIdsParam) ? itemIdsParam[0] : itemIdsParam;
  const requestedOccasion = Array.isArray(occasionParam)
    ? occasionParam[0]
    : occasionParam;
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
  const [sizeAdjustments, setSizeAdjustments] = useState<Record<number, number>>({});
  const [dismissedSuggestions, setDismissedSuggestions] = useState<string[]>([]);
  const [searchText, setSearchText] = useState('');
  const [selectedCategory, setSelectedCategory] = useState('All');
  const [season, setSeason] = useState<'summer' | 'winter' | 'all_seasons'>(
    params.season === 'summer' || params.season === 'winter'
      ? params.season
      : 'all_seasons',
  );
  const [selectionOpen, setSelectionOpen] = useState(false);
  const [pageRecallVisible, setPageRecallVisible] = useState(false);
  const [pickerRecallVisible, setPickerRecallVisible] = useState(false);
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
  const pageScrollRef = useRef<ComponentRef<typeof ScrollView>>(null);
  const pickerScrollRef = useRef<ComponentRef<typeof ScrollView>>(null);
  const pageScrollOffsetRef = useRef(0);
  const selectedPreviewLayoutRef = useRef({ top: 0, bottom: 0 });

  const selectedItems = useMemo(() => {
    const itemsById = new Map(wardrobeItems.map((item) => [item.ItemId, item] as const));
    return selectedItemIds.flatMap((id) => {
      const item = itemsById.get(id);
      return item ? [item] : [];
    });
  }, [selectedItemIds, wardrobeItems]);
  const selectionKey = useMemo(
    () =>
      [...selectedItems.map((item) => item.ItemId)].sort((left, right) => left - right).join(','),
    [selectedItems],
  );
  const compatibilityResult =
    compatibilityState.selectionKey === selectionKey ? compatibilityState.result : null;
  const compatibilityError =
    compatibilityState.selectionKey === selectionKey ? compatibilityState.error : '';

  const updatePageRecallVisibility = useCallback(
    (scrollOffset: number) => {
      const shouldShow =
        selectedItems.length > 0 && scrollOffset > selectedPreviewLayoutRef.current.bottom;
      setPageRecallVisible((current) => current === shouldShow ? current : shouldShow);
    },
    [selectedItems.length],
  );

  useEffect(() => {
    updatePageRecallVisibility(pageScrollOffsetRef.current);
  }, [updatePageRecallVisibility]);


  useEffect(
    () => () => {
      compatibilityRequestIdRef.current += 1;
    },
    [],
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
        missing: categoriesText.includes('traditional') && !categoriesText.includes('dupatta'),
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
      (suggestion) => suggestion.missing && !dismissedSuggestions.includes(suggestion.key),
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
          savedOccasions.filter((value) => !OCCASIONS.includes(value as OutfitOccasion)),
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
            .filter((id) => Number.isSafeInteger(id) && id > 0),
        );
        setSelectedItemIds(
          items.filter((item) => requestedIdSet.has(item.ItemId)).map((item) => item.ItemId),
        );
        const suggestedOccasion = requestedOccasion?.trim();
        if (suggestedOccasion) {
          const matchingOccasion = OCCASIONS.find(
            (value) => value.toLowerCase() === suggestedOccasion.toLowerCase(),
          );
          setOccasions([matchingOccasion ?? 'Other']);
          setOutfitName(`${suggestedOccasion} look`);
          if (!matchingOccasion) setDescription(`For ${suggestedOccasion}`);
        }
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
  }, [outfitId, requestedItemIds, requestedOccasion]);

  useFocusEffect(
    useCallback(() => {
      void loadData();
    }, [loadData]),
  );

  const pickerCategories = useMemo(() => {
    const preferredOrder = new Map(
      PREFERRED_PICKER_CATEGORIES.map((name, index) => [name.toLowerCase(), index] as const),
    );
    const orderedNames = [...categories]
      .sort((left, right) => {
        const leftOrder =
          preferredOrder.get(left.CategoryName.toLowerCase()) ?? Number.MAX_SAFE_INTEGER;
        const rightOrder =
          preferredOrder.get(right.CategoryName.toLowerCase()) ?? Number.MAX_SAFE_INTEGER;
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
          (season === 'all_seasons' ||
            (item.Season ?? 'all_seasons') === 'all_seasons' ||
            item.Season === season) &&
          (selectedCategory === 'All' ||
            item.CategoryName.toLowerCase() === selectedCategory.toLowerCase()),
      ),
    [searchText, selectedCategory, wardrobeItems, season],
  );

  function toggleItem(itemId: number): void {
    compatibilityRequestIdRef.current += 1;
    setCheckingCompatibility(false);
    setSelectedItemIds((current) => toggleItemId(current, itemId));
  }

  function removeSelectedItem(itemId: number): void {
    compatibilityRequestIdRef.current += 1;
    setCheckingCompatibility(false);
    setSelectedItemIds((current) => removeItemIds(current, [itemId]));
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
        error: 'Pick at least 2 pieces to check whether they go together.',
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
          notice: isEditing ? 'Outfit updated successfully.' : 'Outfit saved successfully.',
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
          ref={pageScrollRef}
          contentContainerStyle={styles.content}
          keyboardShouldPersistTaps="handled"
          onScroll={(event) => {
            const scrollOffset = event.nativeEvent.contentOffset.y;
            pageScrollOffsetRef.current = scrollOffset;
            updatePageRecallVisibility(scrollOffset);
          }}
          scrollEventThrottle={16}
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
          <Text style={styles.title}>{isEditing ? 'Edit your outfit' : 'Create an Outfit'}</Text>
          <View style={styles.eyebrowRow}>
            <View style={styles.eyebrowDash} />
            <Text style={styles.eyebrow}>YOUR WARDROBE, YOUR WAY</Text>
          </View>
          {isEditing ? (
            <Text style={styles.subtitle}>Mix and match your wardrobe.</Text>
          ) : null}

          {error ? <AuthMessage message={error} /> : null}
          {loading ? (
            <View style={styles.stateCard}>
              <ActivityIndicator color={authPalette.coffee} size="large" />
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
              <View
                onLayout={(event) => {
                  const { y, height } = event.nativeEvent.layout;
                  selectedPreviewLayoutRef.current = { top: y, bottom: y + height };
                  updatePageRecallVisibility(pageScrollOffsetRef.current);
                }}
              >
                {token ? (
                  <OutfitFlatLay
                    boardOnly
                    items={selectedItems}
                    sizeAdjustments={sizeAdjustments}
                    token={token}
                  />
                ) : null}
              </View>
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
                  onPress={() => {
                    setPickerRecallVisible(false);
                    setSelectionOpen(true);
                  }}
                  style={styles.addButton}
                >
                  <Text style={styles.addButtonText}>＋ ADD ITEMS</Text>
                </Pressable>
              </View>
              {selectedItems.length > 0 ? (
                <ScrollView
                  contentContainerStyle={styles.selectedList}
                  horizontal
                  showsHorizontalScrollIndicator={false}
                  style={styles.selectedListScroll}
                >
                  {selectedItems.map((item) => (
                    <View key={item.ItemId} style={styles.selectedItem}>
                      <View style={styles.selectedImageFrame}>
                        {token ? (
                          <AuthenticatedClothingImage
                            item={item}
                            token={token}
                            style={styles.selectedImage}
                          />
                        ) : null}
                        <Pressable
                          accessibilityLabel={`Remove ${item.ItemName ?? item.CategoryName} from outfit`}
                          accessibilityRole="button"
                          hitSlop={8}
                          onPress={() => removeSelectedItem(item.ItemId)}
                          style={styles.selectedRemoveButton}
                        >
                          <Text style={styles.selectedRemoveText}>×</Text>
                        </Pressable>
                      </View>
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
                    </View>
                  ))}
                </ScrollView>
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
                      <Text style={styles.suggestionText}>{suggestion.label}</Text>
                      <Pressable
                        accessibilityLabel={`Dismiss suggestion: ${suggestion.label}`}
                        accessibilityRole="button"
                        onPress={() =>
                          setDismissedSuggestions((current) => [...current, suggestion.key])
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
                <Text style={styles.compatibilityEyebrow}>OUTFIT CHECK</Text>
                <Text style={styles.sectionTitle}>Do these go together?</Text>
                <Text style={styles.mutedText}>
                  {selectedItems.length < 2
                    ? 'Pick at least 2 pieces with photos, then check whether they go together.'
                    : 'Get a quick score out of 10 and simple tips on colours and pairing.'}
                </Text>

                {compatibilityError ? (
                  <View style={styles.compatibilityErrorWrap}>
                    <AuthMessage message={compatibilityError} />
                  </View>
                ) : null}

                {checkingCompatibility ? (
                  <View style={styles.compatibilityLoadingBox}>
                    <ActivityIndicator color={authPalette.coffee} />
                    <View style={styles.compatibilityLoadingTextWrap}>
                      <Text style={styles.compatibilityLoadingTitle}>Checking your outfit…</Text>
                      <Text style={styles.compatibilityLoadingHint}>
                        The first check can take up to 30 seconds.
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
                      ? 'CHECKING…'
                      : compatibilityResult
                        ? 'CHECK AGAIN'
                        : 'CHECK MY OUTFIT'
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
                            : [...current, option],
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
                  <Text style={[styles.favoriteHeart, isFavorite && styles.favoriteHeartActive]}>
                    {isFavorite ? '♥' : '♡'}
                  </Text>
                  <Text style={styles.favoriteText}>Save as favourite</Text>
                </Pressable>
              </View>
              <ActionButton
                label={saving ? 'SAVING...' : isEditing ? 'SAVE CHANGES' : 'SAVE OUTFIT'}
                loading={saving}
                onPress={() => void handleSave()}
              />
            </>
          )}
        </ScrollView>
      </KeyboardAvoidingView>

      {pageRecallVisible && selectedItems.length > 0 && token ? (
        <SelectedItemsRecall
          items={selectedItems}
          placement="page"
          token={token}
          onRemove={removeSelectedItem}
          onPress={() =>
            pageScrollRef.current?.scrollTo({
              y: Math.max(0, selectedPreviewLayoutRef.current.top - 12),
              animated: true,
            })
          }
        />
      ) : null}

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
            <Text style={styles.countText}>{selectedItemIds.length} selected</Text>
          </View>
          <ScrollView
            horizontal
            showsHorizontalScrollIndicator={false}
            contentContainerStyle={styles.pickerChips}
            style={styles.pickerCategoryScroll}
          >
            {([
              ['summer', 'Summer'],
              ['winter', 'Winter'],
              ['all_seasons', 'All Seasons'],
            ] as const).map(([value, label]) => (
              <Pressable
                key={value}
                onPress={() => setSeason(value)}
                style={[styles.chip, season === value && styles.chipSelected]}
              >
                <Text style={[styles.chipText, season === value && styles.chipTextSelected]}>{label}</Text>
              </Pressable>
            ))}
          </ScrollView>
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
            style={styles.pickerCategoryScroll}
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
          <View style={styles.pickerListContainer}>
            <ScrollView
              ref={pickerScrollRef}
              contentContainerStyle={styles.pickerList}
              keyboardShouldPersistTaps="handled"
              onScroll={(event) => {
                const isScrolled = event.nativeEvent.contentOffset.y > 24;
                setPickerRecallVisible((current) => current === isScrolled ? current : isScrolled);
              }}
              scrollEventThrottle={16}
              style={styles.pickerScroll}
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
                      style={[styles.pickerItem, selected && styles.pickerItemSelected]}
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
                      <View style={[styles.selectionMark, selected && styles.selectionMarkSelected]}>
                        <Text style={styles.selectionCheck}>{selected ? '✓' : ''}</Text>
                      </View>
                    </Pressable>
                  );
                })
              )}
            </ScrollView>
            {pickerRecallVisible && selectedItems.length > 0 && token ? (
              <SelectedItemsRecall
                items={selectedItems}
                placement="picker"
                token={token}
                onRemove={removeSelectedItem}
                onPress={() => pickerScrollRef.current?.scrollTo({ y: 0, animated: true })}
              />
            ) : null}
          </View>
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

function SelectedItemsRecall({
  items,
  placement,
  token,
  onPress,
  onRemove,
}: {
  items: ClothingItem[];
  placement: 'page' | 'picker';
  token: string;
  onPress: () => void;
  onRemove: (itemId: number) => void;
}) {
  const labels = items.slice(-2).map((item) => item.ItemName || item.CategoryName);

  return (
    <View
      pointerEvents="box-none"
      style={[
        styles.selectionRecallPosition,
        placement === 'page' ? styles.pageRecallPosition : styles.pickerRecallPosition,
      ]}
    >
      <View style={styles.selectionRecall}>
        <ScrollView
          contentContainerStyle={styles.selectionRecallImages}
          horizontal
          showsHorizontalScrollIndicator={false}
          style={styles.selectionRecallScroll}
        >
          {items.map((item) => (
            <View key={item.ItemId} style={styles.selectionRecallThumb}>
              <Pressable
                accessibilityHint={placement === 'page'
                  ? 'Scroll back to your selected outfit preview'
                  : 'Scroll back to the wardrobe list'}
                accessibilityLabel={`${item.ItemName || item.CategoryName} selected`}
                accessibilityRole="button"
                onPress={onPress}
              >
                <AuthenticatedClothingImage
                  item={item}
                  token={token}
                  style={styles.selectionRecallImage}
                />
              </Pressable>
              <Pressable
                accessibilityLabel={`Remove ${item.ItemName || item.CategoryName} from outfit`}
                accessibilityRole="button"
                hitSlop={6}
                onPress={() => onRemove(item.ItemId)}
                style={styles.selectionRecallRemove}
              >
                <Text style={styles.selectionRecallRemoveText}>×</Text>
              </Pressable>
            </View>
          ))}
        </ScrollView>
        <Pressable
          accessibilityHint={placement === 'page'
            ? 'Scroll back to your selected outfit preview'
            : 'Scroll back to the wardrobe list'}
          accessibilityLabel={`${items.length} selected: ${labels.join(', ')}`}
          accessibilityRole="button"
          onPress={onPress}
          style={styles.selectionRecallText}
        >
          <Text style={styles.selectionRecallCount}>
            {items.length} {items.length === 1 ? 'piece' : 'pieces'} selected
          </Text>
          <Text numberOfLines={1} style={styles.selectionRecallLabels}>
            {labels.join(' · ')}
          </Text>
        </Pressable>
      </View>
    </View>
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
      <Text style={[styles.chipText, selected && styles.chipTextSelected]}>{label}</Text>
    </Pressable>
  );
}

function CompatibilityResultView({ result }: { result: OutfitCompatibilityResponse }) {
  const verdict = deriveFriendlyVerdict(result);
  const colours = result.color_analysis?.items ?? [];
  const toneColour =
    verdict.tone === 'great' || verdict.tone === 'good'
      ? authPalette.success
      : verdict.tone === 'okay'
        ? authPalette.warning
        : authPalette.coffee;

  return (
    <View style={styles.compatibilityResultBox}>
      <View style={styles.compatibilityBadgeRow}>
        <Text style={[styles.verdictTitle, { color: toneColour }]}>{verdict.title}</Text>
        {verdict.scoreOutOf10 !== null ? (
          <Text style={styles.verdictScore}>
            {verdict.scoreOutOf10.toFixed(1)}
            <Text style={styles.verdictScoreScale}> / 10</Text>
          </Text>
        ) : null}
      </View>

      {verdict.scoreOutOf10 !== null ? (
        <View style={styles.compatibilityBarTrack}>
          <View
            style={[
              styles.compatibilityBarFill,
              {
                backgroundColor: toneColour,
                width: `${verdict.scoreOutOf10 * 10}%`,
              },
            ]}
          />
        </View>
      ) : null}

      {verdict.reasons.map((reason) => (
        <Text key={reason} style={styles.verdictReason}>
          • {reason}
        </Text>
      ))}

      {colours.length > 0 ? (
        <View style={styles.colorSwatchRow}>
          {colours.map((colorItem, index) => (
            <View
              key={`${colorItem.item_id ?? index}-${colorItem.dominant_hex}`}
              style={styles.colorSwatchPill}
            >
              <View style={[styles.colorSwatchDot, { backgroundColor: colorItem.dominant_hex }]} />
              <Text style={styles.colorSwatchLabel}>
                {colorItem.color_name || colorItem.dominant_hex}
              </Text>
            </View>
          ))}
        </View>
      ) : null}

      {verdict.fixes.length > 0 ? (
        <View style={styles.verdictFixBox}>
          <Text style={styles.verdictFixTitle}>
            {verdict.complete ? 'To make it better' : 'What to change'}
          </Text>
          {verdict.fixes.map((fix) => (
            <Text key={fix} style={styles.verdictReason}>
              • {fix}
            </Text>
          ))}
        </View>
      ) : null}

      <Text style={styles.compatibilityDisclaimer}>
        Stylista&apos;s estimate, learned from thousands of real outfits. Your own taste always
        wins.
      </Text>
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
        <ActivityIndicator color={secondary ? authPalette.charcoal : authPalette.white} />
      ) : (
        <Text style={[styles.actionButtonText, secondary && styles.actionButtonSecondaryText]}>
          {label}
        </Text>
      )}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  container: {
    backgroundColor: authPalette.background,
    flex: 1,
  },
  flex: {
    flex: 1,
  },
  content: {
    padding: 22,
    paddingBottom: 44,
  },
  selectionRecallPosition: {
    position: 'absolute',
    right: 16,
    zIndex: 20,
  },
  pageRecallPosition: {
    bottom: 150,
  },
  pickerRecallPosition: {
    bottom: 12,
  },
  selectionRecall: {
    alignItems: 'center',
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 16,
    borderWidth: 1,
    elevation: 5,
    flexDirection: 'row',
    gap: 8,
    maxWidth: 250,
    padding: 8,
    shadowColor: authPalette.charcoal,
    shadowOffset: { width: 0, height: 3 },
    shadowOpacity: 0.16,
    shadowRadius: 6,
  },
  selectionRecallImages: {
    flexDirection: 'row',
    gap: 4,
  },
  selectionRecallScroll: {
    flexGrow: 0,
    width: 110,
  },
  selectionRecallThumb: {
    height: 42,
    position: 'relative',
    width: 36,
  },
  selectionRecallImage: {
    borderRadius: 6,
    height: 42,
    width: 36,
  },
  selectionRecallRemove: {
    alignItems: 'center',
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    elevation: 4,
    height: 20,
    justifyContent: 'center',
    position: 'absolute',
    right: 1,
    top: 1,
    width: 20,
    zIndex: 4,
  },
  selectionRecallRemoveText: {
    color: authPalette.coffee,
    fontSize: 15,
    fontWeight: '700',
    lineHeight: 17,
  },
  selectionRecallText: {
    flex: 1,
    minWidth: 0,
  },
  selectionRecallCount: {
    color: authPalette.charcoal,
    fontSize: 10,
    fontWeight: '700',
  },
  selectionRecallLabels: {
    color: authPalette.muted,
    fontSize: 9,
    marginTop: 2,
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
    color: '#75835F',
    fontSize: 14,
    fontWeight: '600',
    letterSpacing: 1.6,
  },
  eyebrowRow: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 8,
    marginBottom: 22,
    marginTop: 10,
  },
  eyebrowDash: {
    backgroundColor: '#75835F',
    borderRadius: 2,
    height: 3,
    width: 22,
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
    marginBottom: 8,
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
    color: authPalette.coffee,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 0.6,
  },
  addButton: {
    borderColor: authPalette.coffee,
    borderRadius: 9,
    borderWidth: 1,
    paddingHorizontal: 11,
    paddingVertical: 9,
  },
  addButtonText: {
    color: authPalette.coffee,
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 0.6,
  },
  selectedList: {
    gap: 8,
    paddingRight: 22,
  },
  selectedListScroll: {
    flexGrow: 0,
    marginTop: 10,
  },
  selectedItem: {
    alignItems: 'center',
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 12,
    borderWidth: 1,
    flexDirection: 'row',
    gap: 10,
    padding: 8,
    width: 290,
  },
  selectedImageFrame: {
    height: 58,
    position: 'relative',
    width: 52,
  },
  selectedImage: {
    height: '100%',
    width: '100%',
  },
  selectedRemoveButton: {
    alignItems: 'center',
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 11,
    borderWidth: 1,
    elevation: 4,
    height: 22,
    justifyContent: 'center',
    position: 'absolute',
    right: 2,
    top: 2,
    width: 22,
    zIndex: 4,
  },
  selectedRemoveText: {
    color: authPalette.coffee,
    fontSize: 16,
    fontWeight: '700',
    lineHeight: 18,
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
    backgroundColor: authPalette.softSurface,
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
  helperText: {
    color: authPalette.muted,
    fontSize: 13,
    marginVertical: 12,
  },
  suggestionsCard: {
    backgroundColor: authPalette.softSurface,
    borderColor: authPalette.sage,
    borderRadius: 13,
    borderWidth: 1,
    marginTop: 14,
    padding: 12,
  },
  suggestionsHeading: {
    color: authPalette.coffee,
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
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 16,
    borderWidth: 1,
    marginTop: 20,
    padding: 16,
  },
  compatibilityEyebrow: {
    color: authPalette.coffee,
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
    backgroundColor: authPalette.background,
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
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderRadius: 12,
    borderWidth: 1,
    marginTop: 14,
    padding: 14,
  },
  invalidAssessmentBanner: {
    backgroundColor: authPalette.errorBackground,
    borderColor: authPalette.errorBorder,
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
    backgroundColor: authPalette.softSurface,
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
    backgroundColor: authPalette.white,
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
    backgroundColor: authPalette.successBackground,
  },
  compatibilityBadgeFail: {
    backgroundColor: authPalette.errorBackground,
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
  verdictTitle: {
    flexShrink: 1,
    fontSize: 18,
    fontWeight: '700',
  },
  verdictScore: {
    color: authPalette.charcoal,
    fontSize: 22,
    fontWeight: '700',
  },
  verdictScoreScale: {
    color: authPalette.muted,
    fontSize: 13,
    fontWeight: '500',
  },
  verdictReason: {
    color: authPalette.charcoal,
    fontSize: 14,
    lineHeight: 20,
    marginTop: 6,
  },
  verdictFixBox: {
    backgroundColor: authPalette.warningBackground,
    borderRadius: 12,
    marginTop: 12,
    padding: 12,
  },
  verdictFixTitle: {
    color: authPalette.charcoal,
    fontSize: 13,
    fontWeight: '700',
  },
  compatibilityDisclaimer: {
    color: authPalette.muted,
    fontSize: 11,
    lineHeight: 16,
    marginTop: 10,
  },
  formCard: {
    backgroundColor: authPalette.white,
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
    backgroundColor: authPalette.background,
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
    backgroundColor: authPalette.background,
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
    color: authPalette.white,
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
    color: authPalette.coffee,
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
    backgroundColor: authPalette.background,
    borderColor: authPalette.border,
    borderWidth: 1,
  },
  actionButtonDisabled: {
    opacity: 0.65,
  },
  actionButtonText: {
    color: authPalette.white,
    fontSize: 11,
    fontWeight: '600',
    letterSpacing: 1,
  },
  actionButtonSecondaryText: {
    color: authPalette.charcoal,
  },
  stateCard: {
    alignItems: 'center',
    backgroundColor: authPalette.butter,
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
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 18,
    paddingVertical: 4,
  },
  pickerCategoryScroll: {
    flexGrow: 0,
    flexShrink: 0,
    height: 48,
  },
  pickerList: {
    gap: 9,
    padding: 18,
    paddingBottom: 28,
  },
  pickerListContainer: {
    flex: 1,
    minHeight: 0,
    position: 'relative',
  },
  pickerScroll: {
    flex: 1,
  },
  pickerItem: {
    alignItems: 'center',
    backgroundColor: authPalette.white,
    borderColor: authPalette.border,
    borderRadius: 12,
    borderWidth: 1,
    flexDirection: 'row',
    gap: 11,
    padding: 9,
  },
  pickerItemSelected: {
    backgroundColor: authPalette.butter,
    borderColor: authPalette.sage,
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
    backgroundColor: authPalette.sage,
    borderColor: authPalette.sage,
  },
  selectionCheck: {
    color: authPalette.charcoal,
    fontWeight: '700',
  },
  pickerFooter: {
    backgroundColor: authPalette.background,
    borderTopColor: authPalette.border,
    borderTopWidth: 1,
    paddingHorizontal: 18,
    paddingBottom: 12,
  },
});
