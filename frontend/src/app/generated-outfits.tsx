import { router, useLocalSearchParams } from 'expo-router';
import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
  useWindowDimensions,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { AppNavigationDrawer } from '@/components/app-navigation-drawer';
import { AuthMessage, authPalette as palette } from '@/components/auth-ui';
import { AuthenticatedClothingImage } from '@/components/authenticated-clothing-image';
import { OutfitFlatLay } from '@/components/outfit-flat-lay';
import { removeItemIds, uniqueOutfitsByItems } from '@/lib/recommendation-results';
import {
  ApiError,
  ClothingItem,
  GeneratedOutfitEntry,
  OutfitOccasion,
  createOutfit,
  editOutfitWithAI,
  generateOutfitsFromSelection,
  getApiErrorMessage,
  getClothingItems,
  sendOutfitFeedback,
} from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';

const OCCASIONS: OutfitOccasion[] = [
  'Casual',
  'University',
  'Office',
  'Formal',
  'Party',
  'Wedding',
  'Funeral',
  'Travel',
];

const QUICK_EDIT_PROMPTS = [
  'Add a bag that complements this look',
  'Make this outfit more casual',
  'Make this outfit more formal',
];

const OUTFIT_CAROUSEL_GAP = 14;
const OUTFIT_CAROUSEL_PEEK = 20;
const OUTFIT_CAROUSEL_MAX_CARD_WIDTH = 620;

type VoteState = 'like' | 'dislike' | null;

type EditFeedbackState = {
  type: 'success' | 'info' | 'error';
  message: string;
};

type CardState = {
  outfit: GeneratedOutfitEntry;
  removedItemIds: number[];
  lockedItemIds: number[];
  previousOutfit: GeneratedOutfitEntry | null;
  instruction: string;
  editing: boolean;
  editFeedback: EditFeedbackState | null;
  vote: VoteState;
  saving: boolean;
  savedOutfitId: number | null;
};

function parseItemIds(raw: string | string[] | undefined): number[] {
  const joined = Array.isArray(raw) ? raw.join(',') : raw ?? '';
  const ids = joined
    .split(',')
    .map((part) => Number(part.trim()))
    .filter((id) => Number.isSafeInteger(id) && id > 0);
  return Array.from(new Set(ids));
}

export default function GeneratedOutfitsScreen() {
  const { width: screenWidth } = useWindowDimensions();
  const params = useLocalSearchParams<{
    itemIds?: string | string[];
    occasion?: string;
    season?: string;
  }>();
  const season =
    params.season === 'summer' || params.season === 'winter'
      ? params.season
      : 'all_seasons';
  const carouselAvailableWidth = Math.max(0, screenWidth - 40);
  const carouselCardWidth = Math.min(
    OUTFIT_CAROUSEL_MAX_CARD_WIDTH,
    Math.max(0, carouselAvailableWidth - OUTFIT_CAROUSEL_PEEK * 2),
  );
  const carouselViewportWidth = Math.min(
    carouselAvailableWidth,
    carouselCardWidth + OUTFIT_CAROUSEL_PEEK * 2,
  );
  const requestedIds = useMemo(() => parseItemIds(params.itemIds), [params.itemIds]);

  const [token, setToken] = useState<string | null>(null);
  const [wardrobeItems, setWardrobeItems] = useState<ClothingItem[]>([]);
  const [occasion, setOccasion] = useState<OutfitOccasion | null>(
    params.occasion && (OCCASIONS as string[]).includes(params.occasion)
      ? (params.occasion as OutfitOccasion)
      : null,
  );
  const [cards, setCards] = useState<CardState[]>([]);
  const [loading, setLoading] = useState(true);
  const [message, setMessage] = useState('');
  const [missingCategories, setMissingCategories] = useState<string[]>([]);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  const itemById = useMemo(
    () => new Map(wardrobeItems.map((item) => [item.ItemId, item] as const)),
    [wardrobeItems],
  );

  const selectedItems = useMemo(
    () =>
      requestedIds
        .map((id) => itemById.get(id))
        .filter((item): item is ClothingItem => Boolean(item)),
    [itemById, requestedIds],
  );

  const handleAuthError = useCallback(async (requestError: unknown): Promise<boolean> => {
    if (requestError instanceof ApiError && requestError.status === 401) {
      await clearAuthToken();
      router.replace('/login');
      return true;
    }
    return false;
  }, []);

  const loadGeneratedOutfits = useCallback(
    async (activeOccasion: OutfitOccasion | null) => {
      if (requestedIds.length === 0) {
        setLoading(false);
        setError('Select at least one clothing item from your wardrobe to generate outfits.');
        return;
      }
      setLoading(true);
      setError('');
      setNotice('');
      try {
        const savedToken = await getAuthToken();
        if (!savedToken) {
          router.replace('/login');
          return;
        }
        setToken(savedToken);

        const [wardrobe, generated] = await Promise.all([
          getClothingItems(savedToken),
          generateOutfitsFromSelection(savedToken, {
            selected_item_ids: requestedIds,
            occasion: activeOccasion,
            max_results: 8,
            season,
          }),
        ]);
        setWardrobeItems(wardrobe);
        setMessage(generated.message);
        setMissingCategories(generated.missing_categories ?? []);
        setCards(
          uniqueOutfitsByItems(generated.outfits).map((outfit) => ({
            outfit,
            removedItemIds: [],
            lockedItemIds:
              outfit.selected_item_ids.length > 0
                ? outfit.selected_item_ids
                : requestedIds.filter((id) => outfit.item_ids.includes(id)),
            previousOutfit: null,
            instruction: '',
            editing: false,
            editFeedback: null,
            vote: null,
            saving: false,
            savedOutfitId: null,
          })),
        );
      } catch (loadError) {
        const redirected = await handleAuthError(loadError);
        if (!redirected) {
          setError(getApiErrorMessage(loadError));
        }
      } finally {
        setLoading(false);
      }
    },
    [handleAuthError, requestedIds, season],
  );

  useEffect(() => {
    void loadGeneratedOutfits(occasion);
  }, [loadGeneratedOutfits, occasion]);

  function updateCard(index: number, updater: (card: CardState) => CardState): void {
    setCards((current) =>
      current.map((card, cardIndex) => (cardIndex === index ? updater(card) : card)),
    );
  }

  function resolveOutfitItems(entry: GeneratedOutfitEntry): ClothingItem[] {
    if (entry.items && entry.items.length > 0) {
      return entry.items;
    }
    return entry.item_ids
      .map((id) => itemById.get(id))
      .filter((item): item is ClothingItem => Boolean(item));
  }

  function getVisibleItemIds(card: CardState): number[] {
    return removeItemIds(card.outfit.item_ids, card.removedItemIds);
  }

  function removeGeneratedItem(index: number, itemId: number): void {
    updateCard(index, (current) => ({
      ...current,
      removedItemIds: current.removedItemIds.includes(itemId)
        ? current.removedItemIds
        : [...current.removedItemIds, itemId],
      vote: null,
      savedOutfitId: null,
    }));
  }

  async function handleVote(index: number, action: 'like' | 'dislike'): Promise<void> {
    if (!token) return;
    const card = cards[index];
    const itemIds = card ? getVisibleItemIds(card) : [];
    if (!card || itemIds.length < 2) return;

    const previous = card.vote;
    const undo = previous === action;
    updateCard(index, (current) => ({ ...current, vote: undo ? null : action }));

    try {
      await sendOutfitFeedback(
        token,
        {
          item_ids: itemIds,
          template: card.outfit.template,
          style: card.outfit.style,
        },
        undo ? 'clear' : action,
        occasion,
      );
      if (action === 'dislike' && !undo) {
        setNotice('Feedback saved — Stylista will remember your preference.');
      }
    } catch (voteError) {
      updateCard(index, (current) => ({ ...current, vote: previous }));
      const redirected = await handleAuthError(voteError);
      if (!redirected) {
        setError(getApiErrorMessage(voteError));
      }
    }
  }

  async function handleSaveOutfit(index: number): Promise<void> {
    if (!token) return;
    const card = cards[index];
    const itemIds = card ? getVisibleItemIds(card) : [];
    if (!card || card.saving || itemIds.length === 0) return;

    updateCard(index, (current) => ({ ...current, saving: true }));
    setError('');
    setNotice('');
    try {
      const outfitName = `${occasion ? `${occasion} ` : ''}Outfit ${card.outfit.outfit_number}`.slice(
        0,
        100,
      );
      const saved = await createOutfit(token, {
        outfit_name: outfitName,
        occasions: [occasion ?? 'Casual'],
        description: card.outfit.reasons.slice(0, 2).join(' ').slice(0, 500),
        is_favorite: card.vote === 'like',
        item_ids: itemIds,
      });
      updateCard(index, (current) => ({
        ...current,
        saving: false,
        savedOutfitId: saved.OutfitId,
      }));
      setNotice(`Saved "${saved.OutfitName ?? outfitName}" to My Outfits.`);
    } catch (saveError) {
      updateCard(index, (current) => ({ ...current, saving: false }));
      const redirected = await handleAuthError(saveError);
      if (!redirected) {
        setError(getApiErrorMessage(saveError));
      }
    }
  }

  async function handleAIEdit(index: number, overrideText?: string): Promise<void> {
    if (!token) return;
    const card = cards[index];
    if (!card || card.editing) return;
    const currentItemIds = getVisibleItemIds(card);
    if (currentItemIds.length === 0) {
      updateCard(index, (current) => ({
        ...current,
        editFeedback: {
          type: 'info',
          message: 'Keep at least one piece in the suggestion before editing it.',
        },
      }));
      return;
    }

    const instruction = (overrideText ?? card.instruction).trim();
    if (instruction.length < 2) {
      updateCard(index, (current) => ({
        ...current,
        editFeedback: {
          type: 'info',
          message: "Tell Stylista what you'd like to add, remove, or change in this outfit.",
        },
      }));
      return;
    }

    updateCard(index, (current) => ({
      ...current,
      instruction,
      editing: true,
      editFeedback: null,
    }));

    try {
      const result = await editOutfitWithAI(token, {
        current_item_ids: currentItemIds,
        instruction,
        locked_item_ids: removeItemIds(card.lockedItemIds, card.removedItemIds),
        occasion,
        season,
      });

      if (result.modified && result.outfit) {
        const updatedOutfit: GeneratedOutfitEntry = {
          ...result.outfit,
          outfit_number: card.outfit.outfit_number,
        };
        const updatedLocked = card.lockedItemIds.filter((id) =>
          updatedOutfit.item_ids.includes(id),
        );
        updateCard(index, (current) => ({
          ...current,
          previousOutfit: current.outfit,
          outfit: updatedOutfit,
          removedItemIds: [],
          lockedItemIds: updatedLocked,
          instruction: '',
          editing: false,
          savedOutfitId: null,
          vote: null,
          editFeedback: {
            type: 'success',
            message: result.message,
          },
        }));
      } else {
        updateCard(index, (current) => ({
          ...current,
          editing: false,
          editFeedback: {
            type: result.status === 'needs_clarification' ? 'info' : 'error',
            message: result.message,
          },
        }));
      }
    } catch (editError) {
      const redirected = await handleAuthError(editError);
      if (redirected) return;
      updateCard(index, (current) => ({
        ...current,
        editing: false,
        editFeedback: {
          type: 'error',
          message: getApiErrorMessage(editError),
        },
      }));
    }
  }

  function handleUndoEdit(index: number): void {
    updateCard(index, (current) => {
      if (!current.previousOutfit) {
        return current;
      }
      return {
        ...current,
        outfit: current.previousOutfit,
        previousOutfit: null,
        savedOutfitId: null,
        editFeedback: {
          type: 'info',
          message: 'Restored the previous version of this outfit.',
        },
      };
    });
  }

  return (
    <SafeAreaView style={styles.safeArea}>
      <KeyboardAvoidingView
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
        style={styles.flex}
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

        <ScrollView
          contentContainerStyle={styles.content}
          keyboardShouldPersistTaps="handled"
        >
          <Text style={styles.title}>Complete Outfit Ideas</Text>
          <Text style={styles.subtitle}>
            — Fresh Fits, Styled for you.
          </Text>

          {selectedItems.length > 0 ? (
            <View style={styles.selectedStripCard}>
              <Text style={styles.stripLabel}>YOUR SELECTED PIECES</Text>
              <View style={styles.selectedChips}>
                {selectedItems.map((item) => (
                  <View key={item.ItemId} style={styles.selectedChip}>
                    <Text style={styles.selectedChipText}>
                      {item.ItemName || item.CategoryName}
                    </Text>
                  </View>
                ))}
              </View>
            </View>
          ) : null}

          <View style={styles.occasionSection}>
            <Text style={styles.stripLabel}>OCCASION · OPTIONAL</Text>
            <ScrollView
              horizontal
              showsHorizontalScrollIndicator={false}
              contentContainerStyle={styles.occasionChips}
            >
              <Pressable
                accessibilityRole="button"
                accessibilityState={{ selected: occasion === null }}
                onPress={() => setOccasion(null)}
                style={[styles.chip, occasion === null && styles.chipActive]}
              >
                <Text style={[styles.chipText, occasion === null && styles.chipTextActive]}>
                  Any
                </Text>
              </Pressable>
              {OCCASIONS.map((option) => (
                <Pressable
                  accessibilityRole="button"
                  accessibilityState={{ selected: occasion === option }}
                  key={option}
                  onPress={() => setOccasion(option)}
                  style={[styles.chip, occasion === option && styles.chipActive]}
                >
                  <Text style={[styles.chipText, occasion === option && styles.chipTextActive]}>
                    {option}
                  </Text>
                </Pressable>
              ))}
            </ScrollView>
          </View>

          {error ? <AuthMessage message={error} /> : null}
          {notice ? <AuthMessage message={notice} type="success" /> : null}

          {loading ? (
            <View style={styles.stateCard}>
              <ActivityIndicator color={palette.coffee} size="large" />
              <Text style={styles.stateTitle}>Styling complete outfits…</Text>
              <Text style={styles.stateHint}>
                Evaluating combinations from your wardrobe with the Stylista compatibility model.
              </Text>
            </View>
          ) : cards.length === 0 ? (
            <View style={styles.stateCard}>
              <Text style={styles.stateTitle}>
                {occasion === 'Funeral' && !error
                  ? 'No suitable clothing combinations available'
                  : 'More wardrobe pieces needed'}
              </Text>
              <Text style={styles.stateHint}>
                {message ||
                  'Your wardrobe does not currently have enough complementary pieces to form a complete outfit with your selection.'}
              </Text>
              {missingCategories.length > 0 ? (
                <View style={styles.missingRow}>
                  {missingCategories.map((cat) => (
                    <View key={cat} style={styles.missingBadge}>
                      <Text style={styles.missingBadgeText}>Missing: {cat}</Text>
                    </View>
                  ))}
                </View>
              ) : null}
              <View style={styles.emptyActions}>
                <Pressable
                  accessibilityRole="button"
                  onPress={() => router.back()}
                  style={styles.primaryButton}
                >
                  <Text style={styles.primaryButtonText}>BACK TO WARDROBE</Text>
                </Pressable>
                <Pressable
                  accessibilityRole="button"
                  accessibilityLabel="Adjust selected wardrobe items"
                  onPress={() =>
                    router.push({
                      pathname: '/outfit-builder',
                      params: { itemIds: requestedIds.join(',') },
                    })
                  }
                  style={styles.secondaryButton}
                >
                  <Text style={styles.secondaryButtonText}>ADJUST SELECTION</Text>
                </Pressable>
              </View>
            </View>
          ) : (
            <>
              {message ? (
                <View style={styles.infoBanner}>
                  <Text style={styles.infoBannerText}>{message}</Text>
                </View>
              ) : null}

              <ScrollView
                accessibilityLabel="Generated outfit alternatives"
                contentContainerStyle={styles.outfitCarouselContent}
                decelerationRate="fast"
                horizontal
                nestedScrollEnabled
                scrollEnabled={cards.length > 1}
                showsHorizontalScrollIndicator={false}
                snapToAlignment="start"
                snapToInterval={carouselCardWidth + OUTFIT_CAROUSEL_GAP}
                style={[
                  styles.outfitCarousel,
                  { width: carouselViewportWidth },
                ]}
              >
                {cards.map((card, index) => {
                  const { outfit } = card;
                  const visibleItemIds = getVisibleItemIds(card);
                  const visibleItemSet = new Set(visibleItemIds);
                  const outfitItems = resolveOutfitItems(outfit).filter((item) =>
                    visibleItemSet.has(item.ItemId),
                  );
                  const selectedSet = new Set(outfit.selected_item_ids);
                  const compatPercent = Math.round(outfit.compatibility_score * 100);
                  const matchIsCurrent = visibleItemIds.length === outfit.item_ids.length;
                  const compatibilityEstimatePercent =
                    outfitItems.length >= 2 && matchIsCurrent
                      ? Math.round(outfit.model_probability * 100)
                      : null;

                  return (
                    <View
                      key={`${outfit.outfit_number}-${outfit.item_ids.join('-')}`}
                      style={[
                        styles.outfitCard,
                        {
                          width:
                            cards.length === 1
                              ? carouselViewportWidth
                              : carouselCardWidth,
                        },
                      ]}
                    >
                      <View style={styles.cardHeader}>
                        <View style={styles.cardHeaderLeft}>
                          <Text style={styles.outfitNumber}>
                            Outfit {outfit.outfit_number}
                          </Text>
                          <Text style={styles.outfitMeta}>
                            {outfitItems.length}{' '}
                            {outfitItems.length === 1 ? 'piece' : 'pieces'}
                            {outfit.style ? ` · ${outfit.style}` : ''}
                          </Text>
                        </View>
                        {outfit.piece_count >= 2 && matchIsCurrent ? (
                          <View style={styles.scoreBadge}>
                            <Text style={styles.scorePercent}>{compatPercent}%</Text>
                            <Text style={styles.scoreLabel}>MATCH</Text>
                          </View>
                        ) : null}
                      </View>

                      {token && outfitItems.length > 0 ? (
                        <OutfitFlatLay
                          boardOnly
                          compact
                          items={outfitItems}
                          token={token}
                        />
                      ) : null}
                      {outfitItems.length === 0 ? (
                        <Text style={styles.emptyPiecesText}>
                          All pieces were removed from this suggestion.
                        </Text>
                      ) : null}

                      <View style={styles.piecesGrid}>
                        {outfitItems.map((item) => {
                          const isSelected = selectedSet.has(item.ItemId);
                          return (
                            <View key={item.ItemId} style={styles.pieceTile}>
                              <View style={styles.pieceImageWrap}>
                                {token ? (
                                  <AuthenticatedClothingImage
                                    item={item}
                                    preferCutout
                                    style={styles.pieceImage}
                                    token={token}
                                  />
                                ) : null}
                                <View
                                  style={[
                                    styles.sourceBadge,
                                    isSelected
                                      ? styles.sourceBadgeSelected
                                      : styles.sourceBadgeAdded,
                                  ]}
                                >
                                  <Text
                                    style={[
                                      styles.sourceBadgeText,
                                      isSelected && styles.sourceBadgeTextSelected,
                                    ]}
                                  >
                                    {isSelected ? 'Selected' : 'Added'}
                                  </Text>
                                </View>
                                <Pressable
                                  accessibilityLabel={`Remove ${item.ItemName || item.CategoryName} from Outfit ${outfit.outfit_number}`}
                                  accessibilityRole="button"
                                  disabled={card.editing || card.saving}
                                  hitSlop={8}
                                  onPress={() => removeGeneratedItem(index, item.ItemId)}
                                  style={styles.removePieceButton}
                                >
                                  <Text style={styles.removePieceText}>×</Text>
                                </Pressable>
                              </View>
                              <Text numberOfLines={2} style={styles.pieceName}>
                                {item.ItemName || item.CategoryName}
                              </Text>
                              <Text numberOfLines={1} style={styles.pieceSub}>
                                {item.CategoryName}
                                {item.Color ? ` · ${item.Color}` : ''}
                              </Text>
                            </View>
                          );
                        })}
                      </View>

                      {compatibilityEstimatePercent !== null ? (
                        <View style={styles.reasonsBox}>
                          <Text style={styles.modelNote}>
                            Compatibility estimate: {compatibilityEstimatePercent}%
                          </Text>
                        </View>
                      ) : null}

                      <View style={styles.actionsRow}>
                        <Pressable
                          accessibilityRole="button"
                          accessibilityState={{ selected: card.vote === 'like' }}
                          disabled={visibleItemIds.length < 2}
                          onPress={() => void handleVote(index, 'like')}
                          style={[
                            styles.actionChip,
                            card.vote === 'like' && styles.actionChipActive,
                          ]}
                        >
                          <Text
                            style={[
                              styles.actionChipText,
                              card.vote === 'like' && styles.actionChipTextActive,
                            ]}
                          >
                            {card.vote === 'like' ? '♥ Liked' : '♡ Like'}
                          </Text>
                        </Pressable>

                        <Pressable
                          accessibilityRole="button"
                          accessibilityState={{ selected: card.vote === 'dislike' }}
                          disabled={visibleItemIds.length < 2}
                          onPress={() => void handleVote(index, 'dislike')}
                          style={[
                            styles.actionChip,
                            card.vote === 'dislike' && styles.actionChipActive,
                          ]}
                        >
                          <Text
                            style={[
                              styles.actionChipText,
                              card.vote === 'dislike' && styles.actionChipTextActive,
                            ]}
                          >
                            {card.vote === 'dislike' ? '✕ Disliked' : 'Dislike'}
                          </Text>
                        </Pressable>

                        <Pressable
                          accessibilityRole="button"
                          disabled={
                            visibleItemIds.length === 0
                            || card.saving
                            || card.savedOutfitId !== null
                          }
                          onPress={() => void handleSaveOutfit(index)}
                          style={[
                            styles.saveChip,
                            card.savedOutfitId !== null && styles.saveChipDone,
                          ]}
                        >
                          {card.saving ? (
                            <ActivityIndicator color={palette.white} size="small" />
                          ) : (
                            <Text style={styles.saveChipText}>
                              {card.savedOutfitId !== null ? 'SAVED ✓' : 'SAVE OUTFIT'}
                            </Text>
                          )}
                        </Pressable>

                        <Pressable
                          accessibilityLabel="Edit these pieces in the outfit builder"
                          accessibilityRole="button"
                          disabled={visibleItemIds.length === 0}
                          onPress={() =>
                            router.push({
                              pathname: '/outfit-builder',
                              params: { itemIds: visibleItemIds.join(',') },
                            })
                          }
                          style={styles.actionChip}
                        >
                          <Text style={styles.actionChipText}>Edit pieces</Text>
                        </Pressable>
                      </View>

                      {/* Natural-Language AI Outfit Editing Area */}
                      <View style={styles.editorBox}>
                        <View style={styles.editorHeader}>
                          <Text style={styles.editorTitle}>Edit this outfit with Stylista</Text>
                          {card.previousOutfit ? (
                            <Pressable
                              accessibilityRole="button"
                              onPress={() => handleUndoEdit(index)}
                              style={styles.undoButton}
                            >
                              <Text style={styles.undoText}>UNDO</Text>
                            </Pressable>
                          ) : null}
                        </View>

                        <ScrollView
                          directionalLockEnabled
                          horizontal
                          nestedScrollEnabled
                          showsHorizontalScrollIndicator
                          contentContainerStyle={styles.quickPrompts}
                          style={styles.quickPromptScroll}
                        >
                          {QUICK_EDIT_PROMPTS.map((prompt) => (
                            <Pressable
                              accessibilityRole="button"
                              disabled={card.editing}
                              key={prompt}
                              onPress={() => void handleAIEdit(index, prompt)}
                              style={styles.quickPromptChip}
                            >
                              <Text style={styles.quickPromptText}>{prompt}</Text>
                            </Pressable>
                          ))}
                        </ScrollView>

                        <View style={styles.editorInputRow}>
                          <TextInput
                            accessibilityLabel={`Edit Outfit ${outfit.outfit_number} with Stylista`}
                            editable={!card.editing}
                            maxLength={500}
                            onChangeText={(value) =>
                              updateCard(index, (current) => ({
                                ...current,
                                instruction: value,
                              }))
                            }
                            onSubmitEditing={() => void handleAIEdit(index)}
                            placeholder="Tell Stylista how you'd like to change this outfit..."
                            placeholderTextColor={palette.muted}
                            returnKeyType="send"
                            style={styles.editorInput}
                            value={card.instruction}
                          />
                          <Pressable
                            accessibilityLabel="Send outfit edit instruction"
                            accessibilityRole="button"
                            disabled={card.editing || card.instruction.trim().length < 2}
                            onPress={() => void handleAIEdit(index)}
                            style={[
                              styles.sendButton,
                              (card.editing || card.instruction.trim().length < 2) &&
                                styles.disabledButton,
                            ]}
                          >
                            {card.editing ? (
                              <ActivityIndicator color={palette.white} size="small" />
                            ) : (
                              <Text style={styles.sendButtonText}>SEND</Text>
                            )}
                          </Pressable>
                        </View>

                        {card.editing ? (
                          <View style={styles.editingStatusRow}>
                            <ActivityIndicator color={palette.coffee} size="small" />
                            <Text style={styles.editingStatusText}>
                              Stylista is updating Outfit {outfit.outfit_number}…
                            </Text>
                          </View>
                        ) : null}

                        {card.editFeedback ? (
                          <View
                            accessibilityLiveRegion="polite"
                            style={[
                              styles.editFeedbackBox,
                              card.editFeedback.type === 'success' && styles.editFeedbackSuccess,
                              card.editFeedback.type === 'error' && styles.editFeedbackError,
                              card.editFeedback.type === 'info' && styles.editFeedbackInfo,
                            ]}
                          >
                            <Text
                              style={[
                                styles.editFeedbackText,
                                card.editFeedback.type === 'error' && styles.editFeedbackErrorText,
                              ]}
                            >
                              {card.editFeedback.message}
                            </Text>
                          </View>
                        ) : null}
                      </View>
                    </View>
                  );
                })}
              </ScrollView>
            </>
          )}
        </ScrollView>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    backgroundColor: palette.background,
    flex: 1,
  },
  flex: {
    flex: 1,
  },
  header: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingHorizontal: 20,
    paddingTop: 10,
    paddingBottom: 8,
  },
  backButton: {
    borderColor: palette.border,
    borderRadius: 9,
    borderWidth: 1,
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  backText: {
    color: palette.charcoal,
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 1,
  },
  logo: {
    color: palette.charcoal,
    fontSize: 22,
    fontWeight: '600',
    letterSpacing: -1,
  },
  content: {
    gap: 14,
    padding: 20,
    paddingBottom: 60,
  },
  eyebrow: {
    color: palette.coffee,
    fontSize: 10,
    letterSpacing: 2,
  },
  title: {
    color: palette.charcoal,
    fontSize: 30,
    fontWeight: '400',
    letterSpacing: -0.6,
  },
  subtitle: {
    color: '#75835F',
    fontSize: 17,
    lineHeight: 24,
  },
  selectedStripCard: {
    backgroundColor: palette.butter,
    borderRadius: 14,
    gap: 8,
    padding: 12,
  },
  stripLabel: {
    color: palette.muted,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 1.4,
  },
  selectedChips: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
  },
  selectedChip: {
    backgroundColor: palette.white,
    borderColor: palette.border,
    borderRadius: 999,
    borderWidth: 1,
    paddingHorizontal: 10,
    paddingVertical: 5,
  },
  selectedChipText: {
    color: palette.charcoal,
    fontSize: 12,
    fontWeight: '500',
  },
  occasionSection: {
    gap: 6,
  },
  occasionChips: {
    gap: 8,
    paddingVertical: 4,
  },
  chip: {
    backgroundColor: palette.white,
    borderColor: palette.border,
    borderRadius: 999,
    borderWidth: 1,
    paddingHorizontal: 13,
    paddingVertical: 7,
  },
  chipActive: {
    backgroundColor: palette.charcoal,
    borderColor: palette.charcoal,
  },
  chipText: {
    color: palette.charcoal,
    fontSize: 13,
  },
  chipTextActive: {
    color: palette.white,
  },
  stateCard: {
    alignItems: 'center',
    backgroundColor: palette.softSurface,
    borderRadius: 18,
    gap: 12,
    padding: 26,
  },
  stateTitle: {
    color: palette.charcoal,
    fontSize: 18,
    fontWeight: '600',
    textAlign: 'center',
  },
  stateHint: {
    color: palette.muted,
    fontSize: 13,
    lineHeight: 19,
    textAlign: 'center',
  },
  missingRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
    justifyContent: 'center',
  },
  missingBadge: {
    backgroundColor: palette.white,
    borderColor: palette.coffee,
    borderRadius: 999,
    borderWidth: 1,
    paddingHorizontal: 10,
    paddingVertical: 4,
  },
  missingBadgeText: {
    color: palette.coffee,
    fontSize: 11,
    fontWeight: '600',
  },
  emptyActions: {
    gap: 8,
    marginTop: 4,
    width: '100%',
  },
  primaryButton: {
    alignItems: 'center',
    backgroundColor: palette.charcoal,
    borderRadius: 10,
    justifyContent: 'center',
    minHeight: 46,
    paddingHorizontal: 16,
  },
  primaryButtonText: {
    color: palette.white,
    fontSize: 11,
    fontWeight: '600',
    letterSpacing: 1.1,
  },
  secondaryButton: {
    alignItems: 'center',
    borderColor: palette.charcoal,
    borderRadius: 10,
    borderWidth: 1,
    justifyContent: 'center',
    minHeight: 44,
    paddingHorizontal: 16,
  },
  secondaryButtonText: {
    color: palette.charcoal,
    fontSize: 11,
    fontWeight: '600',
    letterSpacing: 1.1,
  },
  infoBanner: {
    backgroundColor: palette.butter,
    borderColor: palette.border,
    borderRadius: 12,
    borderWidth: 1,
    paddingHorizontal: 14,
    paddingVertical: 10,
  },
  infoBannerText: {
    color: palette.charcoal,
    fontSize: 13,
    lineHeight: 18,
  },
  outfitCarousel: {
    alignSelf: 'center',
    flexGrow: 0,
  },
  outfitCarouselContent: {
    gap: OUTFIT_CAROUSEL_GAP,
    paddingRight: OUTFIT_CAROUSEL_PEEK * 2,
  },
  outfitCard: {
    backgroundColor: palette.white,
    borderColor: palette.border,
    borderRadius: 20,
    borderWidth: 1,
    gap: 12,
    padding: 16,
  },
  cardHeader: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  cardHeaderLeft: {
    gap: 2,
  },
  outfitNumber: {
    color: palette.charcoal,
    fontSize: 20,
    fontWeight: '600',
  },
  outfitMeta: {
    color: palette.muted,
    fontSize: 12,
    textTransform: 'capitalize',
  },
  scoreBadge: {
    alignItems: 'center',
    backgroundColor: palette.background,
    borderColor: palette.coffee,
    borderRadius: 12,
    borderWidth: 1,
    paddingHorizontal: 12,
    paddingVertical: 6,
  },
  scorePercent: {
    color: palette.coffee,
    fontSize: 16,
    fontWeight: '700',
  },
  scoreLabel: {
    color: palette.muted,
    fontSize: 8,
    fontWeight: '600',
    letterSpacing: 1,
  },
  piecesGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
  },
  pieceTile: {
    gap: 4,
    width: 96,
  },
  pieceImageWrap: {
    backgroundColor: palette.background,
    borderColor: palette.border,
    borderRadius: 12,
    borderWidth: 1,
    height: 110,
    overflow: 'hidden',
    position: 'relative',
    width: 96,
  },
  pieceImage: {
    height: '100%',
    width: '100%',
  },
  removePieceButton: {
    alignItems: 'center',
    backgroundColor: palette.white,
    borderColor: palette.border,
    borderRadius: 14,
    borderWidth: 1,
    elevation: 5,
    height: 28,
    justifyContent: 'center',
    position: 'absolute',
    right: 4,
    top: 4,
    width: 28,
    zIndex: 5,
  },
  removePieceText: {
    color: palette.coffee,
    fontSize: 20,
    fontWeight: '700',
    lineHeight: 22,
  },
  emptyPiecesText: {
    color: palette.muted,
    fontSize: 13,
    paddingVertical: 8,
  },
  sourceBadge: {
    borderRadius: 6,
    bottom: 4,
    left: 4,
    paddingHorizontal: 5,
    paddingVertical: 2,
    position: 'absolute',
  },
  sourceBadgeSelected: {
    backgroundColor: palette.charcoal,
  },
  sourceBadgeAdded: {
    backgroundColor: 'rgba(255, 254, 247, 0.92)',
  },
  sourceBadgeText: {
    color: palette.charcoal,
    fontSize: 9,
    fontWeight: '600',
  },
  sourceBadgeTextSelected: {
    color: palette.white,
  },
  pieceName: {
    color: palette.charcoal,
    fontSize: 12,
    fontWeight: '600',
  },
  pieceSub: {
    color: palette.muted,
    fontSize: 10,
  },
  reasonsBox: {
    backgroundColor: palette.background,
    borderRadius: 12,
    gap: 4,
    padding: 10,
  },
  reasonText: {
    color: palette.charcoal,
    fontSize: 12,
    lineHeight: 17,
  },
  modelNote: {
    color: palette.muted,
    fontSize: 11,
    marginTop: 2,
  },
  actionsRow: {
    alignItems: 'center',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  actionChip: {
    backgroundColor: palette.background,
    borderColor: palette.border,
    borderRadius: 999,
    borderWidth: 1,
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  actionChipActive: {
    backgroundColor: palette.charcoal,
    borderColor: palette.charcoal,
  },
  actionChipText: {
    color: palette.charcoal,
    fontSize: 12,
    fontWeight: '600',
  },
  actionChipTextActive: {
    color: palette.white,
  },
  saveChip: {
    alignItems: 'center',
    backgroundColor: palette.coffee,
    borderRadius: 999,
    justifyContent: 'center',
    minHeight: 34,
    paddingHorizontal: 14,
    paddingVertical: 8,
  },
  saveChipDone: {
    backgroundColor: palette.charcoal,
  },
  saveChipText: {
    color: palette.white,
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.7,
  },
  editorBox: {
    backgroundColor: palette.background,
    borderColor: palette.border,
    borderRadius: 14,
    borderWidth: 1,
    gap: 8,
    marginTop: 4,
    padding: 12,
  },
  editorHeader: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  editorTitle: {
    color: palette.charcoal,
    fontSize: 13,
    fontWeight: '700',
  },
  undoButton: {
    borderColor: palette.border,
    borderRadius: 8,
    borderWidth: 1,
    paddingHorizontal: 8,
    paddingVertical: 4,
  },
  undoText: {
    color: palette.coffee,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.8,
  },
  quickPromptScroll: {
    flexGrow: 0,
    width: '100%',
  },
  quickPrompts: {
    gap: 6,
  },
  quickPromptChip: {
    backgroundColor: palette.white,
    borderColor: palette.border,
    borderRadius: 999,
    borderWidth: 1,
    paddingHorizontal: 10,
    paddingVertical: 5,
  },
  quickPromptText: {
    color: palette.muted,
    fontSize: 11,
  },
  editorInputRow: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 8,
  },
  editorInput: {
    backgroundColor: palette.white,
    borderColor: palette.border,
    borderRadius: 12,
    borderWidth: 1,
    color: palette.charcoal,
    flex: 1,
    fontSize: 13,
    minHeight: 44,
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  sendButton: {
    alignItems: 'center',
    backgroundColor: palette.charcoal,
    borderRadius: 12,
    height: 44,
    justifyContent: 'center',
    minWidth: 66,
    paddingHorizontal: 14,
  },
  sendButtonText: {
    color: palette.white,
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.8,
  },
  disabledButton: {
    opacity: 0.45,
  },
  editingStatusRow: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 8,
  },
  editingStatusText: {
    color: palette.muted,
    fontSize: 12,
  },
  editFeedbackBox: {
    borderRadius: 10,
    paddingHorizontal: 10,
    paddingVertical: 8,
  },
  editFeedbackSuccess: {
    backgroundColor: palette.successBackground,
  },
  editFeedbackInfo: {
    backgroundColor: palette.butter,
  },
  editFeedbackError: {
    backgroundColor: palette.errorBackground,
  },
  editFeedbackText: {
    color: palette.charcoal,
    fontSize: 12,
    lineHeight: 17,
  },
  editFeedbackErrorText: {
    color: palette.error,
  },
});
