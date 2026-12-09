import * as ImagePicker from 'expo-image-picker';
import { router, useFocusEffect } from 'expo-router';
import { useCallback, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Image,
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { AppNavigationDrawer } from '@/components/app-navigation-drawer';
import { AuthMessage, authPalette as palette } from '@/components/auth-ui';
import { AuthenticatedClothingImage } from '@/components/authenticated-clothing-image';
import { OutfitFlatLay } from '@/components/outfit-flat-lay';
import { removeItemIds, uniqueOutfitsByItems } from '@/lib/recommendation-results';
import { slotFor } from '@/lib/outfit-body-layout';
import {
  inspirationRoleForItem,
  replaceInspirationSelection,
} from '@/lib/inspiration-selection';
import { updateSuggestionVote, type SuggestionVote } from '@/lib/suggestion-feedback';
import {
  ApiError,
  ClothingItem,
  InspirationResult,
  OutfitOccasion,
  OutfitRecommendation,
  createOutfit,
  getApiErrorMessage,
  getClothingItems,
  getOutfitFeedback,
  getRecommendations,
  getTasteSummary,
  matchInspiration,
  resetOutfitFeedback,
  sendOutfitFeedback,
  type TasteSummary,
} from '@/lib/api';
import {
  clearAuthToken,
  getAuthToken,
  getCustomOccasions,
  saveCustomOccasions,
} from '@/lib/auth-storage';

const BUILT_IN_OCCASIONS: OutfitOccasion[] = [
  'Casual',
  'University',
  'Office',
  'Formal',
  'Party',
  'Wedding',
  'Funeral',
  'Festive',
  'Travel',
];
const MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024;

function comboKey(ids: number[]): string {
  return [...ids].sort((a, b) => a - b).join(',');
}

function occasionVoteKey(occasion: string | null, ids: number[]): string {
  const occasionKey = (occasion ?? '').trim().toLowerCase().replace(/\s+/g, ' ');
  return `${occasionKey}:${comboKey(ids)}`;
}

function suggestionKey(occasion: string | null, ids: number[]): string {
  const occasionKey = (occasion ?? '').trim().toLowerCase() || 'any';
  return `${occasionKey}:${comboKey(ids)}`;
}

export default function SuggestionsScreen() {
  const [token, setToken] = useState<string | null>(null);
  const [items, setItems] = useState<ClothingItem[]>([]);
  const [occasion, setOccasion] = useState<string | null>(null);
  const [customOccasions, setCustomOccasions] = useState<string[]>([]);
  const [addingOccasion, setAddingOccasion] = useState(false);
  const [newOccasion, setNewOccasion] = useState('');
  const [inspirationUri, setInspirationUri] = useState<string | null>(null);
  // Mix & match: tap any pieces on this screen to build your own look.
  const [mix, setMix] = useState<number[]>([]);
  const [mixOpen, setMixOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<OutfitRecommendation[] | null>(null);
  const [message, setMessage] = useState('');
  const [note, setNote] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [taste, setTaste] = useState<TasteSummary | null>(null);
  const refreshTaste = useCallback((saved: string) => {
    getTasteSummary(saved).then(setTaste).catch(() => undefined);
  }, []);
  const [votes, setVotes] = useState<Record<string, SuggestionVote>>({});
  const [removedSuggestionItems, setRemovedSuggestionItems] = useState<
    Record<string, number[]>
  >({});
  const [removedInspirationMatches, setRemovedInspirationMatches] = useState<
    Record<string, number[]>
  >({});
  const [savingKey, setSavingKey] = useState('');
  const [inspiration, setInspiration] = useState<InspirationResult | null>(null);
  const [activeInspirationIds, setActiveInspirationIds] = useState<number[]>([]);
  const [matching, setMatching] = useState(false);
  const suggestionRequestId = useRef(0);
  const shownByOccasion = useRef(
    new Map<string, { item_ids: number[]; style: string }[]>()
  );

  const itemById = useMemo(
    () => new Map(items.map((item) => [item.ItemId, item])),
    [items]
  );

  const handleAuthError = useCallback(async (requestError: unknown) => {
    if (requestError instanceof ApiError && requestError.status === 401) {
      await clearAuthToken();
      router.replace('/login');
      return true;
    }
    setError(getApiErrorMessage(requestError));
    return false;
  }, []);

  useFocusEffect(
    useCallback(() => {
      let active = true;
      void (async () => {
        try {
          const saved = await getAuthToken();
          if (!saved) {
            router.replace('/login');
            return;
          }
          const wardrobe = await getClothingItems(saved);
          const custom = await getCustomOccasions();
          const savedFeedback = await getOutfitFeedback(saved);
          refreshTaste(saved);
          if (active) {
            setToken(saved);
            setItems(wardrobe);
            setCustomOccasions(custom);
            setVotes(Object.fromEntries(savedFeedback.feedback.map((entry) => [
              entry.action === 'not_for_occasion'
                ? occasionVoteKey(entry.occasion, entry.item_ids)
                : comboKey(entry.item_ids),
              entry.action,
            ])));
          }
        } catch (loadError) {
          await handleAuthError(loadError);
        }
      })();
      return () => {
        active = false;
      };
    }, [handleAuthError, refreshTaste])
  );

  async function loadSuggestions(activeOccasion = occasion): Promise<void> {
    if (!token) return;
    const requestId = ++suggestionRequestId.current;
    const historyKey = `${token}:${(activeOccasion ?? '').trim().toLowerCase() || 'any'}`;
    const recentlyShown = shownByOccasion.current.get(historyKey) ?? [];
    setLoading(true);
    setError('');
    setNotice('');
    setResults(null);
    setRemovedSuggestionItems({});
    try {
      const result = await getRecommendations(token, {
        occasion: activeOccasion,
        max_results: 20,
        recently_shown: recentlyShown,
        variation_seed: requestId,
      });
      if (requestId === suggestionRequestId.current) {
        const history = new Map(
          recentlyShown.map((entry) => [comboKey(entry.item_ids), entry])
        );
        for (const entry of result.recommendations) {
          history.set(comboKey(entry.item_ids), {
            item_ids: [...entry.item_ids],
            style: entry.style,
          });
        }
        shownByOccasion.current.set(
          historyKey,
          [...history.values()].slice(-1000)
        );
        setResults(uniqueOutfitsByItems(result.recommendations));
        setMessage(result.message);
        setNote(result.note);
        if (result.skipped_item_ids.length > 0) {
          setNotice(
            `${result.skipped_item_ids.length} item(s) without a photo were skipped.`
          );
        }
      }
    } catch (requestError) {
      if (requestId === suggestionRequestId.current) {
        await handleAuthError(requestError);
      }
    } finally {
      if (requestId === suggestionRequestId.current) {
        setLoading(false);
      }
    }
  }

  function selectOccasion(value: string | null): void {
    setOccasion(value);
    setResults(null);
    void loadSuggestions(value);
  }

  async function vote(
    entry: OutfitRecommendation,
    action: Exclude<SuggestionVote, null>,
  ): Promise<void> {
    if (!token) return;
    const key = action === 'not_for_occasion'
      ? occasionVoteKey(occasion, entry.item_ids)
      : comboKey(entry.item_ids);
    const previous = votes[key] ?? null;
    try {
      const { undo } = await updateSuggestionVote(
        previous,
        action,
        (isUndo) => sendOutfitFeedback(
          token,
          entry,
          action === 'not_for_occasion'
            ? isUndo ? 'good_for_occasion' : 'not_for_occasion'
            : isUndo ? 'clear' : action,
          occasion,
        ),
        (voteValue) =>
          setVotes((current) => ({ ...current, [key]: voteValue })),
      );
      refreshTaste(token);
      if (action === 'not_for_occasion') {
        setNotice(
          undo
            ? `Updated your occasion feedback for ${occasion}.`
            : `Thanks — this look will be excluded from future ${occasion} suggestions.`
        );
      } else if (undo) {
        setNotice('Your feedback was cleared.');
      } else if (action === 'like') {
        setNotice('Thanks — your Like was saved. Suggestions stay in place until you refresh.');
      } else {
        setNotice('Got it — your Dislike was saved. Suggestions stay in place until you refresh.');
      }
    } catch (requestError) {
      await handleAuthError(requestError);
    }
  }

  async function removeSuggestionItem(
    entry: OutfitRecommendation,
    itemId: number,
  ): Promise<void> {
    if (!token) return;
    const key = suggestionKey(occasion, entry.item_ids);
    setRemovedSuggestionItems((current) => ({
      ...current,
      [key]: [...new Set([...(current[key] ?? []), itemId])],
    }));
    try {
      await sendOutfitFeedback(token, entry, 'remove_item', occasion, itemId);
      setNotice('Removed this piece from the look. Stylista will learn from your preference.');
    } catch (requestError) {
      setRemovedSuggestionItems((current) => {
        const remaining = (current[key] ?? []).filter((id) => id !== itemId);
        if (remaining.length === 0) {
          const next = { ...current };
          delete next[key];
          return next;
        }
        return { ...current, [key]: remaining };
      });
      await handleAuthError(requestError);
    }
  }

  async function addOccasion(): Promise<void> {
    const name = newOccasion.trim().replace(/\s+/g, ' ').slice(0, 40);
    if (!name) {
      setAddingOccasion(false);
      return;
    }
    const all = [...BUILT_IN_OCCASIONS, ...customOccasions];
    if (!all.some((o) => o.toLowerCase() === name.toLowerCase())) {
      const next = [...customOccasions, name];
      setCustomOccasions(next);
      await saveCustomOccasions(next).catch(() => undefined);
    }
    setOccasion(name);
    void loadSuggestions(name);
    setNewOccasion('');
    setAddingOccasion(false);
  }

  async function removeOccasion(name: string): Promise<void> {
    const next = customOccasions.filter((o) => o !== name);
    setCustomOccasions(next);
    if (occasion === name) {
      setOccasion(null);
      void loadSuggestions(null);
    }
    await saveCustomOccasions(next).catch(() => undefined);
  }

  async function saveOutfit(ids: number[], name: string): Promise<void> {
    if (!token) return;
    const key = comboKey(ids);
    setSavingKey(key);
    try {
      await createOutfit(token, {
        outfit_name: name,
        occasions: [
          (BUILT_IN_OCCASIONS as string[]).includes(occasion ?? '')
            ? (occasion as OutfitOccasion)
            : 'Other',
        ],
        description:
          occasion && !(BUILT_IN_OCCASIONS as string[]).includes(occasion)
            ? `For ${occasion}`
            : '',
        is_favorite: false,
        item_ids: ids,
      });
      setNotice('Saved to My Outfits.');
    } catch (requestError) {
      await handleAuthError(requestError);
    } finally {
      setSavingKey('');
    }
  }

  async function pickInspiration(): Promise<void> {
    if (!token) return;
    setError('');
    try {
      const picked = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ['images'],
        quality: 0.8,
      });
      if (picked.canceled) return;
      const asset = picked.assets[0];
      if (asset.fileSize && asset.fileSize > MAX_IMAGE_SIZE_BYTES) {
        setError('Choose an image that is 5 MB or smaller.');
        return;
      }
      setMatching(true);
      setInspirationUri(asset.uri);
      const result = await matchInspiration(token, {
        uri: asset.uri,
        fileName: asset.fileName ?? null,
        mimeType: asset.mimeType ?? null,
      });
      setInspiration(result);
      setActiveInspirationIds(result.suggested_outfit_item_ids);
      setRemovedInspirationMatches({});
    } catch (requestError) {
      await handleAuthError(requestError);
    } finally {
      setMatching(false);
    }
  }

  async function resetFeedback(): Promise<void> {
    if (!token) return;
    try {
      await resetOutfitFeedback(token);
      setVotes({});
      setRemovedSuggestionItems({});
      setRemovedInspirationMatches({});
      setNotice('Your likes and dislikes were cleared.');
    } catch (requestError) {
      await handleAuthError(requestError);
    }
  }

  function toggleMix(id: number): void {
    const item = itemById.get(id);
    if (!item) return;
    setMix((current) => {
      if (current.includes(id)) {
        return current.filter((other) => other !== id);
      }
      // One piece per body area: a new top replaces the previous top, etc.
      const area = (slot: string) =>
        slot === 'longTop' || slot === 'body' ? 'top' : slot === 'longBottom' ? 'bottom' : slot;
      const slot = area(slotFor(item));
      const kept = current.filter((other) => {
        const otherItem = itemById.get(other);
        return !otherItem || area(slotFor(otherItem)) !== slot;
      });
      return [...kept, id];
    });
  }

  function selectInspirationItem(id: number, replaceFinishing = false): void {
    setActiveInspirationIds((current) => {
      const base = replaceFinishing
        ? current.filter((itemId) => {
          const item = itemById.get(itemId);
          if (!item) return true;
          return ['tops', 'bottoms', 'all-body'].includes(
            inspirationRoleForItem(item),
          );
        })
        : current;
      return replaceInspirationSelection(base, id, items);
    });
  }

  function removeInspirationItem(id: number): void {
    setActiveInspirationIds((current) => removeItemIds(current, [id]));
  }

  function renderPieces(
    ids: number[],
    onRemove?: (itemId: number) => void,
    onSelect?: (itemId: number) => void,
  ) {
    return (
      <View style={styles.pieces}>
        {ids.map((id) => {
          const item = itemById.get(id);
          const selected = mix.includes(id);
          return (
            <View key={id} style={styles.piece}>
              <Pressable
                accessibilityHint={onSelect
                  ? 'Replaces this role on the inspiration board'
                  : 'Adds this piece to your own mix'}
                accessibilityRole="button"
                accessibilityState={{
                  selected: onSelect ? activeInspirationIds.includes(id) : selected,
                }}
                onPress={() => onSelect ? onSelect(id) : toggleMix(id)}
              >
                <View style={[
                  styles.pieceFrame,
                  (onSelect ? activeInspirationIds.includes(id) : selected)
                    && styles.pieceSelected,
                ]}>
                  {item && token ? (
                    <AuthenticatedClothingImage item={item} token={token} preferCutout style={styles.pieceImage} />
                  ) : (
                    <View style={styles.pieceImage} />
                  )}
                  {selected ? (
                    <View style={styles.check}>
                      <Text style={styles.checkText}>✓</Text>
                    </View>
                  ) : null}
                </View>
              </Pressable>
              {onRemove ? (
                <Pressable
                  accessibilityLabel={`Remove ${item ? item.ItemName || item.CategoryName : `item ${id}`} from this suggestion`}
                  accessibilityRole="button"
                  hitSlop={8}
                  onPress={() => onRemove(id)}
                  style={styles.removePiece}
                >
                  <Text style={styles.removePieceText}>×</Text>
                </Pressable>
              ) : null}
              <Text numberOfLines={2} style={styles.pieceLabel}>
                {item ? item.ItemName || item.CategoryName : `Item ${id}`}
              </Text>
            </View>
          );
        })}
      </View>
    );
  }

  const mixItems = mix
    .map((id) => itemById.get(id))
    .filter((item): item is ClothingItem => Boolean(item));
  const activeInspirationItems = activeInspirationIds
    .map((id) => itemById.get(id))
    .filter((item): item is ClothingItem => Boolean(item));
  const activeInspirationRoles = new Set(
    activeInspirationItems.map(inspirationRoleForItem),
  );
  const inspirationBoardKey = activeInspirationIds.slice().sort((a, b) => a - b).join(',');

  return (
    <SafeAreaView style={styles.safeArea}>
      <View style={styles.header}>
        <AppNavigationDrawer />
        <Text style={styles.title}>Suggestions</Text>
      </View>
      <ScrollView contentContainerStyle={styles.content}>
        <Text style={styles.hint}>
          Tip: tap any pieces below (e.g. a shirt and trousers) to see them styled together.
        </Text>
        <Text style={styles.sectionTitle}>What’s the occasion?</Text>
        <View style={styles.chips}>
          <Chip label="Any" active={occasion === null} onPress={() => selectOccasion(null)} />
          {BUILT_IN_OCCASIONS.map((value) => (
            <Chip
              key={value}
              label={value}
              active={occasion === value}
              onPress={() => selectOccasion(value)}
            />
          ))}
          {customOccasions.map((value) => (
            <Pressable
              accessibilityHint="Long-press to remove this occasion"
              accessibilityRole="button"
              key={value}
              onLongPress={() => void removeOccasion(value)}
              onPress={() => selectOccasion(value)}
              style={[styles.chip, occasion === value && styles.chipActive]}
            >
              <Text style={[styles.chipText, occasion === value && styles.chipTextActive]}>
                {value}
              </Text>
            </Pressable>
          ))}
          {addingOccasion ? (
            <View style={styles.addRow}>
              <TextInput
                autoFocus
                maxLength={40}
                onChangeText={setNewOccasion}
                onSubmitEditing={() => void addOccasion()}
                placeholder="e.g. Mehndi, Gym, Brunch"
                placeholderTextColor={palette.muted}
                returnKeyType="done"
                style={styles.addInput}
                value={newOccasion}
              />
              <Chip label="Add" active onPress={() => void addOccasion()} />
            </View>
          ) : (
            <Chip label="+ Add occasion" active={false} onPress={() => setAddingOccasion(true)} />
          )}
        </View>
        {customOccasions.length > 0 ? (
          <Text style={styles.hint}>Long-press one of your own occasions to remove it.</Text>
        ) : null}

        <Pressable
          accessibilityRole="button"
          disabled={loading || !token}
          onPress={() => void loadSuggestions()}
          style={({ pressed }) => [styles.primary, pressed && styles.pressed]}
        >
          {loading ? <ActivityIndicator color={palette.white} /> : (
            <Text style={styles.primaryText}>Suggest outfits from my wardrobe</Text>
          )}
        </Pressable>
        {loading ? (
          <Text style={styles.hint}>The first run analyses each photo once — this can take a minute.</Text>
        ) : null}

        {taste ? (
          <Text style={styles.hint}>
            {taste.signals > 0
              ? [
                `Your taste profile: learned from ${taste.signals} reaction${taste.signals === 1 ? '' : 's'}`
                  + (taste.learning_progress < 1 ? ' (still learning)' : ''),
                taste.likes.length ? `You lean towards ${taste.likes.join(', ')}` : '',
                taste.dislikes.length ? `less keen on ${taste.dislikes.join(', ')}` : '',
              ].filter(Boolean).join(' · ')
              : 'Like, dislike or save suggestions and Stylista will learn your personal taste.'}
          </Text>
        ) : null}
        <AuthMessage message={error} />
        <AuthMessage message={notice} type="success" />
        {message ? <Text style={styles.message}>{message}</Text> : null}

        {results?.map((entry, index) => {
          const key = comboKey(entry.item_ids);
          const occasionKey = occasionVoteKey(occasion, entry.item_ids);
          const removalKey = suggestionKey(occasion, entry.item_ids);
          const current = votes[key] ?? null;
          const occasionVote = votes[occasionKey] ?? null;
          const hiddenItems = new Set(removedSuggestionItems[removalKey] ?? []);
          const visibleItemIds = removeItemIds(entry.item_ids, [...hiddenItems]);
          return (
            <View key={key} style={styles.card}>
              <Text style={styles.cardTitle}>
                Look {index + 1} · {visibleItemIds.length} pieces
              </Text>
              {entry.template ? (
                <Text style={styles.estimate}>{entry.template}</Text>
              ) : null}
              {renderPieces(
                visibleItemIds,
                (itemId) => void removeSuggestionItem(entry, itemId),
              )}
              {entry.reasons.map((reason) => (
                <Text key={reason} style={styles.reason}>• {reason}</Text>
              ))}
              <Text style={styles.estimate}>
                Model estimate {entry.model_probability.toFixed(2)} (not a style percentage)
              </Text>
              <View style={styles.actions}>
                <Chip label={current === 'like' ? '♥ Liked' : '♡ Like'} active={current === 'like'} onPress={() => void vote(entry, 'like')} />
                <Chip label={current === 'dislike' ? '✕ Disliked' : 'Dislike'} active={current === 'dislike'} onPress={() => void vote(entry, 'dislike')} />
                {occasion ? (
                  <Chip
                    label={`Not for ${occasion}`}
                    active={occasionVote === 'not_for_occasion'}
                    onPress={() => void vote(entry, 'not_for_occasion')}
                  />
                ) : null}
                <Chip
                  label={savingKey === key ? 'Saving…' : 'Save outfit'}
                  active={false}
                  onPress={() => void saveOutfit(entry.item_ids, `${occasion ?? 'Suggested'} look ${index + 1}`)}
                />
              </View>
            </View>
          );
        })}
        {results && results.length > 0 && note ? <Text style={styles.hint}>{note}</Text> : null}

        <View style={styles.divider} />
        <Text style={styles.sectionTitle}>Match an inspiration photo</Text>
        <Text style={styles.hint}>
          Pick a photo of a look you like. We’ll find the most similar pieces you already own.
        </Text>
        <Pressable
          accessibilityRole="button"
          disabled={matching || !token}
          onPress={() => void pickInspiration()}
          style={({ pressed }) => [styles.secondary, pressed && styles.pressed]}
        >
          {matching ? <ActivityIndicator color={palette.charcoal} /> : (
            <Text style={styles.secondaryText}>Choose inspiration photo</Text>
          )}
        </Pressable>

        {inspiration ? (
          <View style={styles.card}>
            {inspiration.message ? <Text style={styles.message}>{inspiration.message}</Text> : null}
            {inspirationUri ? (
              <View style={styles.inspirationRow}>
                <View style={styles.inspirationColumn}>
                  <Text style={styles.groupTitle}>Your inspiration</Text>
                  <View style={styles.inspirationFrame}>
                    <Image
                      accessibilityLabel="Your inspiration photo"
                      resizeMode="contain"
                      source={{ uri: inspirationUri }}
                      style={styles.inspirationImage}
                    />
                  </View>
                </View>
                <Text style={styles.arrow}>→</Text>
                <View style={styles.inspirationColumn}>
                  <Text style={styles.groupTitle}>From your wardrobe</Text>
                  {activeInspirationItems.length > 0 && token ? (
                    <View style={styles.inspirationFrame}>
                      <OutfitFlatLay
                        compact
                        key={inspirationBoardKey}
                        items={activeInspirationItems}
                        previewFrame
                        token={token}
                      />
                    </View>
                  ) : (
                    <Text style={styles.hint}>No complete look found yet.</Text>
                  )}
                </View>
              </View>
            ) : null}
            {activeInspirationIds.length > 0 ? (
              <>
                <Text style={styles.cardTitle}>Inspired outfit · tap an option below to swap</Text>
                {renderPieces(activeInspirationIds, removeInspirationItem)}
                <View style={styles.actions}>
                  <Chip
                    label="Save outfit"
                    active={false}
                    onPress={() => void saveOutfit(activeInspirationIds, 'Inspired look')}
                  />
                </View>
              </>
            ) : null}
            {inspiration.groups.map((group) => {
              const isFinishingGroup = group.category === 'finishing';
              const hiddenMatchIds = removedInspirationMatches[group.category] ?? [];
              const matches = group.matches.filter((match) => {
                const item = itemById.get(match.item_id);
                return Boolean(
                  item
                  && !hiddenMatchIds.includes(match.item_id)
                  && (isFinishingGroup
                    || activeInspirationRoles.has(inspirationRoleForItem(item))),
                );
              });
              if (!matches.length) return null;
              return (
                <View key={group.category} style={styles.group}>
                  <Text style={styles.groupTitle}>
                    {group.category} · {group.has_close_match ? 'close match' : 'alternatives'}
                  </Text>
                  {renderPieces(
                    matches.map((match) => match.item_id),
                    (itemId) => setRemovedInspirationMatches((current) => ({
                      ...current,
                      [group.category]: [...new Set([...(current[group.category] ?? []), itemId])],
                    })),
                    (itemId) => selectInspirationItem(itemId, isFinishingGroup),
                  )}
                </View>
              );
            })}
            <Text style={styles.hint}>{inspiration.note}</Text>
          </View>
        ) : null}

        <Pressable onPress={() => void resetFeedback()} style={styles.resetLink}>
          <Text style={styles.resetText}>Reset my likes & dislikes</Text>
        </Pressable>
      </ScrollView>

      {mixItems.length > 0 ? (
        <View style={styles.mixBar}>
          <Text numberOfLines={1} style={styles.mixBarText}>
            {mixItems.length} selected · {mixItems.map((i) => i.ItemName || i.CategoryName).join(' + ')}
          </Text>
          <Pressable accessibilityRole="button" onPress={() => setMix([])} style={styles.mixClear}>
            <Text style={styles.mixClearText}>Clear</Text>
          </Pressable>
          <Pressable accessibilityRole="button" onPress={() => setMixOpen(true)} style={styles.mixSee}>
            <Text style={styles.mixSeeText}>See look</Text>
          </Pressable>
        </View>
      ) : null}

      <Modal
        animationType="slide"
        onRequestClose={() => setMixOpen(false)}
        presentationStyle="pageSheet"
        visible={mixOpen}
      >
        <SafeAreaView style={styles.safeArea}>
          <ScrollView contentContainerStyle={styles.content}>
            <View style={styles.modalHeader}>
              <Text style={styles.title}>Your mix</Text>
              <Pressable accessibilityRole="button" onPress={() => setMixOpen(false)}>
                <Text style={styles.mixClearText}>Close</Text>
              </Pressable>
            </View>
            {token ? <OutfitFlatLay items={mixItems} token={token} /> : null}
            <Text style={styles.hint}>
              Tap a piece to remove it; close and tap others to swap them in.
            </Text>
            {renderPieces(mix)}
            <View style={styles.actions}>
              <Chip
                active
                label={savingKey === comboKey(mix) ? 'Saving…' : 'Save outfit'}
                onPress={() => {
                  if (mix.length >= 2) {
                    void saveOutfit(mix, `${occasion ?? 'My'} mix`);
                  } else {
                    setNotice('Pick at least two pieces to save an outfit.');
                  }
                }}
              />
              <Chip
                active={false}
                label="Start over"
                onPress={() => {
                  setMix([]);
                  setMixOpen(false);
                }}
              />
            </View>
            <AuthMessage message={notice} type="success" />
          </ScrollView>
        </SafeAreaView>
      </Modal>
    </SafeAreaView>
  );
}

function Chip({ label, active, onPress }: { label: string; active: boolean; onPress: () => void }) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ selected: active }}
      onPress={onPress}
      style={[styles.chip, active && styles.chipActive]}
    >
      <Text style={[styles.chipText, active && styles.chipTextActive]}>{label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  safeArea: { flex: 1, backgroundColor: palette.background },
  header: { flexDirection: 'row', alignItems: 'center', gap: 12, paddingHorizontal: 20, paddingTop: 8 },
  title: { fontSize: 26, fontWeight: '700', color: palette.charcoal },
  content: { padding: 20, paddingBottom: 110, gap: 12 },
  sectionTitle: { fontSize: 17, fontWeight: '700', color: palette.charcoal },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  chip: { borderWidth: 1, borderColor: palette.border, borderRadius: 999, paddingHorizontal: 14, paddingVertical: 8, backgroundColor: palette.white },
  chipActive: { backgroundColor: palette.charcoal, borderColor: palette.charcoal },
  chipText: { color: palette.charcoal, fontSize: 14 },
  chipTextActive: { color: palette.white },
  primary: { backgroundColor: palette.charcoal, borderRadius: 14, paddingVertical: 15, alignItems: 'center' },
  primaryText: { color: palette.white, fontWeight: '700', fontSize: 15 },
  secondary: { borderWidth: 1, borderColor: palette.charcoal, borderRadius: 14, paddingVertical: 14, alignItems: 'center' },
  secondaryText: { color: palette.charcoal, fontWeight: '600' },
  pressed: { opacity: 0.75 },
  hint: { color: palette.muted, fontSize: 13, lineHeight: 18 },
  message: { color: palette.charcoal, fontSize: 14, lineHeight: 20 },
  card: { backgroundColor: palette.white, borderRadius: 18, borderWidth: 1, borderColor: palette.border, padding: 16, gap: 10 },
  cardTitle: { fontSize: 16, fontWeight: '700', color: palette.charcoal },
  pieces: { flexDirection: 'row', gap: 10, flexWrap: 'wrap' },
  piece: { width: 96, gap: 4, position: 'relative' },
  pieceFrame: { borderRadius: 14, borderWidth: 2, borderColor: 'transparent', overflow: 'visible', position: 'relative' },
  pieceSelected: { borderColor: palette.charcoal },
  pieceImage: { width: 96, height: 112, borderRadius: 12, backgroundColor: palette.background, overflow: 'hidden' },
  removePiece: { position: 'absolute', top: 4, right: 4, zIndex: 4, elevation: 4, width: 28, height: 28, borderRadius: 14, backgroundColor: palette.white, alignItems: 'center', justifyContent: 'center', borderWidth: 1, borderColor: palette.border },
  removePieceText: { color: palette.rose, fontSize: 20, lineHeight: 22, fontWeight: '700' },
  check: { position: 'absolute', bottom: 6, right: 6, zIndex: 3, elevation: 3, width: 22, height: 22, borderRadius: 11, backgroundColor: palette.charcoal, alignItems: 'center', justifyContent: 'center' },
  checkText: { color: palette.white, fontSize: 13, fontWeight: '700' },
  mixBar: { position: 'absolute', left: 16, right: 16, bottom: 24, flexDirection: 'row', alignItems: 'center', gap: 8, backgroundColor: palette.charcoal, borderRadius: 18, paddingVertical: 10, paddingHorizontal: 14 },
  mixBarText: { flex: 1, color: palette.white, fontSize: 13 },
  mixClear: { paddingHorizontal: 8, paddingVertical: 6 },
  mixClearText: { color: palette.rose, fontWeight: '700' },
  mixSee: { backgroundColor: palette.white, borderRadius: 12, paddingHorizontal: 12, paddingVertical: 8 },
  mixSeeText: { color: palette.charcoal, fontWeight: '700' },
  modalHeader: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  pieceLabel: { fontSize: 12, color: palette.muted },
  reason: { color: palette.charcoal, fontSize: 13 },
  estimate: { color: palette.muted, fontSize: 12 },
  actions: { flexDirection: 'row', gap: 8, flexWrap: 'wrap' },
  divider: { height: 1, backgroundColor: palette.border, marginVertical: 12 },
  group: { gap: 6 },
  groupTitle: { fontWeight: '600', color: palette.charcoal, textTransform: 'capitalize' },
  resetLink: { alignSelf: 'center', paddingVertical: 12 },
  addRow: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  addInput: { borderWidth: 1, borderColor: palette.border, borderRadius: 999, paddingHorizontal: 14, paddingVertical: 8, minWidth: 170, color: palette.charcoal, backgroundColor: palette.white },
  inspirationRow: { flexDirection: 'row', alignItems: 'stretch', gap: 6 },
  inspirationColumn: { flex: 1, gap: 6 },
  inspirationFrame: {
    alignItems: 'center',
    aspectRatio: 0.75,
    backgroundColor: palette.background,
    borderColor: palette.border,
    borderRadius: 14,
    borderWidth: 1,
    overflow: 'hidden',
    padding: 6,
    width: '100%',
  },
  inspirationImage: {
    borderRadius: 8,
    height: '100%',
    width: '100%',
  },
  arrow: { alignSelf: 'center', color: palette.muted, fontSize: 22 },
  resetText: { color: palette.rose, fontWeight: '600' },
});
