import { router, useFocusEffect } from 'expo-router';
import { useCallback, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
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
import { removeItemIds, uniqueOutfitsByItems } from '@/lib/recommendation-results';
import { slotFor } from '@/lib/outfit-body-layout';
import { updateSuggestionVote, type SuggestionVote } from '@/lib/suggestion-feedback';
import {
  ApiError,
  ClothingItem,
  OutfitOccasion,
  OutfitRecommendation,
  createOutfit,
  getApiErrorMessage,
  getClothingItems,
  getOutfitFeedback,
  getRecommendations,
  resetOutfitFeedback,
  sendOutfitFeedback,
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
  'Wedding',
  'Funeral',
  'Travel',
];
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
  // Mix & match: tap any pieces on this screen to build your own look.
  const [mix, setMix] = useState<number[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [hasMore, setHasMore] = useState(false);
  const [results, setResults] = useState<OutfitRecommendation[] | null>(null);
  const [message, setMessage] = useState('');
  const [note, setNote] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [votes, setVotes] = useState<Record<string, SuggestionVote>>({});
  const [removedSuggestionItems, setRemovedSuggestionItems] = useState<
    Record<string, number[]>
  >({});
  const [savingKey, setSavingKey] = useState('');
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
    }, [handleAuthError])
  );

  async function loadSuggestions(
    activeOccasion = occasion,
    append = false,
  ): Promise<void> {
    if (!token) return;
    const requestId = ++suggestionRequestId.current;
    const historyKey = `${token}:${(activeOccasion ?? '').trim().toLowerCase() || 'any'}`;
    const recentlyShown = shownByOccasion.current.get(historyKey) ?? [];
    if (append) {
      setLoadingMore(true);
    } else {
      setLoading(true);
      setLoadingMore(false);
      setResults(null);
      setHasMore(false);
      setRemovedSuggestionItems({});
    }
    setError('');
    if (!append) setNotice('');
    try {
      const result = await getRecommendations(token, {
        occasion: activeOccasion,
        max_results: 5,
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
        const existing = append ? results ?? [] : [];
        const merged = uniqueOutfitsByItems([
          ...existing,
          ...result.recommendations,
        ]);
        setResults(merged);
        setHasMore(Boolean(result.has_more) && merged.length > existing.length);
        setMessage(result.message);
        setNote(result.note);
        const skippedNotice = result.skipped_item_ids.length > 0
          ? `${result.skipped_item_ids.length} item(s) without a photo were skipped.`
          : '';
        if (skippedNotice) setNotice(skippedNotice);
      }
    } catch (requestError) {
      if (requestId === suggestionRequestId.current) {
        await handleAuthError(requestError);
      }
    } finally {
      if (requestId === suggestionRequestId.current) {
        if (append) {
          setLoadingMore(false);
        } else {
          setLoading(false);
        }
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
    if (name.toLowerCase() === 'festive') {
      setNotice('Festive is no longer available as a suggestion occasion.');
      setNewOccasion('');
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

  async function resetFeedback(): Promise<void> {
    if (!token) return;
    try {
      await resetOutfitFeedback(token);
      setVotes({});
      setRemovedSuggestionItems({});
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

  function renderPieces(
    ids: number[],
    onRemove?: (itemId: number) => void,
  ) {
    return (
      <View style={styles.pieces}>
        {ids.map((id) => {
          const item = itemById.get(id);
          const selected = mix.includes(id);
          return (
            <View key={id} style={styles.piece}>
              <Pressable
                accessibilityHint="Adds this piece to your own mix"
                accessibilityRole="button"
                accessibilityState={{
                  selected,
                }}
                onPress={() => toggleMix(id)}
              >
                <View style={[
                  styles.pieceFrame,
                  selected && styles.pieceSelected,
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
            </View>
          );
        })}
      </View>
    );
  }

  const mixItems = mix
    .map((id) => itemById.get(id))
    .filter((item): item is ClothingItem => Boolean(item));

  return (
    <SafeAreaView style={styles.safeArea}>
      <View style={styles.header}>
        <AppNavigationDrawer />
        <Text style={styles.logo}>stylista.</Text>
        <Pressable
          accessibilityLabel="Go back"
          accessibilityRole="button"
          onPress={() => router.back()}
          style={styles.backButton}
        >
          <Text style={styles.backText}>BACK</Text>
        </Pressable>
      </View>
      <ScrollView contentContainerStyle={styles.content}>
        <Text style={styles.pageTitle}>Suggestions</Text>
        <Text style={styles.occasionTitle}>— What’s the occasion?</Text>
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
          {customOccasions.filter((value) => value.toLowerCase() !== 'festive').map((value) => (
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
        {customOccasions.some((value) => value.toLowerCase() !== 'festive') ? (
          <Text style={styles.hint}>Long-press one of your own occasions to remove it.</Text>
        ) : null}

        <Pressable
          accessibilityRole="button"
          disabled={loading || loadingMore || !token}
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
        {loadingMore ? (
          <Text style={styles.hint}>Finding more suggestions…</Text>
        ) : null}

        <AuthMessage message={error} />
        <AuthMessage message={notice} type="success" />
        {message || (results?.length === 0)
          ? <Text style={styles.message}>
            {message || 'No eligible outfits are available for this occasion yet.'}
          </Text>
          : null}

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
              {renderPieces(
                visibleItemIds,
                (itemId) => void removeSuggestionItem(entry, itemId),
              )}
              <Text style={styles.estimate}>
                {entry.model_probability == null
                  ? 'Compatibility model estimate unavailable for a one-piece outfit'
                  : `Model estimate ${Math.round(entry.model_probability * 100)}%`}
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
                  label="Edit look"
                  active={false}
                  onPress={() => router.push({
                    pathname: '/outfit-builder',
                    params: {
                      itemIds: entry.item_ids.join(','),
                      occasion: occasion ?? '',
                    },
                  })}
                />
                <Chip
                  label={savingKey === key ? 'Saving…' : 'Save outfit'}
                  active={false}
                  onPress={() => void saveOutfit(entry.item_ids, `${occasion ?? 'Suggested'} look ${index + 1}`)}
                />
              </View>
            </View>
          );
        })}
        {results && results.length > 0 && note ? (
          <View style={styles.recommendationNote}>
            <Text style={styles.recommendationNoteText}>{note}</Text>
          </View>
        ) : null}
        {results && results.length > 0 && hasMore ? (
          <Pressable
            accessibilityRole="button"
            disabled={loadingMore}
            onPress={() => void loadSuggestions(occasion, true)}
            style={({ pressed }) => [
              styles.secondary,
              pressed && styles.pressed,
              loadingMore && styles.disabled,
            ]}
          >
            {loadingMore ? (
              <ActivityIndicator color={palette.charcoal} />
            ) : (
              <Text style={styles.secondaryText}>Show More Suggestions</Text>
            )}
          </Pressable>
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
          {mix.length >= 2 ? (
            <Pressable
              accessibilityRole="button"
              disabled={savingKey === comboKey(mix)}
              onPress={() => void saveOutfit(mix, `${occasion ?? 'My'} mix`)}
              style={[styles.mixSave, savingKey === comboKey(mix) && styles.disabled]}
            >
              <Text style={styles.mixSaveText}>
                {savingKey === comboKey(mix) ? 'Saving…' : 'Save outfit'}
              </Text>
            </Pressable>
          ) : null}
        </View>
      ) : null}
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
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: 20, paddingTop: 8 },
  backButton: { borderColor: palette.border, borderRadius: 9, borderWidth: 1, paddingHorizontal: 10, paddingVertical: 9 },
  backText: { color: palette.charcoal, fontSize: 9, fontWeight: '600', letterSpacing: 0.8 },
  pageTitle: { fontSize: 20, fontWeight: '700', color: palette.charcoal },
  title: { fontSize: 20, fontWeight: '700', color: palette.charcoal, marginLeft: 0 },
  logo: { color: palette.charcoal, fontSize: 22, fontWeight: '600', letterSpacing: -1 },
  content: { padding: 20, paddingBottom: 110, gap: 12 },
  sectionTitle: { fontSize: 17, fontWeight: '700', color: palette.charcoal },
  occasionTitle: { fontSize: 17, fontWeight: '700', color: palette.sage },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  chip: { borderWidth: 1, borderColor: palette.border, borderRadius: 999, paddingHorizontal: 14, paddingVertical: 8, backgroundColor: palette.white },
  chipActive: { backgroundColor: palette.charcoal, borderColor: palette.charcoal },
  chipText: { color: palette.charcoal, fontSize: 14 },
  chipTextActive: { color: palette.white },
  primary: { backgroundColor: palette.coffee, borderRadius: 14, paddingVertical: 15, alignItems: 'center' },
  primaryText: { color: palette.white, fontWeight: '700', fontSize: 15 },
  secondary: { borderWidth: 1, borderColor: palette.charcoal, borderRadius: 14, paddingVertical: 14, alignItems: 'center' },
  secondaryText: { color: palette.charcoal, fontWeight: '600' },
  disabled: { opacity: 0.6 },
  pressed: { opacity: 0.75 },
  hint: { color: palette.muted, fontSize: 13, lineHeight: 18 },
  recommendationNote: {
    backgroundColor: palette.softSurface,
    borderLeftColor: palette.sage,
    borderLeftWidth: 3,
    borderRadius: 10,
    marginTop: 4,
    paddingHorizontal: 12,
    paddingVertical: 10,
  },
  recommendationNoteText: { color: palette.muted, fontSize: 12, lineHeight: 18 },
  message: { color: palette.charcoal, fontSize: 14, lineHeight: 20 },
  card: { backgroundColor: palette.white, borderRadius: 18, borderWidth: 1, borderColor: palette.border, padding: 16, gap: 10 },
  cardTitle: { fontSize: 16, fontWeight: '700', color: palette.charcoal },
  pieces: { flexDirection: 'row', gap: 10, flexWrap: 'wrap' },
  piece: { width: 96, gap: 4, position: 'relative' },
  pieceFrame: { borderRadius: 14, borderWidth: 2, borderColor: 'transparent', overflow: 'visible', position: 'relative' },
  pieceSelected: { borderColor: palette.charcoal },
  pieceImage: { width: 96, height: 112, borderRadius: 12, backgroundColor: palette.background, overflow: 'hidden' },
  removePiece: { position: 'absolute', top: 4, right: 4, zIndex: 4, elevation: 4, width: 28, height: 28, borderRadius: 14, backgroundColor: palette.white, alignItems: 'center', justifyContent: 'center', borderWidth: 1, borderColor: palette.border },
  removePieceText: { color: palette.coffee, fontSize: 20, lineHeight: 22, fontWeight: '700' },
  check: { position: 'absolute', bottom: 6, right: 6, zIndex: 3, elevation: 3, width: 22, height: 22, borderRadius: 11, backgroundColor: palette.charcoal, alignItems: 'center', justifyContent: 'center' },
  checkText: { color: palette.white, fontSize: 13, fontWeight: '700' },
  mixBar: { position: 'absolute', left: 16, right: 16, bottom: 24, flexDirection: 'row', alignItems: 'center', gap: 8, backgroundColor: palette.charcoal, borderRadius: 18, paddingVertical: 10, paddingHorizontal: 14 },
  mixBarText: { flex: 1, color: palette.white, fontSize: 13 },
  mixClear: { paddingHorizontal: 8, paddingVertical: 6 },
  mixClearText: { color: palette.coffee, fontWeight: '700' },
  mixSave: { backgroundColor: palette.white, borderRadius: 12, paddingHorizontal: 12, paddingVertical: 8 },
  mixSaveText: { color: palette.charcoal, fontWeight: '700' },
  modalHeader: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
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
  resetText: { color: palette.coffee, fontWeight: '600' },
});
