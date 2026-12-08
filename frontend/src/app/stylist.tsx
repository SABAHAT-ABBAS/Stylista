import {
  RecordingPresets,
  requestRecordingPermissionsAsync,
  setAudioModeAsync,
  useAudioRecorder,
} from 'expo-audio';
import { router, useFocusEffect } from 'expo-router';
import { type ComponentRef, useCallback, useMemo, useRef, useState } from 'react';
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
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { AppNavigationDrawer } from '@/components/app-navigation-drawer';
import { AuthMessage, authPalette as palette } from '@/components/auth-ui';
import { OutfitFlatLay } from '@/components/outfit-flat-lay';
import {
  ApiError,
  AskStylistResult,
  ClothingItem,
  OutfitOccasion,
  askStylist,
  createOutfit,
  getApiErrorMessage,
  getClothingItems,
  sendOutfitFeedback,
  transcribeSpeech,
} from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';
import { cleanStylistMessage, submitStylistMessage } from '@/lib/stylist-chat';

const EXAMPLES = [
  'Kal mehndi pe jana hai, kuch peela aur simple',
  'Job interview tomorrow, I want to wear my black trousers',
  'Friends ke saath mall, jeans aur koi pink top',
  'Eid ke liye desi fancy outfit with dupatta',
  'I need a respectful, understated outfit for a funeral',
];
const SAVEABLE: OutfitOccasion[] = [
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

type Turn = { question: string; answer: AskStylistResult };

export default function StylistScreen() {
  const [token, setToken] = useState<string | null>(null);
  const [items, setItems] = useState<ClothingItem[]>([]);
  const [text, setText] = useState('');
  const [turns, setTurns] = useState<Turn[]>([]);
  const [asking, setAsking] = useState(false);
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [saved, setSaved] = useState<Record<string, boolean>>({});
  const [votes, setVotes] = useState<Record<string, 'like' | 'dislike'>>({});
  const scrollRef = useRef<ComponentRef<typeof ScrollView>>(null);
  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);

  const itemById = useMemo(() => new Map(items.map((item) => [item.ItemId, item])), [items]);

  const handleError = useCallback(async (requestError: unknown) => {
    if (requestError instanceof ApiError && requestError.status === 401) {
      await clearAuthToken();
      router.replace('/login');
      return;
    }
    setError(getApiErrorMessage(requestError));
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
          if (active) {
            setToken(saved);
            setItems(wardrobe);
          }
        } catch (loadError) {
          await handleError(loadError);
        }
      })();
      return () => {
        active = false;
      };
    }, [handleError]),
  );

  async function ask(question: string): Promise<void> {
    const cleaned = cleanStylistMessage(question);
    if (!token || !cleaned || asking) return;
    setAsking(true);
    setError('');
    setNotice('');
    try {
      const answer = await submitStylistMessage(
        cleaned,
        (message) => askStylist(token, message),
      );
      if (!answer) return;
      setTurns((current) => [...current, { question: cleaned, answer }]);
      setText('');
      setTimeout(() => scrollRef.current?.scrollToEnd({ animated: true }), 150);
    } catch (requestError) {
      await handleError(requestError);
    } finally {
      setAsking(false);
    }
  }

  async function toggleRecording(): Promise<void> {
    if (!token) return;
    setError('');
    if (recording) {
      setRecording(false);
      setTranscribing(true);
      try {
        await recorder.stop();
        const uri = recorder.uri;
        if (!uri) throw new Error('The recording could not be saved. Try again.');
        const { text: heard } = await transcribeSpeech(token, uri);
        setText(heard);
        await ask(heard);
      } catch (voiceError) {
        await handleError(voiceError);
      } finally {
        setTranscribing(false);
      }
      return;
    }
    try {
      const permission = await requestRecordingPermissionsAsync();
      if (!permission.granted) {
        setError('Allow microphone access in Settings to talk to Stylista, or type instead.');
        return;
      }
      await setAudioModeAsync({
        allowsRecording: true,
        playsInSilentMode: true,
      });
      await recorder.prepareToRecordAsync();
      recorder.record();
      setRecording(true);
    } catch (voiceError) {
      setError(getApiErrorMessage(voiceError));
    }
  }

  async function save(turn: Turn, ids: number[], index: number): Promise<void> {
    if (!token) return;
    const key = `${turns.indexOf(turn)}-${index}`;
    const occasion = turn.answer.occasion ?? '';
    const builtIn = (SAVEABLE as string[]).includes(occasion);
    try {
      await createOutfit(token, {
        outfit_name: `Look ${index + 1}${occasion ? ` for ${occasion}` : ''}`.slice(0, 100),
        occasions: [builtIn ? (occasion as OutfitOccasion) : 'Other'],
        description: `Asked: ${turn.question}`.slice(0, 500),
        is_favorite: false,
        item_ids: ids,
      });
      setSaved((current) => ({ ...current, [key]: true }));
      setNotice('Saved to My Outfits.');
    } catch (saveError) {
      await handleError(saveError);
    }
  }

  // Like / dislike teaches Stylista this user's taste (reinforcement learning on
  // the server). Tapping the same button again clears the vote.
  async function vote(
    turn: Turn,
    entry: AskStylistResult['recommendations'][number],
    key: string,
    action: 'like' | 'dislike',
  ): Promise<void> {
    if (!token) return;
    const previous = votes[key];
    const next = previous === action ? undefined : action;
    setVotes((current) => {
      const copy = { ...current };
      if (next) copy[key] = next;
      else delete copy[key];
      return copy;
    });
    try {
      await sendOutfitFeedback(
        token,
        { item_ids: entry.item_ids, template: entry.template, style: entry.style },
        next ?? 'clear',
        turn.answer.occasion,
      );
      setNotice(
        next === 'like'
          ? 'Thanks — Stylista will suggest more looks like this.'
          : next === 'dislike'
            ? 'Got it — Stylista will show fewer looks like this.'
            : 'Your vote was cleared.',
      );
    } catch (voteError) {
      setVotes((current) => {
        const copy = { ...current };
        if (previous) copy[key] = previous;
        else delete copy[key];
        return copy;
      });
      await handleError(voteError);
    }
  }

  const busy = asking || transcribing;

  return (
    <SafeAreaView style={styles.safeArea}>
      <View style={styles.header}>
        <AppNavigationDrawer />
        <Text style={styles.title}>Ask Stylista</Text>
      </View>
      <KeyboardAvoidingView
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
        style={styles.flex}
      >
        <ScrollView
          contentContainerStyle={styles.content}
          keyboardShouldPersistTaps="handled"
          ref={scrollRef}
        >
          {turns.length === 0 ? (
            <View style={styles.intro}>
              <Text style={styles.introTitle}>Where are you going?</Text>
              <Text style={styles.hint}>
                Tell me the event and what you feel like wearing, in English, Urdu or Hindi. Type it
                or tap the mic and say it. I’ll put looks together from your own wardrobe.
              </Text>
              <View style={styles.examples}>
                {EXAMPLES.map((example) => (
                  <Pressable
                    accessibilityRole="button"
                    key={example}
                    onPress={() => void ask(example)}
                    style={({ pressed }) => [styles.example, pressed && styles.pressed]}
                  >
                    <Text style={styles.exampleText}>“{example}”</Text>
                  </Pressable>
                ))}
              </View>
            </View>
          ) : null}

          {turns.map((turn, turnIndex) => (
            <View key={`${turnIndex}-${turn.question}`} style={styles.turn}>
              <View style={styles.userBubble}>
                <Text style={styles.userText}>{turn.question}</Text>
              </View>
              <View style={styles.botBubble}>
                <Text style={styles.botText}>{turn.answer.reply}</Text>
                {turn.answer.understood.length > 0 ? (
                  <View style={styles.chips}>
                    {turn.answer.understood.map((chip) => (
                      <View key={chip} style={styles.chip}>
                        <Text style={styles.chipText}>{chip}</Text>
                      </View>
                    ))}
                  </View>
                ) : null}
              </View>
              {turn.answer.recommendations.map((entry, index) => {
                const looks = entry.item_ids
                  .map((id) => itemById.get(id))
                  .filter((item): item is ClothingItem => Boolean(item));
                const key = `${turnIndex}-${index}`;
                return (
                  <View key={entry.item_ids.join(',')} style={styles.card}>
                    <Text style={styles.cardTitle}>Look {index + 1}</Text>
                    {token ? <OutfitFlatLay compact items={looks} token={token} /> : null}
                    <Text style={styles.pieces}>{entry.labels.join(' · ')}</Text>
                    {entry.reasons.slice(0, 2).map((reason) => (
                      <Text key={reason} style={styles.reason}>
                        • {reason}
                      </Text>
                    ))}
                    <View style={styles.actions}>
                      <Pressable
                        accessibilityLabel={`Like look ${index + 1}`}
                        accessibilityRole="button"
                        accessibilityState={{ selected: votes[key] === 'like' }}
                        onPress={() => void vote(turn, entry, key, 'like')}
                        style={({ pressed }) => [
                          styles.voteButton,
                          votes[key] === 'like' && styles.voteLiked,
                          pressed && styles.pressed,
                        ]}
                      >
                        <Text style={[styles.voteText, votes[key] === 'like' && styles.voteTextActive]}>
                          👍 {votes[key] === 'like' ? 'Liked' : 'Like'}
                        </Text>
                      </Pressable>
                      <Pressable
                        accessibilityLabel={`Dislike look ${index + 1}`}
                        accessibilityRole="button"
                        accessibilityState={{ selected: votes[key] === 'dislike' }}
                        onPress={() => void vote(turn, entry, key, 'dislike')}
                        style={({ pressed }) => [
                          styles.voteButton,
                          votes[key] === 'dislike' && styles.voteDisliked,
                          pressed && styles.pressed,
                        ]}
                      >
                        <Text style={[styles.voteText, votes[key] === 'dislike' && styles.voteTextActive]}>
                          👎 {votes[key] === 'dislike' ? 'Disliked' : 'Dislike'}
                        </Text>
                      </Pressable>
                      <Pressable
                        accessibilityRole="button"
                        disabled={saved[key]}
                        onPress={() => void save(turn, entry.item_ids, index)}
                        style={({ pressed }) => [styles.secondary, styles.saveButton, pressed && styles.pressed]}
                      >
                        <Text style={styles.secondaryText}>
                          {saved[key] ? 'Saved ✓' : 'Save outfit'}
                        </Text>
                      </Pressable>
                    </View>
                  </View>
                );
              })}
            </View>
          ))}

          {asking ? (
            <View style={styles.thinking}>
              <ActivityIndicator color={palette.charcoal} />
              <Text style={styles.thinkingText}>Putting looks together…</Text>
            </View>
          ) : null}
          {error ? <AuthMessage message={error} /> : null}
          {notice ? <Text style={styles.notice}>{notice}</Text> : null}
        </ScrollView>

        <View style={styles.composer}>
          {recording ? (
            <View style={styles.recordingBanner}>
              <View style={styles.recordingDot} />
              <Text style={styles.recordingText}>
                Listening… tap the mic again when you’re done
              </Text>
            </View>
          ) : null}
          {transcribing ? (
            <View style={styles.recordingBanner}>
              <ActivityIndicator color={palette.charcoal} size="small" />
              <Text style={styles.recordingText}>Understanding what you said…</Text>
            </View>
          ) : null}
          <View style={styles.inputRow}>
            <TextInput
              accessibilityLabel="Describe the event and what you'd like to wear"
              editable={!busy && !recording}
              maxLength={500}
              multiline
              onChangeText={setText}
              onSubmitEditing={(event) => void ask(event.nativeEvent.text)}
              placeholder="e.g. Walima on Sunday, something elegant, no red"
              placeholderTextColor={palette.muted}
              returnKeyType="send"
              style={styles.input}
              submitBehavior="submit"
              value={text}
            />
            <Pressable
              accessibilityLabel={recording ? 'Stop recording' : 'Speak your request'}
              accessibilityRole="button"
              disabled={busy}
              onPress={() => void toggleRecording()}
              style={({ pressed }) => [
                styles.iconButton,
                recording && styles.iconButtonRecording,
                pressed && styles.pressed,
              ]}
            >
              <Text style={[styles.iconText, recording && styles.iconTextRecording]}>
                {recording ? '■' : '🎤'}
              </Text>
            </Pressable>
            <Pressable
              accessibilityLabel="Ask Stylista"
              accessibilityRole="button"
              disabled={busy || recording || text.trim().length < 2}
              onPress={() => void ask(text)}
              style={({ pressed }) => [
                styles.sendButton,
                (busy || recording || text.trim().length < 2) && styles.disabled,
                pressed && styles.pressed,
              ]}
            >
              <Text style={styles.sendText}>Ask</Text>
            </Pressable>
          </View>
        </View>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: { flex: 1, backgroundColor: palette.background },
  flex: { flex: 1 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    paddingHorizontal: 20,
    paddingTop: 8,
  },
  title: { fontSize: 26, fontWeight: '700', color: palette.charcoal },
  content: { padding: 20, paddingBottom: 40, gap: 14 },
  intro: { gap: 10 },
  introTitle: { fontSize: 20, fontWeight: '700', color: palette.charcoal },
  hint: { color: palette.muted, fontSize: 14, lineHeight: 20 },
  examples: { gap: 8, marginTop: 4 },
  example: {
    backgroundColor: palette.white,
    borderColor: palette.border,
    borderRadius: 14,
    borderWidth: 1,
    paddingHorizontal: 14,
    paddingVertical: 12,
  },
  exampleText: { color: palette.charcoal, fontSize: 14 },
  turn: { gap: 10 },
  userBubble: {
    alignSelf: 'flex-end',
    backgroundColor: palette.charcoal,
    borderRadius: 18,
    borderBottomRightRadius: 4,
    maxWidth: '85%',
    paddingHorizontal: 14,
    paddingVertical: 10,
  },
  userText: { color: palette.white, fontSize: 15, lineHeight: 21 },
  botBubble: {
    alignSelf: 'flex-start',
    backgroundColor: palette.white,
    borderColor: palette.border,
    borderRadius: 18,
    borderBottomLeftRadius: 4,
    borderWidth: 1,
    gap: 8,
    maxWidth: '92%',
    paddingHorizontal: 14,
    paddingVertical: 10,
  },
  botText: { color: palette.charcoal, fontSize: 15, lineHeight: 21 },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  chip: {
    backgroundColor: palette.background,
    borderRadius: 999,
    paddingHorizontal: 10,
    paddingVertical: 4,
  },
  chipText: { color: palette.charcoal, fontSize: 12, fontWeight: '600' },
  card: {
    backgroundColor: palette.white,
    borderColor: palette.border,
    borderRadius: 18,
    borderWidth: 1,
    gap: 8,
    padding: 14,
  },
  cardTitle: { fontSize: 16, fontWeight: '700', color: palette.charcoal },
  pieces: { color: palette.muted, fontSize: 13 },
  reason: { color: palette.charcoal, fontSize: 13 },
  secondary: {
    alignItems: 'center',
    borderColor: palette.charcoal,
    borderRadius: 12,
    borderWidth: 1,
    paddingVertical: 10,
  },
  secondaryText: { color: palette.charcoal, fontWeight: '600' },
  actions: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  saveButton: { flexGrow: 1 },
  voteButton: {
    alignItems: 'center',
    borderColor: '#E4D9CD',
    borderRadius: 999,
    borderWidth: 1,
    justifyContent: 'center',
    paddingHorizontal: 14,
    paddingVertical: 10,
  },
  voteLiked: { backgroundColor: palette.charcoal, borderColor: palette.charcoal },
  voteDisliked: { backgroundColor: '#8A4B4B', borderColor: '#8A4B4B' },
  voteText: { color: palette.charcoal, fontSize: 14, fontWeight: '600' },
  voteTextActive: { color: palette.white },
  thinking: { alignItems: 'center', flexDirection: 'row', gap: 10 },
  thinkingText: { color: palette.charcoal, fontSize: 15, fontWeight: '600' },
  notice: { color: palette.success, fontSize: 13 },
  composer: {
    backgroundColor: palette.background,
    borderTopColor: palette.border,
    borderTopWidth: 1,
    gap: 8,
    paddingHorizontal: 14,
    paddingVertical: 10,
  },
  recordingBanner: { alignItems: 'center', flexDirection: 'row', gap: 8 },
  recordingDot: {
    backgroundColor: palette.rose,
    borderRadius: 5,
    height: 10,
    width: 10,
  },
  recordingText: { color: palette.charcoal, fontSize: 14, fontWeight: '600' },
  inputRow: { alignItems: 'flex-end', flexDirection: 'row', gap: 8 },
  input: {
    backgroundColor: palette.white,
    borderColor: palette.border,
    borderRadius: 16,
    borderWidth: 1,
    color: palette.charcoal,
    flex: 1,
    fontSize: 15,
    maxHeight: 110,
    minHeight: 46,
    paddingHorizontal: 14,
    paddingTop: 12,
    paddingBottom: 12,
  },
  iconButton: {
    alignItems: 'center',
    backgroundColor: palette.white,
    borderColor: palette.border,
    borderRadius: 23,
    borderWidth: 1,
    height: 46,
    justifyContent: 'center',
    width: 46,
  },
  iconButtonRecording: {
    backgroundColor: palette.rose,
    borderColor: palette.rose,
  },
  iconText: { fontSize: 20 },
  iconTextRecording: { color: palette.white, fontSize: 16 },
  sendButton: {
    alignItems: 'center',
    backgroundColor: palette.charcoal,
    borderRadius: 16,
    height: 46,
    justifyContent: 'center',
    paddingHorizontal: 16,
  },
  sendText: { color: palette.white, fontSize: 15, fontWeight: '700' },
  disabled: { opacity: 0.4 },
  pressed: { opacity: 0.75 },
});
