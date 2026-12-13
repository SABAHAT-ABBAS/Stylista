import { router, useFocusEffect, useLocalSearchParams } from 'expo-router';
import { useCallback, useMemo, useState } from 'react';
import {
  ActivityIndicator,
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { AppNavigationDrawer } from '@/components/app-navigation-drawer';
import { AuthMessage, authPalette } from '@/components/auth-ui';
import { AuthenticatedClothingImage } from '@/components/authenticated-clothing-image';
import {
  ApiError,
  Outfit,
  PlannerDateAssignment,
  assignPlannerDate,
  getApiErrorMessage,
  getCurrentUser,
  getOutfits,
  getPlannerDates,
  removePlannerDate,
} from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';
import {
  cancelOutfitReminder,
  reconcileOutfitReminders,
  scheduleOutfitReminder,
} from '@/lib/planner-notifications';

function toLocalIsoDate(date: Date): string {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, '0');
  const day = String(date.getDate()).padStart(2, '0');
  return `${year}-${month}-${day}`;
}

function parseLocalIsoDate(value: string | undefined): Date | null {
  if (!value || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return null;
  const [year, month, day] = value.split('-').map(Number);
  const date = new Date(year, month - 1, day);
  return toLocalIsoDate(date) === value ? date : null;
}

function monthCalendarDates(month: Date): (Date | null)[] {
  const year = month.getFullYear();
  const monthIndex = month.getMonth();
  const firstDay = new Date(year, monthIndex, 1);
  const mondayOffset = (firstDay.getDay() + 6) % 7;
  const daysInMonth = new Date(year, monthIndex + 1, 0).getDate();
  const dates: (Date | null)[] = [
    ...Array.from({ length: mondayOffset }, () => null),
    ...Array.from(
      { length: daysInMonth },
      (_, index) => new Date(year, monthIndex, index + 1),
    ),
  ];
  while (dates.length % 7 !== 0) dates.push(null);
  return dates;
}

export default function PlannerScreen() {
  const params = useLocalSearchParams<{ date?: string }>();
  const [token, setToken] = useState<string | null>(null);
  const [userId, setUserId] = useState<number | null>(null);
  const [selectedDate, setSelectedDate] = useState(
    () => parseLocalIsoDate(params.date) ?? new Date(),
  );
  const [displayedMonth, setDisplayedMonth] = useState(
    () => new Date(selectedDate.getFullYear(), selectedDate.getMonth(), 1),
  );
  const [outfits, setOutfits] = useState<Outfit[]>([]);
  const [assignments, setAssignments] = useState<PlannerDateAssignment[]>([]);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [feedback, setFeedback] = useState('');
  const [pickerOpen, setPickerOpen] = useState(false);
  const [pickerOutfitId, setPickerOutfitId] = useState<number | null>(null);

  const selectedIsoDate = toLocalIsoDate(selectedDate);
  const todayIsoDate = toLocalIsoDate(new Date());
  const calendarDates = useMemo(
    () => monthCalendarDates(displayedMonth),
    [displayedMonth],
  );
  const assignmentByDate = useMemo(
    () => new Map(
      assignments.map((assignment) => [
        assignment.AssignedDate.slice(0, 10),
        assignment,
      ]),
    ),
    [assignments],
  );
  const selectedAssignment = assignmentByDate.get(selectedIsoDate);
  const selectedOutfit = selectedAssignment
    ? outfits.find((outfit) => outfit.OutfitId === selectedAssignment.OutfitId)
    : undefined;
  const selectedLaundryItems = selectedOutfit?.Items.filter(
    (item) => item.IsInLaundry,
  ) ?? [];

  const loadPlannerData = useCallback(async (savedToken: string) => {
    const [user, loadedOutfits, loadedAssignments] = await Promise.all([
      getCurrentUser(savedToken),
      getOutfits(savedToken),
      getPlannerDates(savedToken),
    ]);
    setUserId(user.UserId);
    setOutfits(loadedOutfits);
    setAssignments(loadedAssignments);
    await reconcileOutfitReminders(user.UserId, loadedAssignments);
  }, []);

  useFocusEffect(useCallback(() => {
    let active = true;
    setLoading(true);
    setError('');
    void (async () => {
      try {
        const savedToken = await getAuthToken();
        if (!savedToken) {
          router.replace('/login');
          return;
        }
        await loadPlannerData(savedToken);
        if (active) setToken(savedToken);
      } catch (loadError) {
        if (loadError instanceof ApiError && loadError.status === 401) {
          await clearAuthToken();
          router.replace('/login');
          return;
        }
        if (active) setError(getApiErrorMessage(loadError));
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [loadPlannerData]));

  async function refresh(): Promise<void> {
    if (token) await loadPlannerData(token);
  }

  function showReminderResult(result: Awaited<ReturnType<typeof scheduleOutfitReminder>>): void {
    if (result === 'scheduled') {
      setFeedback('Outfit assigned. A reminder is scheduled for 8:00 AM local time.');
    } else if (result === 'disabled') {
      setFeedback('Outfit assigned, but notifications are disabled. Enable notifications in device settings to receive reminders.');
    } else if (result === 'past') {
      setFeedback('Outfit assigned. A reminder was not scheduled because 8:00 AM on that date has passed.');
    } else {
      setFeedback('Outfit assigned. Local reminders are not available on this platform.');
    }
  }

  async function saveAssignment(): Promise<void> {
    if (!token || userId === null || pickerOutfitId === null) return;
    setSaving(true);
    setError('');
    setFeedback('');
    let assignment: PlannerDateAssignment;
    try {
      assignment = await assignPlannerDate(
        token,
        selectedIsoDate,
        pickerOutfitId,
      );
    } catch (saveError) {
      setError(getApiErrorMessage(saveError));
      setSaving(false);
      return;
    }

    setPickerOpen(false);
    setPickerOutfitId(null);
    try {
      await refresh();
    } catch (refreshError) {
      setError(`Assignment saved, but the calendar could not refresh: ${getApiErrorMessage(refreshError)}`);
    }
    try {
      const reminderResult = await scheduleOutfitReminder({
        userId,
        assignment,
        outfitId: pickerOutfitId,
      });
      showReminderResult(reminderResult);
    } catch (saveError) {
      setError(
        `Assignment was saved, but its reminder could not be updated: ${getApiErrorMessage(saveError)}`,
      );
    } finally {
      setSaving(false);
    }
  }

  async function deleteAssignment(): Promise<void> {
    if (!token || userId === null || !selectedAssignment) return;
    setSaving(true);
    setError('');
    setFeedback('');
    try {
      await removePlannerDate(token, selectedIsoDate);
    } catch (deleteError) {
      setError(getApiErrorMessage(deleteError));
      setSaving(false);
      return;
    }
    try {
      await cancelOutfitReminder(userId, selectedIsoDate);
      setFeedback('Outfit assignment and its reminder were removed.');
    } catch (cancelError) {
      setError(
        `Assignment removed, but its reminder could not be cancelled: ${getApiErrorMessage(cancelError)}`,
      );
    } finally {
      try {
        await refresh();
      } catch (refreshError) {
        setError((current) =>
          current
            ? `${current} Calendar refresh failed: ${getApiErrorMessage(refreshError)}`
            : `Calendar refresh failed: ${getApiErrorMessage(refreshError)}`,
        );
      }
      setSaving(false);
    }
  }

  function changeMonth(amount: number): void {
    const nextMonth = new Date(
      displayedMonth.getFullYear(),
      displayedMonth.getMonth() + amount,
      1,
    );
    setDisplayedMonth(nextMonth);
    const nextDate = new Date(
      nextMonth.getFullYear(),
      nextMonth.getMonth(),
      Math.min(selectedDate.getDate(), new Date(nextMonth.getFullYear(), nextMonth.getMonth() + 1, 0).getDate()),
    );
    setSelectedDate(nextDate);
  }

  if (loading) {
    return (
      <SafeAreaView style={styles.safeArea}>
        <View style={styles.center}>
          <ActivityIndicator color={authPalette.coffee} />
        </View>
      </SafeAreaView>
    );
  }

  return (
    <SafeAreaView style={styles.safeArea}>
      <ScrollView contentContainerStyle={styles.content}>
        <View style={styles.header}>
          <AppNavigationDrawer />
          <Text style={styles.logo}>stylista.</Text>
          <Pressable
            accessibilityRole="button"
            onPress={() => router.back()}
            style={styles.backButton}
          >
            <Text style={styles.backText}>BACK</Text>
          </Pressable>
        </View>
        <Text style={styles.title}>Outfit Planner</Text>
        <Text style={styles.subtitle}>— Plan your looks, one day at a time</Text>
        {error ? <AuthMessage message={error} /> : null}
        {feedback ? <AuthMessage message={feedback} type="success" /> : null}

        <View style={styles.monthHeader}>
          <Pressable
            accessibilityLabel="Previous month"
            accessibilityRole="button"
            onPress={() => changeMonth(-1)}
            style={styles.monthButton}
          >
            <Text style={styles.monthButtonText}>‹</Text>
          </Pressable>
          <Text style={styles.monthTitle}>
            {displayedMonth.toLocaleDateString(undefined, {
              month: 'long',
              year: 'numeric',
            })}
          </Text>
          <Pressable
            accessibilityLabel="Next month"
            accessibilityRole="button"
            onPress={() => changeMonth(1)}
            style={styles.monthButton}
          >
            <Text style={styles.monthButtonText}>›</Text>
          </Pressable>
        </View>

        <View style={styles.calendar}>
          {['M', 'T', 'W', 'T', 'F', 'S', 'S'].map((day, index) => (
            <Text key={`${day}-${index}`} style={styles.weekdayLabel}>{day}</Text>
          ))}
          {calendarDates.map((date, index) => {
            if (!date) return <View key={`empty-${index}`} style={styles.calendarCell} />;
            const isoDate = toLocalIsoDate(date);
            const selected = isoDate === selectedIsoDate;
            const today = isoDate === todayIsoDate;
            const scheduled = assignmentByDate.has(isoDate);
            return (
              <Pressable
                accessibilityLabel={`${date.toLocaleDateString()}${scheduled ? ', outfit assigned' : ''}`}
                accessibilityRole="button"
                accessibilityState={{ selected }}
                key={isoDate}
                onPress={() => setSelectedDate(date)}
                style={[
                  styles.calendarCell,
                  today && styles.todayCell,
                  selected && styles.selectedCell,
                  today && selected && styles.todaySelectedCell,
                ]}
              >
                <Text
                  style={[
                    styles.calendarDay,
                    today && styles.todayText,
                    selected && styles.selectedText,
                  ]}
                >
                  {date.getDate()}
                </Text>
                {scheduled ? <View style={[styles.assignmentDot, selected && styles.selectedDot]} /> : null}
              </Pressable>
            );
          })}
        </View>

        <View style={styles.selectedDateHeader}>
          <View>
            <Text style={styles.sectionEyebrow}>SELECTED DATE</Text>
            <Text style={styles.selectedDateTitle}>
              {selectedDate.toLocaleDateString(undefined, {
                weekday: 'long',
                month: 'long',
                day: 'numeric',
                year: 'numeric',
              })}
            </Text>
          </View>
          {selectedIsoDate === todayIsoDate ? (
            <Text style={styles.todayBadge}>TODAY</Text>
          ) : null}
        </View>

        {selectedAssignment && selectedOutfit ? (
          <View style={styles.outfitCard}>
            <Pressable
              onPress={() => router.push({
                pathname: '/outfit/[outfitId]',
                params: { outfitId: String(selectedOutfit.OutfitId) },
              })}
            >
              <Text style={styles.outfitTitle}>
                {selectedOutfit.OutfitName || 'Saved outfit'}
              </Text>
              <Text style={styles.outfitMeta}>
                {selectedOutfit.PieceCount} clothing items · Tap to view details
              </Text>
              <View style={styles.previewRow}>
                {token ? selectedOutfit.Items.slice(0, 5).map((item) => (
                  <AuthenticatedClothingImage
                    key={item.ItemId}
                    item={item}
                    token={token}
                    style={styles.previewImage}
                  />
                )) : null}
              </View>
            </Pressable>
            {selectedLaundryItems.length > 0 ? (
              <View accessibilityRole="alert" style={styles.laundryWarning}>
                <Text style={styles.laundryWarningText}>
                  This planned outfit contains {selectedLaundryItems.length}{' '}
                  item{selectedLaundryItems.length === 1 ? '' : 's'} currently
                  In Laundry. Mark them Available in your wardrobe before wearing
                  this look.
                </Text>
              </View>
            ) : null}
            <View style={styles.assignmentActions}>
              <Pressable
                disabled={saving}
                onPress={() => {
                  setPickerOutfitId(selectedOutfit.OutfitId);
                  setPickerOpen(true);
                }}
                style={styles.secondaryButton}
              >
                <Text style={styles.secondaryButtonText}>CHANGE OUTFIT</Text>
              </Pressable>
              <Pressable
                disabled={saving}
                onPress={() => void deleteAssignment()}
                style={styles.removeButton}
              >
                <Text style={styles.removeButtonText}>REMOVE</Text>
              </Pressable>
            </View>
          </View>
        ) : (
          <View style={styles.emptyCard}>
            <Text style={styles.emptyTitle}>No outfit planned for this date</Text>
            <Text style={styles.emptyDescription}>
              Choose a saved outfit to add it to your calendar.
            </Text>
            <Pressable
              disabled={outfits.length === 0 || saving}
              onPress={() => {
                setPickerOutfitId(null);
                setPickerOpen(true);
              }}
              style={[
                styles.primaryButton,
                (outfits.length === 0 || saving) && styles.disabledButton,
              ]}
            >
              <Text style={styles.primaryButtonText}>
                {outfits.length === 0 ? 'SAVE AN OUTFIT FIRST' : 'ASSIGN OUTFIT'}
              </Text>
            </Pressable>
          </View>
        )}

        <View style={styles.calendarHint}>
          <View style={styles.legendDot} />
          <View style={styles.calendarHintCopy}>
            <Text style={styles.calendarHintTitle}>Your planned days</Text>
            <Text style={styles.calendarHintText}>
              Dates marked with a dot have a saved outfit.
            </Text>
            <Text style={styles.calendarHintNote}>
              Local reminders are scheduled for 8:00 AM.
            </Text>
          </View>
        </View>
      </ScrollView>

      <Modal
        animationType="fade"
        onRequestClose={() => setPickerOpen(false)}
        transparent
        visible={pickerOpen}
      >
        <View style={styles.modalBackdrop}>
          <View style={styles.modalCard}>
            <Text style={styles.modalTitle}>Choose a saved outfit</Text>
            {outfits.length === 0 ? (
              <Text style={styles.emptyDescription}>Save an outfit before scheduling it.</Text>
            ) : (
              <ScrollView style={styles.modalList}>
                {outfits.map((outfit) => (
                  <Pressable
                    accessibilityRole="button"
                    accessibilityState={{ selected: pickerOutfitId === outfit.OutfitId }}
                    key={outfit.OutfitId}
                    onPress={() => setPickerOutfitId(outfit.OutfitId)}
                    style={[
                      styles.modalOutfit,
                      pickerOutfitId === outfit.OutfitId && styles.modalOutfitSelected,
                    ]}
                  >
                    <Text style={styles.modalOutfitText}>
                      {outfit.OutfitName || `Outfit ${outfit.OutfitId}`}
                    </Text>
                    <Text style={styles.modalOutfitMeta}>
                      {outfit.PieceCount} clothing items
                    </Text>
                    {outfit.Items.some((item) => item.IsInLaundry) ? (
                      <Text style={styles.modalLaundryWarning}>
                        Includes items In Laundry
                      </Text>
                    ) : null}
                  </Pressable>
                ))}
              </ScrollView>
            )}
            <Pressable
              disabled={saving || pickerOutfitId === null}
              onPress={() => void saveAssignment()}
              style={[
                styles.primaryButton,
                (saving || pickerOutfitId === null) && styles.disabledButton,
              ]}
            >
              <Text style={styles.primaryButtonText}>
                {saving ? 'SAVING...' : 'SAVE ASSIGNMENT'}
              </Text>
            </Pressable>
            <Pressable onPress={() => setPickerOpen(false)} style={styles.cancelButton}>
              <Text style={styles.cancelButtonText}>CANCEL</Text>
            </Pressable>
          </View>
        </View>
      </Modal>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: { flex: 1, backgroundColor: authPalette.background },
  center: { alignItems: 'center', flex: 1, justifyContent: 'center' },
  content: { padding: 22, paddingBottom: 48 },
  header: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 26,
  },
  backButton: {
    borderColor: authPalette.border,
    borderRadius: 9,
    borderWidth: 1,
    paddingHorizontal: 10,
    paddingVertical: 9,
  },
  backText: {
    color: authPalette.charcoal,
    fontSize: 9,
    fontWeight: '600',
    letterSpacing: 0.8,
  },
  logo: {
    color: authPalette.charcoal,
    fontSize: 22,
    fontWeight: '600',
    letterSpacing: -1,
  },
  title: {
    color: authPalette.coffee,
    fontSize: 30,
    fontWeight: '500',
    marginBottom: 0,
  },
  subtitle: {
    color: authPalette.sage,
    fontSize: 16,
    fontWeight: '600',
    marginBottom: 16,
    marginTop: 3,
  },
  monthHeader: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between', marginBottom: 14 },
  monthButton: { alignItems: 'center', backgroundColor: authPalette.white, borderColor: authPalette.border, borderRadius: 22, borderWidth: 1, height: 44, justifyContent: 'center', width: 44 },
  monthButtonText: { color: authPalette.coffee, fontSize: 28, lineHeight: 32 },
  monthTitle: { color: authPalette.coffee, fontSize: 20, fontWeight: '700' },
  calendar: { backgroundColor: authPalette.white, borderColor: authPalette.border, borderRadius: 16, borderWidth: 1, flexDirection: 'row', flexWrap: 'wrap', padding: 8 },
  weekdayLabel: { color: authPalette.muted, fontSize: 12, fontWeight: '700', paddingVertical: 10, textAlign: 'center', width: '14.2857%' },
  calendarCell: { alignItems: 'center', borderColor: 'transparent', borderRadius: 22, borderWidth: 1, height: 46, justifyContent: 'center', marginBottom: 2, width: '14.2857%' },
  todayCell: { borderColor: authPalette.sage },
  selectedCell: { backgroundColor: authPalette.coffee, borderColor: authPalette.coffee },
  todaySelectedCell: { borderColor: authPalette.sage, borderWidth: 2 },
  calendarDay: { color: authPalette.coffee, fontSize: 14 },
  todayText: { fontWeight: '700' },
  selectedText: { color: authPalette.white, fontWeight: '700' },
  assignmentDot: { backgroundColor: authPalette.sage, borderRadius: 3, height: 5, marginTop: 2, width: 5 },
  selectedDot: { backgroundColor: authPalette.butter },
  selectedDateHeader: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between', marginBottom: 12, marginTop: 24 },
  sectionEyebrow: { color: authPalette.sage, fontSize: 10, fontWeight: '700', letterSpacing: 1.4 },
  selectedDateTitle: { color: authPalette.coffee, fontSize: 23, fontWeight: '700', marginTop: 5 },
  todayBadge: { backgroundColor: authPalette.butter, borderRadius: 12, color: authPalette.coffee, fontSize: 10, fontWeight: '700', overflow: 'hidden', paddingHorizontal: 10, paddingVertical: 6 },
  outfitCard: { backgroundColor: authPalette.white, borderColor: authPalette.sage, borderRadius: 14, borderWidth: 1, padding: 14 },
  outfitTitle: { color: authPalette.coffee, fontSize: 18, fontWeight: '700' },
  outfitMeta: { color: authPalette.muted, fontSize: 12, marginTop: 4 },
  laundryWarning: {
    backgroundColor: authPalette.warningBackground,
    borderColor: authPalette.warning,
    borderRadius: 10,
    borderWidth: 1,
    marginTop: 12,
    padding: 12,
  },
  laundryWarningText: { color: authPalette.warning, fontSize: 13, lineHeight: 19 },
  previewRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 7, marginTop: 12 },
  previewImage: { borderRadius: 8, height: 62, width: 62 },
  assignmentActions: { flexDirection: 'row', gap: 10, marginTop: 14 },
  secondaryButton: { alignItems: 'center', borderColor: authPalette.coffee, borderRadius: 8, borderWidth: 1, flex: 1, paddingVertical: 12 },
  secondaryButtonText: { color: authPalette.coffee, fontSize: 10, fontWeight: '700', letterSpacing: 0.8 },
  removeButton: { alignItems: 'center', borderColor: authPalette.errorBorder, borderRadius: 8, borderWidth: 1, justifyContent: 'center', paddingHorizontal: 14 },
  removeButtonText: { color: authPalette.error, fontSize: 10, fontWeight: '700' },
  emptyCard: { backgroundColor: authPalette.softSurface, borderColor: authPalette.border, borderRadius: 14, borderWidth: 1, padding: 16 },
  emptyTitle: { color: authPalette.coffee, fontSize: 16, fontWeight: '700' },
  emptyDescription: { color: authPalette.muted, fontSize: 13, lineHeight: 20, marginTop: 6 },
  primaryButton: { alignItems: 'center', backgroundColor: authPalette.coffee, borderRadius: 9, marginTop: 14, paddingVertical: 13 },
  primaryButtonText: { color: authPalette.white, fontSize: 11, fontWeight: '700', letterSpacing: 1 },
  disabledButton: { opacity: 0.5 },
  calendarHint: {
    alignItems: 'flex-start',
    backgroundColor: authPalette.softSurface,
    borderColor: authPalette.border,
    borderRadius: 14,
    borderWidth: 1,
    flexDirection: 'row',
    gap: 12,
    marginTop: 18,
    padding: 14,
  },
  legendDot: {
    backgroundColor: authPalette.sage,
    borderColor: authPalette.white,
    borderRadius: 6,
    borderWidth: 2,
    height: 12,
    marginTop: 4,
    width: 12,
  },
  calendarHintCopy: { flex: 1 },
  calendarHintTitle: {
    color: authPalette.coffee,
    fontSize: 14,
    fontWeight: '700',
  },
  calendarHintText: {
    color: authPalette.coffee,
    fontSize: 13,
    lineHeight: 19,
    marginTop: 3,
  },
  calendarHintNote: {
    color: authPalette.muted,
    fontSize: 11,
    lineHeight: 16,
    marginTop: 5,
  },
  modalBackdrop: { backgroundColor: authPalette.overlay, flex: 1, justifyContent: 'center', padding: 20 },
  modalCard: { backgroundColor: authPalette.white, borderRadius: 16, maxHeight: '75%', padding: 18 },
  modalTitle: { color: authPalette.coffee, fontSize: 20, fontWeight: '700', marginBottom: 12 },
  modalList: { maxHeight: 360 },
  modalOutfit: { borderColor: authPalette.border, borderRadius: 10, borderWidth: 1, marginBottom: 8, padding: 12 },
  modalOutfitSelected: { backgroundColor: authPalette.butter, borderColor: authPalette.sage },
  modalOutfitText: { color: authPalette.coffee, fontWeight: '600' },
  modalOutfitMeta: { color: authPalette.muted, fontSize: 11, marginTop: 4 },
  modalLaundryWarning: {
    color: authPalette.warning,
    fontSize: 11,
    fontWeight: '600',
    marginTop: 6,
  },
  cancelButton: { alignItems: 'center', paddingVertical: 12 },
  cancelButtonText: { color: authPalette.muted, fontSize: 11, fontWeight: '600' },
});
