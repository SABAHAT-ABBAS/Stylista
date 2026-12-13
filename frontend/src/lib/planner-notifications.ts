import * as SecureStore from 'expo-secure-store';
import { Platform } from 'react-native';

import type { PlannerDateAssignment } from '@/lib/api';

type ReminderRecord = {
  notificationId: string;
  assignmentId: number;
  outfitId: number;
};

type ReminderRegistry = Record<string, ReminderRecord>;

export type ReminderResult = 'scheduled' | 'disabled' | 'past' | 'unavailable';

function registryKey(userId: number): string {
  return `stylista_planner_reminders_${userId}`;
}

function localDateAtEight(dateString: string): Date {
  const [year, month, day] = dateString.split('-').map(Number);
  return new Date(year, month - 1, day, 8, 0, 0, 0);
}

async function readRegistry(userId: number): Promise<ReminderRegistry> {
  const stored = await SecureStore.getItemAsync(registryKey(userId));
  if (!stored) return {};
  const parsed: unknown = JSON.parse(stored);
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new Error('Stored outfit reminder data is invalid.');
  }
  return parsed as ReminderRegistry;
}

async function writeRegistry(userId: number, registry: ReminderRegistry): Promise<void> {
  await SecureStore.setItemAsync(registryKey(userId), JSON.stringify(registry));
}

async function cancelScheduledForDate(userId: number, date: string): Promise<void> {
  if (Platform.OS === 'web') return;
  const Notifications = await import('expo-notifications');
  const registry = await readRegistry(userId);
  const saved = registry[date];
  if (saved) {
    await Notifications.cancelScheduledNotificationAsync(saved.notificationId);
    delete registry[date];
    await writeRegistry(userId, registry);
  }

  const pending = await Notifications.getAllScheduledNotificationsAsync();
  const matching = pending.filter((notification) => {
    const data = notification.content.data as Record<string, unknown> | undefined;
    return data?.reminderType === 'outfit'
      && Number(data.userId) === userId
      && data.assignedDate === date;
  });
  for (const notification of matching) {
    if (notification.identifier !== saved?.notificationId) {
      await Notifications.cancelScheduledNotificationAsync(notification.identifier);
    }
  }
}

export async function scheduleOutfitReminder(input: {
  userId: number;
  assignment: PlannerDateAssignment;
  outfitId: number;
}): Promise<ReminderResult> {
  const date = input.assignment.AssignedDate.slice(0, 10);
  await cancelScheduledForDate(input.userId, date);
  if (Platform.OS === 'web') return 'unavailable';

  const triggerDate = localDateAtEight(date);
  if (triggerDate.getTime() <= Date.now()) return 'past';

  const Notifications = await import('expo-notifications');
  if (Platform.OS === 'android') {
    await Notifications.setNotificationChannelAsync('outfit-reminders', {
      name: 'Outfit reminders',
      importance: Notifications.AndroidImportance.DEFAULT,
    });
  }

  const existing = await Notifications.getPermissionsAsync();
  const permissions = existing.status === 'granted'
    ? existing
    : await Notifications.requestPermissionsAsync({
      ios: {
        allowAlert: true,
        allowBadge: false,
        allowSound: true,
      },
    });
  const iosStatus = permissions.ios?.status;
  const allowedOnIos = Platform.OS === 'ios'
    && (
      iosStatus === Notifications.IosAuthorizationStatus.AUTHORIZED
      || iosStatus === Notifications.IosAuthorizationStatus.PROVISIONAL
      || iosStatus === Notifications.IosAuthorizationStatus.EPHEMERAL
    );
  if (permissions.status !== 'granted' && !allowedOnIos) return 'disabled';

  const notificationId = await Notifications.scheduleNotificationAsync({
    content: {
      title: 'Your Outfit for Today',
      body: 'Your planned outfit for today is ready. Open Stylista to view it.',
      data: {
        reminderType: 'outfit',
        userId: input.userId,
        assignmentId: input.assignment.AssignmentId,
        outfitId: input.outfitId,
        assignedDate: date,
      },
    },
    trigger: {
      type: Notifications.SchedulableTriggerInputTypes.DATE,
      date: triggerDate,
      ...(Platform.OS === 'android' ? { channelId: 'outfit-reminders' } : {}),
    },
  });

  try {
    const registry = await readRegistry(input.userId);
    registry[date] = {
      notificationId,
      assignmentId: input.assignment.AssignmentId,
      outfitId: input.outfitId,
    };
    await writeRegistry(input.userId, registry);
  } catch (error) {
    await Notifications.cancelScheduledNotificationAsync(notificationId);
    throw error;
  }
  return 'scheduled';
}

export async function cancelOutfitReminder(
  userId: number,
  assignedDate: string,
): Promise<void> {
  await cancelScheduledForDate(userId, assignedDate.slice(0, 10));
}

export async function reconcileOutfitReminders(
  userId: number,
  assignments: PlannerDateAssignment[],
): Promise<void> {
  if (Platform.OS === 'web') return;
  const registry = await readRegistry(userId);
  const assignmentByDate = new Map(
    assignments.map((assignment) => [
      assignment.AssignedDate.slice(0, 10),
      assignment,
    ]),
  );
  for (const [date, reminder] of Object.entries(registry)) {
    const assignment = assignmentByDate.get(date);
    if (
      !assignment
      || assignment.AssignmentId !== reminder.assignmentId
      || assignment.OutfitId !== reminder.outfitId
      || localDateAtEight(date).getTime() <= Date.now()
    ) {
      await cancelScheduledForDate(userId, date);
    }
  }
}
