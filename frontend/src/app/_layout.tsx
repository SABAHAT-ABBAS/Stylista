import { DefaultTheme, Stack, ThemeProvider, router } from 'expo-router';
import * as SplashScreen from 'expo-splash-screen';
import { useEffect, useState } from 'react';
import { Platform } from 'react-native';

import { AnimatedSplashOverlay } from '@/components/animated-icon';
import { StylistaColors } from '@/constants/theme';
import { ApiError, getCurrentUser, loginUser } from '@/lib/api';
import {
  clearAuthToken,
  getAuthToken,
  getSavedCredentials,
  saveAuthToken,
} from '@/lib/auth-storage';

void SplashScreen.preventAutoHideAsync().catch(() => undefined);

const stylistaNavigationTheme = {
  ...DefaultTheme,
  colors: {
    ...DefaultTheme.colors,
    primary: StylistaColors.coffeeBean,
    background: StylistaColors.background,
    card: StylistaColors.surface,
    text: StylistaColors.coffeeBean,
    border: StylistaColors.border,
    notification: StylistaColors.sageGreen,
  },
};

export default function RootLayout() {
  const [sessionChecked, setSessionChecked] = useState(false);
  const [hasValidSession, setHasValidSession] = useState(false);

  useEffect(() => {
    if (Platform.OS === 'web') return;
    let active = true;
    void import('expo-notifications').then((Notifications) => {
      if (!active) return;
      Notifications.setNotificationHandler({
        handleNotification: async () => ({
          shouldPlaySound: true,
          shouldSetBadge: false,
          shouldShowBanner: true,
          shouldShowList: true,
        }),
      });
    }).catch((error: unknown) => {
      console.error('Could not configure outfit reminder presentation.', error);
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;

    async function checkSession() {
      // Sign in again silently with remembered credentials when the saved
      // session is missing or expired.
      async function reLogin(): Promise<boolean> {
        const saved = await getSavedCredentials().catch(() => null);
        if (!saved?.password) {
          return false;
        }
        const response = await loginUser({ Email: saved.email, Password: saved.password });
        await saveAuthToken(response.access_token);
        return true;
      }

      try {
        const token = await getAuthToken();
        let valid = false;
        if (token) {
          try {
            await getCurrentUser(token);
            valid = true;
          } catch (sessionError) {
            if (sessionError instanceof ApiError && sessionError.status === 401) {
              await clearAuthToken().catch(() => undefined);
              valid = await reLogin();
            }
          }
        } else {
          valid = await reLogin();
        }
        if (active && valid) {
          setHasValidSession(true);
        }
      } catch {
        // Offline or wrong saved password: show the login screen.
      } finally {
        if (active) {
          setSessionChecked(true);
        }
      }
    }

    void checkSession();

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!sessionChecked) {
      return;
    }

    void SplashScreen.hideAsync().catch(() => undefined);
    if (hasValidSession) {
      router.replace('/wardrobe');
    }
  }, [hasValidSession, sessionChecked]);

  useEffect(() => {
    if (!sessionChecked || !hasValidSession || Platform.OS === 'web') {
      return;
    }

    let active = true;
    let responseSubscription: { remove: () => void } | undefined;

    void import('expo-notifications').then((Notifications) => {
      if (!active) return;

      async function openPlannerDate(
        notification: import('expo-notifications').Notification,
      ): Promise<void> {
        const data = notification.request.content.data as Record<string, unknown>;
        if (
          data.reminderType !== 'outfit'
          || typeof data.assignedDate !== 'string'
          || typeof data.userId !== 'number'
        ) {
          return;
        }
        try {
          const token = await getAuthToken();
          if (!token) return;
          const user = await getCurrentUser(token);
          if (user.UserId !== data.userId) return;
          router.push({
            pathname: '/planner',
            params: { date: data.assignedDate },
          });
          Notifications.clearLastNotificationResponse();
        } catch (error) {
          console.error('Could not open the outfit reminder destination.', error);
        }
      }

      const lastResponse = Notifications.getLastNotificationResponse();
      if (lastResponse) {
        void openPlannerDate(lastResponse.notification);
      }
      responseSubscription = Notifications.addNotificationResponseReceivedListener(
        (response) => void openPlannerDate(response.notification),
      );
    }).catch((error: unknown) => {
      console.error('Could not initialize outfit reminder navigation.', error);
    });

    return () => {
      active = false;
      responseSubscription?.remove();
    };
  }, [hasValidSession, sessionChecked]);

  if (!sessionChecked) {
    return <AnimatedSplashOverlay />;
  }

  return (
    <ThemeProvider value={stylistaNavigationTheme}>
      <AnimatedSplashOverlay />
      <Stack screenOptions={{ headerShown: false }} />
    </ThemeProvider>
  );
}
