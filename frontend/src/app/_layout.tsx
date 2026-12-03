import { DarkTheme, DefaultTheme, Stack, ThemeProvider, router } from 'expo-router';
import * as SplashScreen from 'expo-splash-screen';
import { useColorScheme } from 'react-native';
import { useEffect, useState } from 'react';

import { AnimatedSplashOverlay } from '@/components/animated-icon';
import { ApiError, getCurrentUser } from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';

void SplashScreen.preventAutoHideAsync().catch(() => undefined);

export default function RootLayout() {
  const colorScheme = useColorScheme();

  const [sessionChecked, setSessionChecked] = useState(false);
  const [hasValidSession, setHasValidSession] = useState(false);

  useEffect(() => {
    let active = true;

    async function checkSession() {
      try {
        const token = await getAuthToken();

        if (token) {
          await getCurrentUser(token);
          if (active) {
            setHasValidSession(true);
          }
        }
      } catch (sessionError) {
        if (sessionError instanceof ApiError && sessionError.status === 401) {
          await clearAuthToken().catch(() => undefined);
        }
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

  if (!sessionChecked) {
    return <AnimatedSplashOverlay />;
  }

  return (
    <ThemeProvider value={colorScheme === 'dark' ? DarkTheme : DefaultTheme}>
      <AnimatedSplashOverlay />
      <Stack screenOptions={{ headerShown: false }} />
    </ThemeProvider>
  );
}
