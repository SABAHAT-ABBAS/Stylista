import { DarkTheme, DefaultTheme, Stack, ThemeProvider, router } from 'expo-router';
import * as SplashScreen from 'expo-splash-screen';
import { useColorScheme } from 'react-native';
import { useEffect, useState } from 'react';

import { AnimatedSplashOverlay } from '@/components/animated-icon';
import { getCurrentUser } from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';

SplashScreen.preventAutoHideAsync();

export default function RootLayout() {
  const colorScheme = useColorScheme();

  const [sessionChecked, setSessionChecked] = useState(false);

  useEffect(() => {
    let active = true;

    async function checkSession() {
      try {
        const token = await getAuthToken();

        if (token) {
          await getCurrentUser(token);
          if (active) {
            router.replace('/dashboard');
          }
        }
      } catch {
        await clearAuthToken();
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
    if (sessionChecked) {
      void SplashScreen.hideAsync();
    }
  }, [sessionChecked]);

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
