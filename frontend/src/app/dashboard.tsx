import { router } from 'expo-router';
import { useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Pressable,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { AppNavigationDrawer } from '@/components/app-navigation-drawer';
import { AuthMessage, authPalette } from '@/components/auth-ui';
import { ApiError, getApiErrorMessage, getCurrentUser } from '@/lib/api';
import { clearAuthToken, getAuthToken } from '@/lib/auth-storage';

interface DashboardUser {
  FullName: string;
  Email: string;
}

export default function DashboardScreen() {
  const [user, setUser] = useState<DashboardUser | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  async function retrieveUser(): Promise<DashboardUser | null> {
    const token = await getAuthToken();

    if (!token) {
      router.replace('/login');
      return null;
    }

    try {
      return await getCurrentUser(token);
    } catch (requestError) {
      if (requestError instanceof ApiError && requestError.status === 401) {
        await clearAuthToken();
        router.replace('/login');
        return null;
      }

      throw requestError;
    }
  }

  useEffect(() => {
    let active = true;

    void retrieveUser()
      .then((currentUser) => {
        if (active && currentUser) {
          setUser(currentUser);
        }
      })
      .catch((requestError: unknown) => {
        if (active) {
          setError(getApiErrorMessage(requestError));
        }
      })
      .finally(() => {
        if (active) {
          setLoading(false);
        }
      });

    return () => {
      active = false;
    };
  }, []);

  async function handleRetry() {
    setError('');
    setLoading(true);

    try {
      const currentUser = await retrieveUser();
      if (currentUser) {
        setUser(currentUser);
      }
    } catch (requestError) {
      setError(getApiErrorMessage(requestError));
    } finally {
      setLoading(false);
    }
  }

  async function handleLogout() {
    setError('');

    try {
      await clearAuthToken();
      router.replace('/');
    } catch (storageError) {
      setError(getApiErrorMessage(storageError));
    }
  }

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.content}>
        <View style={styles.topBar}>
          <AppNavigationDrawer />
          <Text style={styles.logo}>stylista.</Text>
          <View style={styles.headerSpacer} />
        </View>
        <Text style={styles.eyebrow}>YOUR PERSONAL STYLE SPACE</Text>

        {loading ? (
          <View style={styles.loading}>
            <ActivityIndicator color={authPalette.coffee} size="large" />
            <Text style={styles.loadingText}>Checking your session...</Text>
          </View>
        ) : (
          <>
            <Text style={styles.title}>
              {user ? `Welcome, ${user.FullName}.` : 'Your style, your way.'}
            </Text>
            {user ? <Text style={styles.email}>{user.Email}</Text> : null}
            <AuthMessage message={error} />
            {error ? (
              <Pressable
                accessibilityRole="button"
                onPress={() => void handleRetry()}
                style={styles.secondaryButton}
              >
                <Text style={styles.secondaryButtonText}>TRY AGAIN</Text>
              </Pressable>
            ) : null}
            <Pressable
              accessibilityRole="button"
              onPress={() => router.push('/wardrobe')}
              style={styles.secondaryButton}
            >
              <Text style={styles.secondaryButtonText}>
                OPEN DIGITAL WARDROBE
              </Text>
            </Pressable>
            <Pressable
              accessibilityRole="button"
              onPress={() => router.push('/outfit-builder')}
              style={styles.secondaryButton}
            >
              <Text style={styles.secondaryButtonText}>CREATE AN OUTFIT</Text>
            </Pressable>
            <Pressable
              accessibilityRole="button"
              onPress={() => router.push('/outfits')}
              style={styles.secondaryButton}
            >
              <Text style={styles.secondaryButtonText}>MY OUTFITS</Text>
            </Pressable>
          </>
        )}

        {!loading ? (
          <Pressable
            accessibilityRole="button"
            onPress={() => void handleLogout()}
            style={styles.logoutButton}
          >
            <Text style={styles.logoutText}>LOG OUT</Text>
          </Pressable>
        ) : null}
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    backgroundColor: authPalette.background,
    flex: 1,
  },
  content: {
    flex: 1,
    justifyContent: 'center',
    paddingHorizontal: 28,
  },
  logo: {
    color: authPalette.charcoal,
    fontSize: 32,
    fontWeight: '600',
    letterSpacing: -1.5,
    marginBottom: 36,
  },
  topBar: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  headerSpacer: {
    width: 42,
  },
  eyebrow: {
    color: authPalette.coffee,
    fontSize: 10,
    letterSpacing: 2,
    marginBottom: 14,
  },
  title: {
    color: authPalette.charcoal,
    fontSize: 34,
    fontWeight: '400',
    lineHeight: 43,
  },
  email: {
    color: authPalette.muted,
    fontSize: 14,
    marginTop: 12,
  },
  loading: {
    alignItems: 'flex-start',
    gap: 16,
  },
  loadingText: {
    color: authPalette.muted,
    fontSize: 14,
  },
  secondaryButton: {
    alignItems: 'center',
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    justifyContent: 'center',
    minHeight: 50,
    marginTop: 14,
  },
  secondaryButtonText: {
    color: authPalette.charcoal,
    fontSize: 12,
    fontWeight: '600',
    letterSpacing: 1.5,
    textAlign: 'center',
  },
  logoutButton: {
    alignItems: 'center',
    backgroundColor: authPalette.charcoal,
    borderRadius: 10,
    justifyContent: 'center',
    minHeight: 54,
    marginTop: 38,
  },
  logoutText: {
    color: authPalette.white,
    fontSize: 12,
    fontWeight: '600',
    letterSpacing: 2,
  },
});
