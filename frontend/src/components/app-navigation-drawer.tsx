import { router, usePathname } from 'expo-router';
import { useState } from 'react';
import {
  ActivityIndicator,
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
  useWindowDimensions,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { authPalette } from '@/components/auth-ui';
import { clearAuthToken, forgetSavedPassword } from '@/lib/auth-storage';

const NAVIGATION_ITEMS = [
  { label: 'My Wardrobe', path: '/wardrobe' },
  { label: 'My Outfits', path: '/outfits' },
  { label: 'Suggestions', path: '/suggestions' },
  { label: 'Inspiration', path: '/inspiration' },
  { label: 'Outfit Planner', path: '/planner' },
] as const;

export function AppNavigationDrawer() {
  const pathname = usePathname();
  const { width } = useWindowDimensions();
  const [open, setOpen] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);
  const [error, setError] = useState('');
  const isOutfitFlow =
    pathname === '/outfits' ||
    pathname === '/outfit-builder' ||
    pathname === '/generated-outfits' ||
    pathname.startsWith('/outfit/');

  async function logout(): Promise<void> {
    setLoggingOut(true);
    setError('');
    try {
      await clearAuthToken();
      await forgetSavedPassword();
      setOpen(false);
      router.replace('/');
    } catch (logoutError) {
      setError(
        logoutError instanceof Error
          ? logoutError.message
          : 'Could not log out. Please try again.'
      );
    } finally {
      setLoggingOut(false);
    }
  }

  return (
    <>
      <Pressable
        accessibilityLabel="Open navigation menu"
        accessibilityRole="button"
        onPress={() => setOpen(true)}
        style={styles.menuButton}
      >
        <Text style={styles.menuIcon}>☰</Text>
      </Pressable>
      <Modal
        animationType="fade"
        onRequestClose={() => setOpen(false)}
        statusBarTranslucent
        transparent
        visible={open}
      >
        <View style={styles.overlay}>
          <Pressable
            accessibilityLabel="Close navigation menu"
            onPress={() => setOpen(false)}
            style={StyleSheet.absoluteFill}
          />
          <SafeAreaView
            style={[styles.drawer, { width: Math.min(width * 0.84, 340) }]}
          >
            <View style={styles.drawerHeader}>
              <View>
                <Text style={styles.logo}>stylista.</Text>
                <Text style={styles.tagline}>YOUR PERSONAL STYLE SPACE</Text>
              </View>
              <Pressable
                accessibilityLabel="Close navigation menu"
                accessibilityRole="button"
                onPress={() => setOpen(false)}
                style={styles.closeButton}
              >
                <Text style={styles.closeText}>×</Text>
              </Pressable>
            </View>
            <ScrollView contentContainerStyle={styles.items}>
              {NAVIGATION_ITEMS.map((item) => {
                const selected = item.path === '/outfits'
                  ? isOutfitFlow
                  : pathname === item.path;
                return (
                  <Pressable
                    accessibilityRole="button"
                    accessibilityState={{ selected }}
                    key={item.label}
                    onPress={() => {
                      setOpen(false);
                      router.push(item.path);
                    }}
                    style={[
                      styles.navigationItem,
                      selected && styles.navigationItemSelected,
                    ]}
                  >
                    <Text
                      style={[
                        styles.navigationText,
                        selected && styles.navigationTextSelected,
                      ]}
                    >
                      {item.label}
                    </Text>
                    <Text style={styles.navigationArrow}>›</Text>
                  </Pressable>
                );
              })}
            </ScrollView>
            {error ? (
              <Text accessibilityRole="alert" style={styles.error}>
                {error}
              </Text>
            ) : null}
            <Pressable
              accessibilityRole="button"
              disabled={loggingOut}
              onPress={() => void logout()}
              style={styles.logoutButton}
            >
              {loggingOut ? (
                <ActivityIndicator color={authPalette.coffee} />
              ) : (
                <Text style={styles.logoutText}>LOG OUT</Text>
              )}
            </Pressable>
          </SafeAreaView>
        </View>
      </Modal>
    </>
  );
}

const styles = StyleSheet.create({
  overlay: {
    backgroundColor: 'rgba(71, 56, 53, 0.35)',
    flex: 1,
    flexDirection: 'row',
  },
  drawer: {
    backgroundColor: authPalette.background,
    flex: 1,
    paddingHorizontal: 22,
    paddingTop: 16,
  },
  menuButton: {
    alignItems: 'center',
    borderColor: authPalette.border,
    borderRadius: 10,
    borderWidth: 1,
    height: 40,
    justifyContent: 'center',
    width: 42,
  },
  menuIcon: {
    color: authPalette.charcoal,
    fontSize: 20,
  },
  drawerHeader: {
    alignItems: 'center',
    borderBottomColor: authPalette.border,
    borderBottomWidth: 1,
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingBottom: 22,
  },
  logo: {
    color: authPalette.charcoal,
    fontSize: 26,
    fontWeight: '600',
    letterSpacing: -1,
  },
  tagline: {
    color: authPalette.sage,
    fontSize: 12,
    fontWeight: '600',
    letterSpacing: 1,
    marginTop: 5,
  },
  closeButton: {
    alignItems: 'center',
    backgroundColor: authPalette.butter,
    borderRadius: 18,
    height: 36,
    justifyContent: 'center',
    width: 36,
  },
  closeText: {
    color: authPalette.charcoal,
    fontSize: 25,
    lineHeight: 28,
  },
  items: {
    gap: 7,
    paddingTop: 22,
  },
  navigationItem: {
    alignItems: 'center',
    borderRadius: 11,
    flexDirection: 'row',
    justifyContent: 'space-between',
    minHeight: 50,
    paddingHorizontal: 14,
  },
  navigationItemSelected: {
    backgroundColor: authPalette.butter,
  },
  navigationText: {
    color: authPalette.charcoal,
    fontSize: 15,
  },
  navigationTextSelected: {
    color: authPalette.coffee,
    fontWeight: '600',
  },
  navigationArrow: {
    color: authPalette.muted,
    fontSize: 22,
  },
  error: {
    color: authPalette.error,
    fontSize: 12,
    marginBottom: 10,
  },
  logoutButton: {
    alignItems: 'center',
    borderColor: authPalette.coffee,
    borderRadius: 10,
    borderWidth: 1,
    justifyContent: 'center',
    marginBottom: 12,
    minHeight: 48,
  },
  logoutText: {
    color: authPalette.coffee,
    fontSize: 11,
    fontWeight: '600',
    letterSpacing: 1.2,
  },
});
