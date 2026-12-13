
import React from 'react';
import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  StatusBar,
  Pressable,
  ScrollView,
} from 'react-native';
import { Image } from 'expo-image';
import { SafeAreaView } from 'react-native-safe-area-context';
import { router } from 'expo-router';

import { authPalette } from '@/components/auth-ui';

export default function WelcomeScreen() {
  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="dark-content" />
      <ScrollView
        bounces={false}
        showsVerticalScrollIndicator={false}
        contentContainerStyle={styles.scrollContent}
      >
        <View style={styles.brandBlock}>
          <Image
            accessibilityLabel="Stylista logo"
            source={require('@/assets/images/stylista-logo-transparent.png')}
            style={styles.logoImage}
            contentFit="contain"
          />
          <Text style={styles.tagline}>YOUR STYLE, REIMAGINED</Text>
        </View>

        <View style={styles.outfitCard}>
          <Image
            accessibilityLabel="A neutral and burgundy outfit flat lay"
            source={require('@/assets/images/stylista-outfit.jpg')}
            style={styles.outfitImage}
            contentFit="fill"
          />
        </View>

        <View style={styles.bottomSection}>
          <Text style={styles.heading}>
            Your Wardrobe,{'\n'}
            <Text style={styles.italic}>Your World.</Text>
          </Text>

          <TouchableOpacity
            accessibilityRole="button"
            activeOpacity={0.88}
            style={styles.button}
            onPress={() => router.push('/register')}
          >
            <Text style={styles.buttonText}>GET STARTED</Text>
            <Text style={styles.arrow}>→</Text>
          </TouchableOpacity>

          <Pressable
            accessibilityRole="button"
            onPress={() => router.push('/login')}
            style={styles.loginButton}
          >
            <Text style={styles.loginText}>
              Already have an account? <Text style={styles.loginLink}>Log in</Text>
            </Text>
          </Pressable>

          <Text style={styles.footer}>
            STYLE BEGINS WITH WHAT YOU HAVE.
          </Text>
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: authPalette.background,
  },
  scrollContent: {
    flex: 1,
    minHeight: 760,
  },
  brandBlock: {
    alignItems: 'center',
    paddingTop: 0,
  },
  logoImage: {
    height: 250,
    width: 260,
    transform: [{ translateY: -8 }],
  },
  tagline: {
    color: authPalette.sage,
    fontSize: 13,
    fontWeight: '700',
    letterSpacing: 3,
    marginTop: -80,
  },
  outfitCard: {
    alignSelf: 'center',
    backgroundColor: authPalette.white,
    borderRadius: 24,
    height: 300,
    marginTop: 18,
    shadowColor: authPalette.coffee,
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.12,
    shadowRadius: 8,
    elevation: 5,
    width: 260,
  },
  outfitImage: {
    height: '100%',
    width: '100%',
    borderRadius: 22,
  },
  heading: {
    color: authPalette.sage,
    fontSize: 48,
    lineHeight: 56,
    fontWeight: '700',
    letterSpacing: 0,
    textAlign: 'left',
    marginBottom: 20,
  },
  italic: {
    color: authPalette.sage,
    fontStyle: 'normal',
    fontWeight: '700',
  },
  bottomSection: {
    marginTop: 'auto',
    paddingBottom: 18,
    paddingHorizontal: 28,
  },
  button: {
    backgroundColor: authPalette.charcoal,
    paddingVertical: 19,
    paddingHorizontal: 22,
    borderRadius: 8,
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  buttonText: {
    color: authPalette.white,
    fontSize: 12,
    letterSpacing: 2,
    fontWeight: '600',
  },
  loginButton: {
    alignItems: 'center',
    paddingVertical: 16,
  },
  loginText: {
    color: authPalette.muted,
    fontSize: 13,
  },
  loginLink: {
    color: authPalette.charcoal,
    fontWeight: '700',
  },
  arrow: {
    color: authPalette.white,
    fontSize: 22,
  },
  footer: {
    textAlign: 'center',
    fontSize: 12,
    letterSpacing: 2,
    color: authPalette.muted,
    marginTop: 22,
  },
});
