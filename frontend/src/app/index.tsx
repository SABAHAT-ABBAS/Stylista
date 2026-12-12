
import React from 'react';
import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  StatusBar,
  Pressable,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { router } from 'expo-router';

import { authPalette } from '@/components/auth-ui';

export default function WelcomeScreen() {
  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="dark-content" />

      <View style={styles.topSection}>
        <Text style={styles.logo}>stylista.</Text>
        <Text style={styles.tagline}>YOUR STYLE, REIMAGINED.</Text>
      </View>

      <View style={styles.heroSection}>
        <Text style={styles.eyebrow}>
          DISCOVER YOUR PERSONAL STYLE
        </Text>

        <Text style={styles.heading}>
          Your wardrobe,{'\n'}
          <Text style={styles.italic}>your world.</Text>
        </Text>

        <View style={styles.visual}>
          <Text style={styles.visualEmoji}>👚</Text>
          <Text style={styles.visualEmoji}>👖</Text>
          <Text style={styles.visualEmoji}>👟</Text>
          <Text style={styles.visualEmoji}>👜</Text>
        </View>
      </View>

      <View style={styles.bottomSection}>
        <TouchableOpacity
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
          <Text style={styles.loginText}>Already have an account? Log in</Text>
        </Pressable>

        <Text style={styles.footer}>
          STYLE BEGINS WITH WHAT YOU HAVE.
        </Text>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: authPalette.background,
    paddingHorizontal: 28,
  },
  topSection: {
    paddingTop: 20,
  },
  logo: {
    fontSize: 32,
    fontWeight: '600',
    color: authPalette.charcoal,
    letterSpacing: -1.5,
  },
  tagline: {
    fontSize: 13,
    letterSpacing: 3,
    color: authPalette.sage,
    marginTop: 5,
  },
  heroSection: {
    flex: 1,
    justifyContent: 'center',
  },
  eyebrow: {
    fontSize: 12,
    letterSpacing: 2,
    color: authPalette.coffee,
    marginBottom: 18,
  },
  heading: {
    fontSize: 46,
    lineHeight: 55,
    fontWeight: '600',
    color: authPalette.coffee,
  },
  italic: {
    color: authPalette.coffee,
    fontStyle: 'italic',
    fontWeight: '600',
  },
  visual: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    backgroundColor: authPalette.butter,
    padding: 22,
    borderRadius: 20,
    marginTop: 30,
  },
  visualEmoji: {
    fontSize: 35,
  },
  bottomSection: {
    paddingBottom: 35,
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
