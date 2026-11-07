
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

        <Text style={styles.description}>
          A little inspiration, a little creativity,
          and endless possibilities with the clothes
          you already own.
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
    backgroundColor: '#FAF7F2',
    paddingHorizontal: 28,
  },
  topSection: {
    paddingTop: 20,
  },
  logo: {
    fontSize: 32,
    fontWeight: '600',
    color: '#292725',
    letterSpacing: -1.5,
  },
  tagline: {
    fontSize: 9,
    letterSpacing: 3,
    color: '#A18B82',
    marginTop: 5,
  },
  heroSection: {
    flex: 1,
    justifyContent: 'center',
  },
  eyebrow: {
    fontSize: 10,
    letterSpacing: 2,
    color: '#B17F80',
    marginBottom: 18,
  },
  heading: {
    fontSize: 46,
    lineHeight: 55,
    fontWeight: '400',
    color: '#292725',
  },
  italic: {
    color: '#B78383',
    fontStyle: 'italic',
  },
  description: {
    fontSize: 14,
    lineHeight: 24,
    color: '#827B74',
    marginTop: 20,
    maxWidth: 290,
  },
  visual: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    backgroundColor: '#F0E8DF',
    padding: 22,
    borderRadius: 20,
    marginTop: 35,
  },
  visualEmoji: {
    fontSize: 35,
  },
  bottomSection: {
    paddingBottom: 25,
  },
  button: {
    backgroundColor: '#292725',
    paddingVertical: 19,
    paddingHorizontal: 22,
    borderRadius: 8,
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  buttonText: {
    color: '#FFFFFF',
    fontSize: 12,
    letterSpacing: 2,
    fontWeight: '600',
  },
  loginButton: {
    alignItems: 'center',
    paddingVertical: 16,
  },
  loginText: {
    color: '#827B74',
    fontSize: 13,
  },
  arrow: {
    color: '#FFFFFF',
    fontSize: 22,
  },
  footer: {
    textAlign: 'center',
    fontSize: 9,
    letterSpacing: 2,
    color: '#A18B82',
    marginTop: 22,
  },
});
