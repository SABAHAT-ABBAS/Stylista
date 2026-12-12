import { Link, router } from 'expo-router';
import { useEffect, useState } from 'react';
import { Pressable, StyleSheet, Switch, Text, View } from 'react-native';

import {
  AuthButton,
  AuthField,
  AuthHeading,
  AuthMessage,
  AuthScreen,
  authPalette,
} from '@/components/auth-ui';
import { getApiErrorMessage, loginUser } from '@/lib/api';
import {
  clearSavedCredentials,
  getSavedCredentials,
  saveAuthToken,
  saveCredentials,
} from '@/lib/auth-storage';

const emailPattern = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export default function LoginScreen() {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [emailError, setEmailError] = useState('');
  const [passwordError, setPasswordError] = useState('');
  const [serverError, setServerError] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [rememberMe, setRememberMe] = useState(true);

  useEffect(() => {
    getSavedCredentials()
      .then((saved) => {
        if (saved) {
          setEmail(saved.email);
          if (saved.password) setPassword(saved.password);
        }
      })
      .catch(() => undefined);
  }, []);

  async function handleLogin() {
    const normalizedEmail = email.trim().toLowerCase();
    const nextEmailError = !normalizedEmail
      ? 'Enter your email address.'
      : !emailPattern.test(normalizedEmail)
        ? 'Enter a valid email address.'
        : '';
    const nextPasswordError = password ? '' : 'Enter your password.';

    setEmailError(nextEmailError);
    setPasswordError(nextPasswordError);
    setServerError('');

    if (nextEmailError || nextPasswordError) {
      return;
    }

    setSubmitting(true);

    try {
      const response = await loginUser({
        Email: normalizedEmail,
        Password: password,
      });

      await saveAuthToken(response.access_token);
      if (rememberMe) {
        await saveCredentials(normalizedEmail, password);
      } else {
        await clearSavedCredentials();
      }
      router.replace('/wardrobe');
    } catch (error) {
      setServerError(getApiErrorMessage(error));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <AuthScreen>
      <AuthHeading
        eyebrow="WELCOME BACK"
        title="Log in"
      />

      <AuthField
        label="Email"
        autoCapitalize="none"
        autoComplete="email"
        textContentType="username"
        keyboardType="email-address"
        value={email}
        onChangeText={setEmail}
        error={emailError}
        returnKeyType="next"
      />
      <AuthField
        label="Password"
        autoCapitalize="none"
        autoComplete="current-password"
        textContentType="password"
        secureTextEntry
        value={password}
        onChangeText={setPassword}
        error={passwordError}
        returnKeyType="done"
        onSubmitEditing={() => void handleLogin()}
      />

      <View style={styles.rememberRow}>
        <Text style={styles.footerText}>Remember me on this phone</Text>
        <Switch
          accessibilityLabel="Remember me on this phone"
          onValueChange={setRememberMe}
          trackColor={{ true: authPalette.charcoal }}
          value={rememberMe}
        />
      </View>

      <AuthMessage message={serverError} />
      <AuthButton
        title="LOG IN"
        loading={submitting}
        onPress={() => void handleLogin()}
      />

      <View style={styles.footer}>
        <Text style={styles.footerText}>New to Stylista? </Text>
        <Link href="/register" asChild>
          <Pressable accessibilityRole="link">
            <Text style={styles.link}>Create an account</Text>
          </Pressable>
        </Link>
      </View>
    </AuthScreen>
  );
}

const styles = StyleSheet.create({
  rememberRow: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 12,
  },
  footer: {
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'center',
    marginTop: 24,
  },
  footerText: {
    color: authPalette.muted,
    fontSize: 13,
  },
  link: {
    color: authPalette.charcoal,
    fontSize: 13,
    fontWeight: '600',
  },
});
