import { Link, router } from 'expo-router';
import { useState } from 'react';
import { Alert, Pressable, StyleSheet, Text, View } from 'react-native';

import {
  AuthButton,
  AuthField,
  AuthHeading,
  AuthMessage,
  AuthScreen,
  authPalette,
} from '@/components/auth-ui';
import { getApiErrorMessage, registerUser } from '@/lib/api';

const emailPattern = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

interface FormErrors {
  fullName?: string;
  email?: string;
  password?: string;
  confirmPassword?: string;
}

export default function RegisterScreen() {
  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [errors, setErrors] = useState<FormErrors>({});
  const [serverError, setServerError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  async function handleRegister() {
    const nextErrors: FormErrors = {};

    if (!fullName.trim()) {
      nextErrors.fullName = 'Enter your full name.';
    } else if (fullName.trim().length < 2 || fullName.trim().length > 100) {
      nextErrors.fullName = 'Name must be between 2 and 100 characters.';
    }

    if (!email.trim()) {
      nextErrors.email = 'Enter your email address.';
    } else if (!emailPattern.test(email.trim())) {
      nextErrors.email = 'Enter a valid email address.';
    }

    if (!password) {
      nextErrors.password = 'Create a password.';
    } else if (password.length < 8) {
      nextErrors.password = 'Password must be at least 8 characters.';
    } else if (password.length > 128) {
      nextErrors.password = 'Password must be 128 characters or fewer.';
    }

    if (!confirmPassword) {
      nextErrors.confirmPassword = 'Confirm your password.';
    } else if (password !== confirmPassword) {
      nextErrors.confirmPassword = 'Passwords do not match.';
    }

    setErrors(nextErrors);
    setServerError('');

    if (Object.keys(nextErrors).length > 0) {
      return;
    }

    setSubmitting(true);

    try {
      await registerUser({
        FullName: fullName.trim(),
        Email: email.trim().toLowerCase(),
        Password: password,
      });

      Alert.alert('Account created', 'Your account is ready. Please log in.', [
        {
          text: 'Continue',
          onPress: () => router.replace('/login'),
        },
      ]);
    } catch (error) {
      setServerError(getApiErrorMessage(error));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <AuthScreen>
      <AuthHeading
        eyebrow="A WARDROBE THAT GETS YOU"
        title="Create account"
        description="Start building a more personal relationship with your wardrobe."
      />

      <AuthField
        label="Full name"
        autoCapitalize="words"
        autoComplete="name"
        value={fullName}
        onChangeText={setFullName}
        error={errors.fullName}
        returnKeyType="next"
      />
      <AuthField
        label="Email"
        autoCapitalize="none"
        autoComplete="email"
        keyboardType="email-address"
        value={email}
        onChangeText={setEmail}
        error={errors.email}
        returnKeyType="next"
      />
      <AuthField
        label="Password"
        autoCapitalize="none"
        autoComplete="new-password"
        secureTextEntry
        value={password}
        onChangeText={setPassword}
        error={errors.password}
        returnKeyType="next"
      />
      <AuthField
        label="Confirm password"
        autoCapitalize="none"
        autoComplete="new-password"
        secureTextEntry
        value={confirmPassword}
        onChangeText={setConfirmPassword}
        error={errors.confirmPassword}
        returnKeyType="done"
        onSubmitEditing={() => void handleRegister()}
      />

      <AuthMessage message={serverError} />
      <AuthButton
        title="CREATE ACCOUNT"
        loading={submitting}
        onPress={() => void handleRegister()}
      />

      <View style={styles.footer}>
        <Text style={styles.footerText}>Already have an account? </Text>
        <Link href="/login" asChild>
          <Pressable accessibilityRole="link">
            <Text style={styles.link}>Log in</Text>
          </Pressable>
        </Link>
      </View>
    </AuthScreen>
  );
}

const styles = StyleSheet.create({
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
