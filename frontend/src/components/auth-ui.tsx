import { useState, type ReactNode } from 'react';
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  type TextInputProps,
  View,
  Platform,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

const palette = {
  background: '#FAF7F2',
  charcoal: '#292725',
  muted: '#827B74',
  rose: '#B78383',
  border: '#E8DED4',
  white: '#FFFFFF',
  error: '#A34343',
  success: '#54735A',
};

export function AuthScreen({ children }: { children: ReactNode }) {
  return (
    <SafeAreaView style={styles.safeArea}>
      <KeyboardAvoidingView
        style={styles.flex}
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
      >
        <ScrollView
          contentContainerStyle={styles.content}
          keyboardShouldPersistTaps="handled"
        >
          {children}
        </ScrollView>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

export function AuthHeading({
  eyebrow,
  title,
  description,
}: {
  eyebrow: string;
  title: string;
  description: string;
}) {
  return (
    <View style={styles.heading}>
      <Text style={styles.logo}>stylista.</Text>
      <Text style={styles.eyebrow}>{eyebrow}</Text>
      <Text style={styles.title}>{title}</Text>
      <Text style={styles.description}>{description}</Text>
    </View>
  );
}

export function AuthField({
  label,
  error,
  ...inputProps
}: TextInputProps & { label: string; error?: string }) {
  const [passwordVisible, setPasswordVisible] = useState(false);
  const isPasswordField = Boolean(inputProps.secureTextEntry);

  return (
    <View style={styles.fieldGroup}>
      <Text style={styles.label}>{label}</Text>

      <View style={[styles.input, error ? styles.inputError : undefined]}>
        <TextInput
          {...inputProps}
          secureTextEntry={
            isPasswordField ? !passwordVisible : inputProps.secureTextEntry
          }
          style={styles.inputText}
          placeholderTextColor={palette.muted}
          accessibilityLabel={label}
        />

        {isPasswordField ? (
          <Pressable
            accessibilityRole="button"
            accessibilityLabel={passwordVisible ? 'Hide password' : 'Show password'}
            onPress={() => setPasswordVisible((visible) => !visible)}
            style={styles.visibilityButton}
          >
            <Text style={styles.visibilityText}>
              {passwordVisible ? '◉' : '◎'}
            </Text>
          </Pressable>
        ) : null}
      </View>

      {error ? <Text style={styles.fieldError}>{error}</Text> : null}
    </View>
  );
}

export function AuthMessage({
  message,
  type = 'error',
}: {
  message: string;
  type?: 'error' | 'success';
}) {
  if (!message) {
    return null;
  }

  return (
    <Text
      accessibilityRole="alert"
      style={[
        styles.message,
        type === 'success' ? styles.successMessage : styles.errorMessage,
      ]}
    >
      {message}
    </Text>
  );
}

export function AuthButton({
  title,
  loading,
  onPress,
}: {
  title: string;
  loading: boolean;
  onPress: () => void;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ disabled: loading }}
      disabled={loading}
      onPress={onPress}
      style={({ pressed }) => [
        styles.button,
        pressed && !loading ? styles.buttonPressed : undefined,
      ]}
    >
      {loading ? (
        <ActivityIndicator color={palette.white} />
      ) : (
        <Text style={styles.buttonText}>{title}</Text>
      )}
    </Pressable>
  );
}

export const authPalette = palette;

const styles = StyleSheet.create({
  flex: {
    flex: 1,
  },
  safeArea: {
    flex: 1,
    backgroundColor: palette.background,
  },
  content: {
    flexGrow: 1,
    justifyContent: 'center',
    paddingHorizontal: 28,
    paddingVertical: 32,
  },
  heading: {
    marginBottom: 28,
  },
  logo: {
    color: palette.charcoal,
    fontSize: 30,
    fontWeight: '600',
    letterSpacing: -1.5,
    marginBottom: 32,
  },
  eyebrow: {
    color: palette.rose,
    fontSize: 10,
    letterSpacing: 2,
    marginBottom: 12,
  },
  title: {
    color: palette.charcoal,
    fontSize: 34,
    fontWeight: '400',
    letterSpacing: -0.5,
  },
  description: {
    color: palette.muted,
    fontSize: 14,
    lineHeight: 22,
    marginTop: 10,
  },
  fieldGroup: {
    marginBottom: 17,
  },
  label: {
    color: palette.charcoal,
    fontSize: 12,
    fontWeight: '600',
    marginBottom: 8,
},
input:{
  alignItems: 'center',
  backgroundColor: palette.white,
  borderColor: palette.border,
  borderRadius: 10,
  borderWidth: 1,
  flexDirection: 'row',
  minHeight: 52,
  paddingHorizontal: 15,
},
inputText: {
  color: palette.charcoal,
  flex: 1,
  fontSize: 15,
  paddingVertical: 12,
},
visibilityButton: {
  alignItems: 'center',
  justifyContent: 'center',
  paddingLeft: 12,
  paddingVertical: 8,
},
visibilityText: {
  color: palette.muted,
  fontSize: 19,
},

  inputError: {
    borderColor: palette.error,
  },
  fieldError: {
    color: palette.error,
    fontSize: 12,
    marginTop: 6,
  },
  message: {
    borderRadius: 8,
    fontSize: 13,
    lineHeight: 19,
    marginBottom: 16,
    padding: 12,
  },
  errorMessage: {
    backgroundColor: '#F6E8E6',
    color: palette.error,
  },
  successMessage: {
    backgroundColor: '#EAF0E8',
    color: palette.success,
  },
  button: {
    alignItems: 'center',
    backgroundColor: palette.charcoal,
    borderRadius: 10,
    justifyContent: 'center',
    minHeight: 54,
    marginTop: 8,
  },
  buttonPressed: {
    opacity: 0.8,
  },
  buttonText: {
    color: palette.white,
    fontSize: 12,
    fontWeight: '600',
    letterSpacing: 2,
  },
});
