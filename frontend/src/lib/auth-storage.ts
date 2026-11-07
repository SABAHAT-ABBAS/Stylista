import * as SecureStore from 'expo-secure-store';
import { Platform } from 'react-native';

const TOKEN_KEY = 'stylista_access_token';

function ensureMobilePlatform(): void {
  if (Platform.OS === 'web') {
    throw new Error('Secure token storage is available only in  mobile app.');
  }
}

export async function getAuthToken(): Promise<string | null> {
  ensureMobilePlatform();
  return SecureStore.getItemAsync(TOKEN_KEY);
}

export async function saveAuthToken(token: string): Promise<void> {
  ensureMobilePlatform();
  await SecureStore.setItemAsync(TOKEN_KEY, token);
}

export async function clearAuthToken(): Promise<void> {
  ensureMobilePlatform();
  await SecureStore.deleteItemAsync(TOKEN_KEY);
}
