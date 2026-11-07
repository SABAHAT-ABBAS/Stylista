const configuredApiUrl = process.env.EXPO_PUBLIC_API_URL?.trim();

if (!configuredApiUrl) {
  throw new Error(
    'EXPO_PUBLIC_API_URL is not set. Add it to frontend/.env.local and restart Expo.'
  );
}

export const API_BASE_URL = configuredApiUrl.replace(/\/+$/, '');
