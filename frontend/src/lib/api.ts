import { API_BASE_URL } from '@/config/api';

export interface AuthUser {
  UserId: number;
  FullName: string;
  Email: string;
}

export interface RegistrationPayload {
  FullName: string;
  Email: string;
  Password: string;
}

export interface LoginPayload {
  Email: string;
  Password: string;
}

export interface LoginResponse {
  message: string;
  access_token: string;
  token_type: 'bearer';
  user: AuthUser;
}

interface ApiRequestOptions {
  method?: 'GET' | 'POST';
  body?: unknown;
  token?: string;
}

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

function getDetailMessage(detail: unknown): string | undefined {
  if (typeof detail === 'string') {
    return detail;
  }

  if (Array.isArray(detail)) {
    const messages = detail.flatMap((item: unknown) => {
      if (
        typeof item === 'object' &&
        item !== null &&
        'msg' in item &&
        typeof item.msg === 'string'
      ) {
        return [item.msg];
      }

      return [];
    });

    return messages.length > 0 ? messages.join('\n') : undefined;
  }

  return undefined;
}

async function request<T>(
  path: string,
  options: ApiRequestOptions = {}
): Promise<T> {
  const headers: Record<string, string> = {
    Accept: 'application/json',
  };

  if (options.body !== undefined) {
    headers['Content-Type'] = 'application/json';
  }

  if (options.token) {
    headers.Authorization = `Bearer ${options.token}`;
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: options.method ?? 'GET',
    headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
  });

  if (!response.ok) {
    let message = `Request failed (${response.status}).`;

    try {
      const payload: unknown = await response.json();

      if (
        typeof payload === 'object' &&
        payload !== null &&
        'detail' in payload
      ) {
        message = getDetailMessage(payload.detail) ?? message;
      }
    } catch {
      // Keep the HTTP status message when the server does not return JSON.
    }

    throw new ApiError(message, response.status);
  }

  return (await response.json()) as T;
}

export function registerUser(payload: RegistrationPayload): Promise<AuthUser> {
  return request<AuthUser>('/auth/register', {
    method: 'POST',
    body: payload,
  });
}

export function loginUser(payload: LoginPayload): Promise<LoginResponse> {
  return request<LoginResponse>('/auth/login', {
    method: 'POST',
    body: payload,
  });
}

export function getCurrentUser(token: string): Promise<AuthUser> {
  return request<AuthUser>('/auth/me', { token });
}

export function getApiErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.message;
  }

  if (error instanceof TypeError) {
    return 'Could not reach Stylista. Check that your phone and computer are on the same Wi-Fi and that the backend is running.';
  }

  return error instanceof Error
    ? error.message
    : 'Something went wrong. Please try again.';
}
