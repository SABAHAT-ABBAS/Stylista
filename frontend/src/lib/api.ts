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

export interface ClothingCategory {
  CategoryId: number;
  CategoryName: string;
}

export interface ClothingItem {
  ItemId: number;
  CategoryId: number;
  CategoryName: string;
  ItemName: string | null;
  Color: string | null;
  Style: string | null;
  ImagePath: string | null;
  ImageUrl: string | null;
  CreatedAt: string | null;
  IsFavorite: boolean;
}

export interface Outfit {
  OutfitId: number;
  UserId: number;
  OutfitName: string | null;
  Occasion: string;
  Occasions: string[];
  Description: string | null;
  IsFavorite: boolean;
  CreatedAt: string | null;
  Items: ClothingItem[];
  PieceCount: number;
}

export type OutfitOccasion =
  | 'Casual'
  | 'University'
  | 'Office'
  | 'Formal'
  | 'Party'
  | 'Wedding'
  | 'Daily Wear'
  | 'Festive'
  | 'Travel'
  | 'Other';

export interface OutfitPayload {
  outfit_name: string;
  occasions: OutfitOccasion[];
  description: string;
  is_favorite: boolean;
  item_ids: number[];
}

export interface OutfitCompatibilityPayload {
  item_ids: number[];
}

export interface OutfitStructuralValidation {
  is_valid: boolean;
  issues: string[];
  warnings: string[];
  resolved_categories: string[];
}

export interface OutfitColorItemAnalysis {
  item_id?: number | null;
  dominant_hex: string;
  color_name?: string | null;
  source: 'foreground_mask' | 'raw_image_fallback';
  warning?: string | null;
}

export interface OutfitColorAnalysis {
  foreground_extraction_status: 'complete' | 'partial' | 'fallback';
  mean_compatibility_score: number | null;
  mean_color_distance: number | null;
  items: OutfitColorItemAnalysis[];
  warnings: string[];
}

export interface OutfitModelPrediction {
  compatibility_class: number;
  raw_compatibility_probability: number;
  note: string;
}

export interface OutfitFinalAssessment {
  status: 'invalid_structure' | 'compatible' | 'not_compatible';
  is_compatible: boolean;
  label: string;
  summary: string;
  gated_by_structure: boolean;
}

export interface OutfitCompatibilityResponse {
  compatibility_class: number;
  score: number;
  final_assessment?: OutfitFinalAssessment | null;
  structural_validation?: OutfitStructuralValidation | null;
  color_analysis?: OutfitColorAnalysis | null;
  model_prediction?: OutfitModelPrediction | null;
}

export interface ClothingItemPayload {
  categoryId: number;
  itemName: string;
  color: string;
  style: string;
}

export interface ClothingImageUpload {
  uri: string;
  fileName: string | null;
  mimeType: string | null;
}

export interface BulkClothingDeleteResult {
  deleted_item_ids: number[];
  failed_items: {
    item_id: number;
    reason: string;
  }[];
}

interface ApiRequestOptions {
  method?: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE';
  body?: unknown;
  token?: string;
}

interface NativeImageFile {
  uri: string;
  name: string;
  type: string;
}

type NativeUploadFormData = FormData & {
  append(name: string, value: NativeImageFile): void;
};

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

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

function upload<T>(
  path: string,
  formData: FormData,
  token: string,
  method: 'POST' | 'PUT' = 'POST'
): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open(method, `${API_BASE_URL}${path}`);
    xhr.setRequestHeader('Accept', 'application/json');
    xhr.setRequestHeader('Authorization', `Bearer ${token}`);

    xhr.onload = () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        let message = `Request failed (${xhr.status}).`;

        try {
          const payload: unknown = JSON.parse(xhr.responseText);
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

        reject(new ApiError(message, xhr.status));
        return;
      }

      if (xhr.status === 204) {
        resolve(undefined as T);
        return;
      }

      try {
        resolve(JSON.parse(xhr.responseText) as T);
      } catch {
        reject(new ApiError('The server returned an invalid response.', xhr.status));
      }
    };

    xhr.onerror = () => reject(new TypeError('Could not reach Stylista.'));
    xhr.ontimeout = () => reject(new TypeError('The image upload timed out.'));
    xhr.onabort = () => reject(new TypeError('The image upload was cancelled.'));

    // React Native XHR reads { uri, name, type } file parts and supplies the
    // multipart boundary; Expo's fetch converter does not support local URIs.
    xhr.send(formData);
  });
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

export function getClothingCategories(
  token: string
): Promise<ClothingCategory[]> {
  return request<ClothingCategory[]>('/clothing/categories', { token });
}

export function getClothingItems(token: string): Promise<ClothingItem[]> {
  return request<ClothingItem[]>('/clothing', { token });
}

export function getClothingItem(
  token: string,
  itemId: number
): Promise<ClothingItem> {
  return request<ClothingItem>(`/clothing/${itemId}`, { token });
}

export function bulkDeleteClothingItems(
  token: string,
  itemIds: number[]
): Promise<BulkClothingDeleteResult> {
  return request<BulkClothingDeleteResult>('/clothing/bulk', {
    method: 'DELETE',
    body: { item_ids: itemIds },
    token,
  });
}

function createClothingForm(
  payload: ClothingItemPayload,
  image?: ClothingImageUpload | null
): FormData {
  const formData = new FormData();
  formData.append('category_id', String(payload.categoryId));
  formData.append('item_name', payload.itemName);
  formData.append('color', payload.color);
  formData.append('style', payload.style);

  if (image) {
    const nativeFormData = formData as NativeUploadFormData;
    const mimeType = image.mimeType ?? 'image/jpeg';
    const extension =
      mimeType === 'image/png'
        ? 'png'
        : mimeType === 'image/webp'
          ? 'webp'
          : 'jpg';
    nativeFormData.append('image', {
      uri: image.uri,
      name: image.fileName ?? `wardrobe-image.${extension}`,
      type: mimeType,
    });
  }

  return formData;
}

export function createClothingItem(
  token: string,
  payload: ClothingItemPayload,
  image?: ClothingImageUpload | null
): Promise<ClothingItem> {
  return upload<ClothingItem>(
    '/clothing',
    createClothingForm(payload, image),
    token
  );
}

export function updateClothingItem(
  token: string,
  itemId: number,
  payload: ClothingItemPayload,
  image?: ClothingImageUpload | null
): Promise<ClothingItem> {
  return upload<ClothingItem>(
    `/clothing/${itemId}`,
    createClothingForm(payload, image),
    token,
    'PUT'
  );
}

export function updateClothingFavorite(
  token: string,
  itemId: number,
  isFavorite: boolean
): Promise<ClothingItem> {
  return request<ClothingItem>(`/clothing/${itemId}/favorite`, {
    method: 'PATCH',
    body: { isFavorite },
    token,
  });
}

export function getOutfits(token: string): Promise<Outfit[]> {
  return request<Outfit[]>('/outfits/', { token });
}

export function getOutfit(token: string, outfitId: number): Promise<Outfit> {
  return request<Outfit>(`/outfits/${outfitId}`, { token });
}

export function createOutfit(
  token: string,
  payload: OutfitPayload
): Promise<Outfit> {
  return request<Outfit>('/outfits/', {
    method: 'POST',
    body: payload,
    token,
  });
}

export function updateOutfit(
  token: string,
  outfitId: number,
  payload: OutfitPayload
): Promise<Outfit> {
  return request<Outfit>(`/outfits/${outfitId}`, {
    method: 'PUT',
    body: payload,
    token,
  });
}

export function deleteOutfit(token: string, outfitId: number): Promise<void> {
  return request<void>(`/outfits/${outfitId}`, {
    method: 'DELETE',
    token,
  });
}

export function updateOutfitFavorite(
  token: string,
  outfitId: number,
  isFavorite: boolean
): Promise<Outfit> {
  return request<Outfit>(`/outfits/${outfitId}/favorite`, {
    method: 'PATCH',
    body: { is_favorite: isFavorite },
    token,
  });
}

export function checkOutfitCompatibility(
  token: string,
  payload: OutfitCompatibilityPayload
): Promise<OutfitCompatibilityResponse> {
  return request<OutfitCompatibilityResponse>('/outfits/compatibility', {
    method: 'POST',
    body: payload,
    token,
  });
}

export function deleteClothingItem(
  token: string,
  itemId: number
): Promise<void> {
  return request<void>(`/clothing/${itemId}`, {
    method: 'DELETE',
    token,
  });
}

export function getClothingImageUrl(imagePath: string): string {
  if (/^https?:\/\//i.test(imagePath)) {
    return imagePath;
  }
  return `${API_BASE_URL}${imagePath.startsWith('/') ? imagePath : `/${imagePath}`}`;
}

export function getClothingCutoutUrl(itemId: number): string {
  return getClothingImageUrl(`/clothing/${itemId}/cutout`);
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
