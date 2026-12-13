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
  Season: 'summer' | 'winter' | 'all_seasons';
  IsInLaundry: boolean;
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
  | 'Funeral'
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
  season?: 'summer' | 'winter' | 'all_seasons';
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

export interface PlannerDateAssignment {
  AssignmentId: number;
  UserId: number;
  OutfitId: number;
  AssignedDate: string;
  CreatedAt: string | null;
  UpdatedAt: string | null;
}

export interface SeasonSuggestion {
  season: 'summer' | 'winter' | 'all_seasons';
  reason: string;
  needs_confirmation: boolean;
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
    public readonly status: number,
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

async function request<T>(path: string, options: ApiRequestOptions = {}): Promise<T> {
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

      if (typeof payload === 'object' && payload !== null && 'detail' in payload) {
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
  method: 'POST' | 'PUT' = 'POST',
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
          if (typeof payload === 'object' && payload !== null && 'detail' in payload) {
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

export function getClothingCategories(token: string): Promise<ClothingCategory[]> {
  return request<ClothingCategory[]>('/clothing/categories', { token });
}

export function getClothingItems(token: string): Promise<ClothingItem[]> {
  return request<ClothingItem[]>('/clothing', { token });
}

export function getClothingItem(token: string, itemId: number): Promise<ClothingItem> {
  return request<ClothingItem>(`/clothing/${itemId}`, { token });
}

export function getSeasonSuggestion(
  token: string,
  payload: {
    category_id?: number;
    item_name: string;
    color: string;
    style: string;
  },
): Promise<SeasonSuggestion> {
  return request<SeasonSuggestion>('/clothing/season-suggestion', {
    method: 'POST',
    body: payload,
    token,
  });
}

export function bulkDeleteClothingItems(
  token: string,
  itemIds: number[],
): Promise<BulkClothingDeleteResult> {
  return request<BulkClothingDeleteResult>('/clothing/bulk', {
    method: 'DELETE',
    body: { item_ids: itemIds },
    token,
  });
}

function createClothingForm(
  payload: ClothingItemPayload,
  image?: ClothingImageUpload | null,
): FormData {
  const formData = new FormData();
  formData.append('category_id', String(payload.categoryId));
  formData.append('item_name', payload.itemName);
  formData.append('color', payload.color);
  formData.append('style', payload.style);
  formData.append('season', payload.season ?? 'all_seasons');

  if (image) {
    const nativeFormData = formData as NativeUploadFormData;
    const mimeType = image.mimeType ?? 'image/jpeg';
    const extension = mimeType === 'image/png' ? 'png' : mimeType === 'image/webp' ? 'webp' : 'jpg';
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
  image?: ClothingImageUpload | null,
): Promise<ClothingItem> {
  return upload<ClothingItem>('/clothing', createClothingForm(payload, image), token);
}

export function updateClothingItem(
  token: string,
  itemId: number,
  payload: ClothingItemPayload,
  image?: ClothingImageUpload | null,
): Promise<ClothingItem> {
  return upload<ClothingItem>(
    `/clothing/${itemId}`,
    createClothingForm(payload, image),
    token,
    'PUT',
  );
}

export function updateClothingFavorite(
  token: string,
  itemId: number,
  isFavorite: boolean,
): Promise<ClothingItem> {
  return request<ClothingItem>(`/clothing/${itemId}/favorite`, {
    method: 'PATCH',
    body: { isFavorite },
    token,
  });
}

export function updateClothingLaundryStatus(
  token: string,
  itemId: number,
  isInLaundry: boolean,
): Promise<ClothingItem> {
  return request<ClothingItem>(`/clothing/${itemId}/laundry-status`, {
    method: 'PATCH',
    body: { isInLaundry },
    token,
  });
}

export function getOutfits(token: string): Promise<Outfit[]> {
  return request<Outfit[]>('/outfits/', { token });
}

export function getOutfit(token: string, outfitId: number): Promise<Outfit> {
  return request<Outfit>(`/outfits/${outfitId}`, { token });
}

export function createOutfit(token: string, payload: OutfitPayload): Promise<Outfit> {
  return request<Outfit>('/outfits/', {
    method: 'POST',
    body: payload,
    token,
  });
}

export function updateOutfit(
  token: string,
  outfitId: number,
  payload: OutfitPayload,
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

export function getPlannerDates(token: string): Promise<PlannerDateAssignment[]> {
  return request<PlannerDateAssignment[]>('/planner/dates', { token });
}

export function assignPlannerDate(
  token: string,
  assignedDate: string,
  outfitId: number,
): Promise<PlannerDateAssignment> {
  return request<PlannerDateAssignment>(`/planner/dates/${assignedDate}`, {
    method: 'PUT',
    body: { outfit_id: outfitId },
    token,
  });
}

export function removePlannerDate(token: string, assignedDate: string): Promise<void> {
  return request<void>(`/planner/dates/${assignedDate}`, {
    method: 'DELETE',
    token,
  });
}

export function updateOutfitFavorite(
  token: string,
  outfitId: number,
  isFavorite: boolean,
): Promise<Outfit> {
  return request<Outfit>(`/outfits/${outfitId}/favorite`, {
    method: 'PATCH',
    body: { is_favorite: isFavorite },
    token,
  });
}

export function checkOutfitCompatibility(
  token: string,
  payload: OutfitCompatibilityPayload,
): Promise<OutfitCompatibilityResponse> {
  return request<OutfitCompatibilityResponse>('/outfits/compatibility', {
    method: 'POST',
    body: payload,
    token,
  });
}

export function deleteClothingItem(token: string, itemId: number): Promise<void> {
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

  return error instanceof Error ? error.message : 'Something went wrong. Please try again.';
}

// ---------------------------------------------------------------------------
// Suggestions, feedback, inspiration matching and category detection
// ---------------------------------------------------------------------------

export interface OutfitRecommendation {
  item_ids: number[];
  labels: string[];
  categories: string[];
  piece_count: number;
  template: string;
  style: string;
  model_class: number;
  model_probability: number;
  rank_score: number;
  /** Bonus from the user's learned taste (reinforcement learning). */
  taste_score?: number;
  reasons: string[];
}

export interface RecommendationResult {
  recommendations: OutfitRecommendation[];
  message: string;
  candidates_checked: number;
  skipped_item_ids: number[];
  occasion: string | null;
  note: string;
}

export interface InspirationMatch {
  item_id: number;
  label: string;
  category: string;
  similarity: number;
  match_type: 'close_match' | 'alternative';
}

export interface InspirationResult {
  groups: {
    category: string;
    best_similarity: number;
    has_close_match: boolean;
    matches: InspirationMatch[];
  }[];
  suggested_outfit_item_ids: number[];
  message: string;
  note: string;
}

export interface CategoryDetectionResult {
  suggestions: {
    category_id: number;
    category_name: string;
    confidence: number;
  }[];
  color_hex: string;
  color_name: string | null;
  item_name: string | null;
  formality: string | null;
  needs_review: boolean;
  note: string;
}

export function getRecommendations(
  token: string,
  payload: {
    occasion?: string | null;
    max_results?: number;
    piece_counts?: number[];
    recently_shown?: { item_ids: number[]; style: string }[];
    variation_seed?: number;
  },
): Promise<RecommendationResult> {
  return request<RecommendationResult>('/recommendations', {
    method: 'POST',
    body: payload,
    token,
  });
}

export type FeedbackAction =
  'like' | 'dislike' | 'clear' | 'not_for_occasion' | 'good_for_occasion' | 'remove_item';

export interface PersistedOutfitFeedback {
  item_ids: number[];
  action: 'like' | 'dislike' | 'not_for_occasion';
  occasion: string | null;
}

export interface TasteSummary {
  signals: number;
  learning_progress: number;
  likes: string[];
  dislikes: string[];
}

/** What Stylista's personal taste model has learned from this user. */
export function getTasteSummary(token: string): Promise<TasteSummary> {
  return request<TasteSummary>('/recommendations/taste', { token });
}

export function getOutfitFeedback(
  token: string,
): Promise<{ feedback: PersistedOutfitFeedback[] }> {
  return request<{ feedback: PersistedOutfitFeedback[] }>(
    '/recommendations/feedback',
    { token },
  );
}

export function sendOutfitFeedback(
  token: string,
  entry: { item_ids: number[]; template?: string; style?: string },
  action: FeedbackAction,
  occasion?: string | null,
  itemId?: number,
): Promise<{ item_ids: number[]; liked: boolean | null; action: string }> {
  return request('/recommendations/feedback', {
    method: 'POST',
    body: {
      item_ids: entry.item_ids,
      action,
      occasion: occasion ?? null,
      item_id: itemId ?? null,
      template: entry.template ?? null,
      style: entry.style ?? null,
    },
    token,
  });
}

export function resetOutfitFeedback(token: string): Promise<void> {
  return request<void>('/recommendations/feedback', {
    method: 'DELETE',
    token,
  });
}

function singleImageForm(image: ClothingImageUpload): FormData {
  const formData = new FormData();
  const mimeType = image.mimeType ?? 'image/jpeg';
  const extension = mimeType === 'image/png' ? 'png' : mimeType === 'image/webp' ? 'webp' : 'jpg';
  (formData as NativeUploadFormData).append('image', {
    uri: image.uri,
    name: image.fileName ?? `photo.${extension}`,
    type: mimeType,
  });
  return formData;
}

export function matchInspiration(
  token: string,
  image: ClothingImageUpload,
): Promise<InspirationResult> {
  return upload<InspirationResult>('/recommendations/inspiration', singleImageForm(image), token);
}

export function detectClothing(
  token: string,
  image: ClothingImageUpload,
): Promise<CategoryDetectionResult> {
  return upload<CategoryDetectionResult>('/clothing/detect', singleImageForm(image), token);
}

export interface AutoClothingResult {
  item: ClothingItem;
  detection: {
    model_label: string;
    category_confidence: number;
    needs_review: boolean;
    alternatives: {
      category_id: number;
      category_name: string;
      confidence: number;
    }[];
    busy: number;
    formality: string;
  };
}

/** Upload a photo only; the Stylista garment model fills in category, name,
 * colour and style. */
export function createClothingFromPhoto(
  token: string,
  image: ClothingImageUpload,
): Promise<AutoClothingResult> {
  return upload<AutoClothingResult>('/clothing/auto', singleImageForm(image), token);
}

/** Change just the category of an item (keeps name, colour, style and photo). */
export function updateClothingCategory(
  token: string,
  itemId: number,
  categoryId: number,
  itemName?: string,
): Promise<ClothingItem> {
  const formData = new FormData();
  formData.append('category_id', String(categoryId));
  if (itemName) {
    formData.append('item_name', itemName);
  }
  return upload<ClothingItem>(`/clothing/${itemId}`, formData, token, 'PUT');
}

export interface StyledLookResult {
  image_url: string;
  cached: boolean;
}

export type StyledLookVariation = 'editorial' | 'layered' | 'open' | 'front-tuck';

/** The user's own garment photos arranged in a local flat-lay composition. */
export type StyledLookStyle = 'board' | 'body';

/** A 2D board arrangement using only the selected wardrobe pieces. */
export function createStyledLook(
  token: string,
  itemIds: number[],
  style: StyledLookStyle = 'board',
  variation: StyledLookVariation = 'editorial',
): Promise<StyledLookResult> {
  return request<StyledLookResult>('/outfits/styled-look', {
    method: 'POST',
    body: { item_ids: itemIds, style, variation },
    token,
  });
}

export interface AskStylistResult {
  reply: string;
  understood: string[];
  occasion: string | null;
  recommendations: OutfitRecommendation[];
}

/** "Ask Stylista": describe an event / what you'd like to wear, get outfits. */
export function askStylist(token: string, text: string): Promise<AskStylistResult> {
  return request<AskStylistResult>('/assistant/style', {
    method: 'POST',
    body: { text },
    token,
  });
}

/** Speech-to-text on the laptop (Whisper; English, Urdu, Hindi → English text). */
export function transcribeSpeech(token: string, uri: string): Promise<{ text: string }> {
  const formData = new FormData();
  const name = uri.split('/').pop() || 'speech.m4a';
  (formData as NativeUploadFormData).append('audio', {
    uri,
    name,
    type: name.endsWith('.wav') ? 'audio/wav' : 'audio/m4a',
  });
  return upload<{ text: string }>('/assistant/transcribe', formData, token);
}

// ---------------------------------------------------------------------------
// Selection-driven complete outfit generation & natural-language AI editing
// ---------------------------------------------------------------------------

export interface GeneratedOutfitEntry {
  outfit_number: number;
  item_ids: number[];
  selected_item_ids: number[];
  added_item_ids: number[];
  items: ClothingItem[];
  labels: string[];
  categories: string[];
  piece_count: number;
  template: string;
  style: string;
  model_class: number;
  model_probability: number;
  compatibility_score: number;
  rule_score: number;
  category_key: string;
  rank_score: number;
  reasons: string[];
}

export interface GenerateOutfitsPayload {
  selected_item_ids: number[];
  occasion?: string | null;
  max_results?: number;
  season?: 'summer' | 'winter' | 'all_seasons';
}

export interface GenerateOutfitsResponse {
  outfits: GeneratedOutfitEntry[];
  selected_item_ids: number[];
  message: string;
  missing_categories: string[];
  candidates_checked: number;
  skipped_item_ids: number[];
  occasion: string | null;
}

export type OutfitAIEditStatus =
  | 'updated'
  | 'no_match'
  | 'needs_clarification'
  | 'not_found'
  | 'invalid_request';

export interface OutfitAIEditPayload {
  current_item_ids: number[];
  instruction: string;
  locked_item_ids?: number[];
  occasion?: string | null;
  season?: 'summer' | 'winter' | 'all_seasons';
}

export interface OutfitAIEditResponse {
  modified: boolean;
  status: OutfitAIEditStatus;
  message: string;
  intent: string;
  outfit: GeneratedOutfitEntry | null;
  added_item_ids: number[];
  removed_item_ids: number[];
  preserved_item_ids: number[];
}

export function generateOutfitsFromSelection(
  token: string,
  payload: GenerateOutfitsPayload,
): Promise<GenerateOutfitsResponse> {
  return request<GenerateOutfitsResponse>('/outfits/generate', {
    method: 'POST',
    body: payload,
    token,
  });
}

export function editOutfitWithAI(
  token: string,
  payload: OutfitAIEditPayload,
): Promise<OutfitAIEditResponse> {
  return request<OutfitAIEditResponse>('/outfits/ai-edit', {
    method: 'POST',
    body: payload,
    token,
  });
}

// ---------------------------------------------------------------------------
// Mannequin Virtual Try-On (FASHN VTON v1.5 via independent GPU worker)
// ---------------------------------------------------------------------------

export type MannequinGender = 'female' | 'male';

export type MannequinJobStatus =
  | 'queued'
  | 'running'
  | 'completed'
  | 'failed'
  | 'unavailable'
  | 'needs_gender_selection'
  | 'male_mannequin_unavailable';

export interface MannequinTryOnStep {
  step: number;
  item_id: number;
  role: 'base_top' | 'bottoms' | 'mid_layer' | 'outerwear' | 'one_piece';
  vton_category: 'tops' | 'bottoms' | 'one-pieces';
  item_name: string;
  category_name: string;
}

export interface MannequinExcludedItem {
  item_id: number;
  item_name: string;
  category_name: string;
  reason: string;
}

export interface MannequinTryOnRequest {
  item_ids: number[];
  gender?: MannequinGender | null;
  num_timesteps?: number;
}

export interface MannequinTryOnJobResponse {
  job_id: string | null;
  status: MannequinJobStatus;
  cached: boolean;
  mannequin_gender: MannequinGender | null;
  gender_source: 'explicit' | 'inferred' | 'needs_selection';
  gender_message: string | null;
  pipeline_steps: MannequinTryOnStep[];
  included_item_ids: number[];
  excluded_items: MannequinExcludedItem[];
  progress_step: number;
  progress_total: number;
  progress_message: string | null;
  image_url: string | null;
  inference_duration_sec: number | null;
  error: string | null;
  created_at: string | null;
  updated_at: string | null;
}

export interface MannequinVtonServiceStatus {
  worker_configured: boolean;
  worker_reachable: boolean;
  available_mannequins: Record<string, boolean>;
  supported_roles: string[];
  excluded_categories_note: string;
}

export function startMannequinTryOn(
  token: string,
  payload: MannequinTryOnRequest,
): Promise<MannequinTryOnJobResponse> {
  return request<MannequinTryOnJobResponse>('/outfits/mannequin-tryon', {
    method: 'POST',
    body: payload,
    token,
  });
}

export function getMannequinTryOnJob(
  token: string,
  jobId: string,
): Promise<MannequinTryOnJobResponse> {
  return request<MannequinTryOnJobResponse>(`/outfits/mannequin-tryon/jobs/${encodeURIComponent(jobId)}`, {
    token,
  });
}

export function getMannequinTryOnStatus(token: string): Promise<MannequinVtonServiceStatus> {
  return request<MannequinVtonServiceStatus>('/outfits/mannequin-tryon/status', {
    token,
  });
}
