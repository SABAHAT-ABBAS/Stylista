export function cleanStylistMessage(text: string): string | null {
  const cleaned = text.trim();
  return cleaned.length >= 2 ? cleaned : null;
}

export async function submitStylistMessage<T>(
  text: string,
  submit: (message: string) => Promise<T>,
): Promise<T | null> {
  const message = cleanStylistMessage(text);
  return message === null ? null : submit(message);
}