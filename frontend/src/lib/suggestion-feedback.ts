export type SuggestionVote =
  | 'like'
  | 'dislike'
  | 'not_for_occasion'
  | null;

export async function updateSuggestionVote(
  previous: SuggestionVote,
  action: Exclude<SuggestionVote, null>,
  save: (undo: boolean) => Promise<unknown>,
  update: (vote: SuggestionVote) => void,
): Promise<{ vote: SuggestionVote; undo: boolean }> {
  const undo = previous === action;
  const vote = undo ? null : action;
  update(vote);
  try {
    await save(undo);
  } catch (error) {
    update(previous);
    throw error;
  }
  return { vote, undo };
}
