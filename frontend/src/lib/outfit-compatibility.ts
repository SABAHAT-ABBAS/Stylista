import type { OutfitCompatibilityResponse } from '@/lib/api';

export interface CompatibilityDisplayDecision {
  isStructurallyInvalid: boolean;
  finalLabel: string;
  finalIsCompatible: boolean;
  structuralIssues: string[];
  structuralWarnings: string[];
  showMlAsFinalResult: boolean;
  showNumericalScore: boolean;
  showProgressBar: boolean;
  showCompatibleBadge: boolean;
  displayScoreText: string | null;
  rawModelClass: number;
  rawModelProbability: number;
}

export function deriveCompatibilityDisplay(
  result: OutfitCompatibilityResponse
): CompatibilityDisplayDecision {
  const structural = result.structural_validation;
  const finalAssessment = result.final_assessment;
  const modelPrediction = result.model_prediction;

  const isStructurallyInvalid =
    structural?.is_valid === false ||
    finalAssessment?.status === 'invalid_structure' ||
    finalAssessment?.gated_by_structure === true;

  const rawModelClass =
    modelPrediction?.compatibility_class ?? result.compatibility_class;
  const rawScore =
    modelPrediction?.raw_compatibility_probability ?? result.score;
  const rawModelProbability = Number.isFinite(rawScore)
    ? Math.min(1, Math.max(0, rawScore))
    : 0;

  if (isStructurallyInvalid) {
    const structuralIssues =
      structural?.issues && structural.issues.length > 0
        ? structural.issues
        : [
            finalAssessment?.summary ||
              'This combination does not form a valid outfit structure.',
          ];

    return {
      isStructurallyInvalid: true,
      finalLabel: 'Invalid Outfit Structure',
      finalIsCompatible: false,
      structuralIssues,
      structuralWarnings: structural?.warnings ?? [],
      showMlAsFinalResult: false,
      showNumericalScore: false,
      showProgressBar: false,
      showCompatibleBadge: false,
      displayScoreText: null,
      rawModelClass,
      rawModelProbability,
    };
  }

  const finalIsCompatible =
    finalAssessment !== undefined && finalAssessment !== null
      ? finalAssessment.is_compatible
      : rawModelClass === 1;

  return {
    isStructurallyInvalid: false,
    finalLabel: finalIsCompatible ? 'Compatible' : 'Not compatible',
    finalIsCompatible,
    structuralIssues: [],
    structuralWarnings: structural?.warnings ?? [],
    showMlAsFinalResult: true,
    showNumericalScore: true,
    showProgressBar: true,
    showCompatibleBadge: finalIsCompatible,
    displayScoreText: rawModelProbability.toFixed(2),
    rawModelClass,
    rawModelProbability,
  };
}
