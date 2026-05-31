import { apiGet } from "./client";
import type {
    AuditEventsResponse,
    ExperimentListResponse,
    FederatedRoundsResponse,
    PromotionDecision,
    TrainingComparisonReport,
} from "./types";

export function getExperiments() {
    return apiGet<ExperimentListResponse>("/experiments");
}

export function getComparisonReport(runId: string) {
    return apiGet<TrainingComparisonReport>(`/experiments/${runId}/comparison`);
}

export function getPromotionDecision(runId: string) {
    return apiGet<PromotionDecision>(`/experiments/${runId}/promotion-decision`);
}

export function getAuditEvents(runId: string) {
    return apiGet<AuditEventsResponse>(`/experiments/${runId}/audit-events`);
}

export function getFederatedRounds(runId: string) {
    return apiGet<FederatedRoundsResponse>(`/experiments/${runId}/federated-rounds`);
}