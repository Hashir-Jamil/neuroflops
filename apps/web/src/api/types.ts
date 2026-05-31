export type ExperimentSummary = {
    run_id: string;
    status: string;
    started_at: string | null;
    completed_at: string | null;
    experiment_name: string | null;
    dataset_namespace: string | null;
    run_dir: string;
};

export type ExperimentListResponse = {
    count: number;
    experiments: ExperimentSummary[];
};

export type MetricMap = Record<string, number>;

export type TrainingComparisonReport = {
    project: string;
    report_name: string;
    summaries: {
        centralized: {
            training_mode: string;
            model: string;
            metrics: MetricMap;
            metadata: Record<string, unknown>;
        };
        local_only: {
            training_mode: string;
            model: string;
            metrics: MetricMap;
            metadata: {
                num_sites?: number;
                sites?: Array<{
                    site_id: string;
                    num_samples: number;
                    num_control: number;
                    num_dementia: number;
                    metrics: MetricMap;
                }>;
            };
        };
        federated: {
            training_mode: string;
            model: string;
            metrics: MetricMap;
            metadata: {
                num_rounds?: number;
                successful_rounds?: number;
                failed_rounds?: number;
                final_round_status?: string;
                client_dropout?: unknown;
                site_metrics?: Array<Record<string, unknown>>;
            };
        };
    };
    best_by_val_f1: {
        training_mode: string;
        metric: string;
        value: number;
    };
    deltas: MetricMap;
};

export type PromotionDecision = {
    status: string;
    approved: boolean;
    reasons: string[];
    policy: Record<string, unknown>;
    evaluated_metrics: Record<string, unknown>;
    registry_record: Record<string, unknown> | null;
};

export type AuditEvent = {
    timestamp: string;
    run_id: string;
    event_type: string;
    resource_type: string;
    resource_id: string;
    metadata: Record<string, unknown>;
};

export type AuditEventsResponse = {
    run_id: string;
    count: number;
    events: AuditEvent[];
};

export type FederatedRoundsResponse = {
    run_id: string;
    count: number;
    rounds: Array<{
        round: number;
        status?: string;
        quorum_met?: boolean;
        num_clients?: number;
        num_available_clients?: number;
        min_clients?: number;
        global_metrics?: MetricMap;
        client_availability?: Array<{
            site_id: string;
            available: boolean;
            reason: string;
        }>;
    }>;
};
