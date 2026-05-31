import { useQuery } from "@tanstack/react-query";

import { getComparisonReport } from "../api/experiments";
import { Card } from "../components/Card";
import { MetricTable } from "../components/MetricTable";

type ComparisonPageProps = {
    runId: string;
};

export function ComparisonPage({ runId }: ComparisonPageProps) {
    const { data, isLoading, error } = useQuery({
        queryKey: ["comparison", runId],
        queryFn: () => getComparisonReport(runId),
    });

    if (isLoading) {
        return <Card title="Training comparison">Loading comparison...</Card>;
    }

    if (error || !data) {
        return <Card title="Training comparison">Failed to load comparison report.</Card>;
    }

    const centralized = data.summaries.centralized.metrics;
    const local = data.summaries.local_only.metrics;
    const federated = data.summaries.federated.metrics;

    const rows = [
        {
            name: "Centralized",
            accuracy: centralized.val_accuracy,
            precision: centralized.val_precision,
            recall: centralized.val_recall,
            f1: centralized.val_f1,
            loss: centralized.val_loss,
        },
        {
            name: "Local-only weighted avg",
            accuracy: local.weighted_val_accuracy,
            precision: local.weighted_val_precision,
            recall: local.weighted_val_recall,
            f1: local.weighted_val_f1,
            loss: local.weighted_val_loss,
        },
        {
            name: "Federated",
            accuracy: federated.val_accuracy,
            precision: federated.val_precision,
            recall: federated.val_recall,
            f1: federated.val_f1,
            loss: federated.val_loss,
        },
    ];

    return (
        <Card title="Training comparison">
            <MetricTable rows={rows} />

            <div className="callout">
                <strong>Best by validation F1:</strong>{" "}
                {data.best_by_val_f1.training_mode} ({data.best_by_val_f1.value.toFixed(4)})
            </div>
        </Card>
    );
}
