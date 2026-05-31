import { useQuery } from "@tanstack/react-query";

import { getPromotionDecision } from "../api/experiments";
import { Card } from "../components/Card";
import { StatusBadge } from "../components/StatusBadge";

type PromotionDecisionPageProps = {
    runId: string;
};

export function PromotionDecisionPage({ runId }: PromotionDecisionPageProps) {
    const { data, isLoading, error } = useQuery({
        queryKey: ["promotion-decision", runId],
        queryFn: () => getPromotionDecision(runId),
    });

    if (isLoading) {
        return <Card title="Promotion decision">Loading promotion decision...</Card>;
    }

    if (error || !data) {
        return <Card title="Promotion decision">Failed to load promotion decision.</Card>;
    }

    return (
        <Card title="Promotion decision">
            <div className="promotion-header">
                <StatusBadge value={data.status} />
                <span>{data.approved ? "Model approved" : "Model rejected"}</span>
            </div>

            <h3>Reasons</h3>
            <ul>
                {data.reasons.map((reason) => (
                    <li key={reason}>{reason}</li>
                ))}
            </ul>

            <h3>Evaluated metrics</h3>
            <pre>{JSON.stringify(data.evaluated_metrics, null, 2)}</pre>
        </Card>
    );
}

