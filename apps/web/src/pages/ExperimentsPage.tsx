import { useQuery } from "@tanstack/react-query";

import { getExperiments } from "../api/experiments";
import { Card } from "../components/Card";
import { StatusBadge } from "../components/StatusBadge";

type ExperimentsPageProps = {
    selectedRunId: string | null;
    onSelectRun: (runId: string) => void;
};

export function ExperimentsPage({
                                    selectedRunId,
                                    onSelectRun,
                                }: ExperimentsPageProps) {
    const { data, isLoading, error } = useQuery({
        queryKey: ["experiments"],
        queryFn: getExperiments,
    });

    if (isLoading) {
        return <Card title="Experiments">Loading experiments...</Card>;
    }

    if (error) {
        return <Card title="Experiments">Failed to load experiments.</Card>;
    }

    const experiments = data?.experiments ?? [];

    return (
        <Card title="Experiment runs">
            {experiments.length === 0 ? (
                <p>No experiment runs found. Run the pipeline first.</p>
            ) : (
                <div className="experiment-list">
                    {experiments.map((experiment) => (
                        <button
                            key={experiment.run_id}
                            className={
                                experiment.run_id === selectedRunId
                                    ? "experiment-row selected"
                                    : "experiment-row"
                            }
                            onClick={() => onSelectRun(experiment.run_id)}
                        >
                            <div>
                                <strong>{experiment.run_id}</strong>
                                <p>
                                    {experiment.experiment_name ?? "unknown"} ·{" "}
                                    {experiment.dataset_namespace ?? "unknown"}
                                </p>
                            </div>
                            <StatusBadge value={experiment.status} />
                        </button>
                    ))}
                </div>
            )}
        </Card>
    );
}
