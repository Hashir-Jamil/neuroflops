import { useQuery } from "@tanstack/react-query";
import {
    CartesianGrid,
    Line,
    LineChart,
    ResponsiveContainer,
    Tooltip,
    XAxis,
    YAxis,
} from "recharts";

import { getFederatedRounds } from "../api/experiments";
import { Card } from "../components/Card";
import { StatusBadge } from "../components/StatusBadge";

type FederatedRoundsPageProps = {
    runId: string;
};

export function FederatedRoundsPage({ runId }: FederatedRoundsPageProps) {
    const { data, isLoading, error } = useQuery({
        queryKey: ["federated-rounds", runId],
        queryFn: () => getFederatedRounds(runId),
    });

    if (isLoading) {
        return <Card title="Federated rounds">Loading rounds...</Card>;
    }

    if (error || !data) {
        return <Card title="Federated rounds">Failed to load federated rounds.</Card>;
    }

    const chartData = data.rounds.map((round) => ({
        round: round.round,
        f1: round.global_metrics?.val_f1 ?? null,
        accuracy: round.global_metrics?.val_accuracy ?? null,
        availableClients: round.num_available_clients ?? 0,
    }));

    return (
        <Card title="Federated rounds">
            <div className="chart">
                <ResponsiveContainer width="100%" height={260}>
                    <LineChart data={chartData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="round" />
                        <YAxis />
                        <Tooltip />
                        <Line type="monotone" dataKey="f1" name="Global F1" />
                        <Line type="monotone" dataKey="accuracy" name="Global accuracy" />
                    </LineChart>
                </ResponsiveContainer>
            </div>

            <table>
                <thead>
                <tr>
                    <th>Round</th>
                    <th>Status</th>
                    <th>Quorum</th>
                    <th>Available clients</th>
                    <th>Min clients</th>
                    <th>Global F1</th>
                </tr>
                </thead>
                <tbody>
                {data.rounds.map((round) => (
                    <tr key={round.round}>
                        <td>{round.round}</td>
                        <td>
                            <StatusBadge value={round.status ?? "unknown"} />
                        </td>
                        <td>{round.quorum_met ? "met" : "failed"}</td>
                        <td>{round.num_available_clients ?? "n/a"}</td>
                        <td>{round.min_clients ?? "n/a"}</td>
                        <td>
                            {typeof round.global_metrics?.val_f1 === "number"
                                ? round.global_metrics.val_f1.toFixed(4)
                                : "n/a"}
                        </td>
                    </tr>
                ))}
                </tbody>
            </table>
        </Card>
    );
}