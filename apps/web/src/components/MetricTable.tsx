type MetricTableProps = {
    rows: Array<{
        name: string;
        accuracy?: number;
        precision?: number;
        recall?: number;
        f1?: number;
        loss?: number;
    }>;
};

function formatMetric(value: number | undefined) {
    return typeof value === "number" ? value.toFixed(4) : "n/a";
}

export function MetricTable({ rows }: MetricTableProps) {
    return (
        <table>
            <thead>
            <tr>
                <th>Training mode</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>Loss</th>
            </tr>
            </thead>
            <tbody>
            {rows.map((row) => (
                <tr key={row.name}>
                    <td>{row.name}</td>
                    <td>{formatMetric(row.accuracy)}</td>
                    <td>{formatMetric(row.precision)}</td>
                    <td>{formatMetric(row.recall)}</td>
                    <td>{formatMetric(row.f1)}</td>
                    <td>{formatMetric(row.loss)}</td>
                </tr>
            ))}
            </tbody>
        </table>
    );
}