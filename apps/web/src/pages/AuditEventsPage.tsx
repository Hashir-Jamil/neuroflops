import { useQuery } from "@tanstack/react-query";

import { getAuditEvents } from "../api/experiments";
import { Card } from "../components/Card";

type AuditEventsPageProps = {
    runId: string;
};

export function AuditEventsPage({ runId }: AuditEventsPageProps) {
    const { data, isLoading, error } = useQuery({
        queryKey: ["audit-events", runId],
        queryFn: () => getAuditEvents(runId),
    });

    if (isLoading) {
        return <Card title="Audit events">Loading audit events...</Card>;
    }

    if (error || !data) {
        return <Card title="Audit events">Failed to load audit events.</Card>;
    }

    return (
        <Card title="Audit events">
            <table>
                <thead>
                <tr>
                    <th>Timestamp</th>
                    <th>Event</th>
                    <th>Resource</th>
                </tr>
                </thead>
                <tbody>
                {data.events.map((event, index) => (
                    <tr key={`${event.timestamp}-${event.event_type}-${index}`}>
                        <td>{event.timestamp}</td>
                        <td>{event.event_type}</td>
                        <td>
                            {event.resource_type}/{event.resource_id}
                        </td>
                    </tr>
                ))}
                </tbody>
            </table>
        </Card>
    );
}

