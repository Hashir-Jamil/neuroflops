type StatusBadgeProps = {
    value: string | boolean | null | undefined;
};

export function StatusBadge({ value }: StatusBadgeProps) {
    const label = String(value ?? "unknown");

    return <span className={`status status-${label.toLowerCase()}`}>{label}</span>;
}
