/** The Agent surface's mark: a small orbit around a four-point spark. */
export function AgentMark({
  size = 20,
  className = "",
}: {
  size?: number;
  className?: string;
}) {
  return (
    <svg
      className={"ag-mark " + className}
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      aria-hidden="true"
      focusable="false"
    >
      <circle
        className="ag-mark-orbit"
        cx="20"
        cy="20"
        r="15"
        stroke="currentColor"
        strokeOpacity="0.34"
        strokeWidth="1.4"
        strokeDasharray="3 6.4"
      />
      <circle cx="34" cy="20" r="2.1" fill="currentColor" fillOpacity="0.85" />
      <path
        className="ag-mark-star"
        d="M20 7.2c.7 6.9 5.9 12.1 12.8 12.8-6.9.7-12.1 5.9-12.8 12.8-.7-6.9-5.9-12.1-12.8-12.8C14.1 19.3 19.3 14.1 20 7.2Z"
        fill="currentColor"
      />
      <circle cx="20" cy="20" r="2.5" fill="var(--bg-panel, #1e1f20)" />
    </svg>
  );
}
