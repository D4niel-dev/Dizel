import { Skeleton } from "./Skeleton";

/**
 * The shape of the settings dialog while it is still filling in.
 *
 * Used by both the lazy-chunk fallback and the dialog's own "reading settings"
 * state, so the modal never swaps one placeholder for a different one — which
 * read as two different loading screens.
 */
export function SettingsSkeleton({ chrome = false }: { chrome?: boolean }) {
  return (
    <div
      className={chrome ? "settings-skeleton has-chrome" : "settings-skeleton"}
      role="status"
      aria-label="Loading settings"
    >
      {chrome && (
        <div className="ss-head">
          <Skeleton width={104} height={13} />
          <span className="ss-spacer" />
          <Skeleton width={26} height={26} radius={7} />
        </div>
      )}
      <div className="ss-main">
        {/* The real dialog already renders its nav rail, so the inline
            placeholder must not draw a second one. */}
        {chrome && (
          <div className="ss-nav">
            {[0, 1, 2, 3, 4].map((row) => (
              <Skeleton key={row} height={22} radius={6} />
            ))}
          </div>
        )}
        <div className="ss-body">
          <Skeleton width="32%" height={9} />
          <Skeleton height={30} radius={7} />
          <Skeleton width="44%" height={9} />
          <Skeleton height={30} radius={7} />
          <Skeleton width="26%" height={9} />
          <Skeleton height={64} radius={7} />
        </div>
      </div>
    </div>
  );
}
