import React from 'react';

export interface KoOpenSplitBarProps {
  total: number | null;
  ko: number | null;
  open: number | null;
  games: number;
  maxGoalsPerGame: number;
  label?: string;
}

function formatChipTotal(total: number): { text: string; compact: boolean } {
  const rounded = Math.round(total);
  if (rounded >= 1000) {
    return { text: `${(rounded / 1000).toFixed(1)}k`, compact: true };
  }
  return { text: String(rounded), compact: false };
}

export const KoOpenLegend: React.FC = () => (
  <span className="ko-open-legend" aria-label="Left silver is Kickoff goals, center chip is total goals, right amber is Open-Play goals">
    <span className="ko-open-legend-item">
      <span className="ko-open-swatch ko" />
      <span>KO</span>
    </span>
    <span className="dim-text">◀ [Total] ▶</span>
    <span className="ko-open-legend-item">
      <span>Open</span>
      <span className="ko-open-swatch open" />
    </span>
  </span>
);

export const KoOpenSplitBar: React.FC<KoOpenSplitBarProps> = ({
  total,
  ko,
  open,
  games,
  maxGoalsPerGame,
  label,
}) => {
  if (total == null) {
    return <span className="dim-text">—</span>;
  }

  const hasSplit = ko != null || open != null;
  const safeGames = games > 0 ? games : 1;
  const koVal = Math.max(0, ko ?? 0);
  const openVal = Math.max(0, open ?? 0);
  const splitSum = koVal + openVal;

  let koPct = 0;
  let openPct = 0;

  if (hasSplit && total > 0 && maxGoalsPerGame > 0 && splitSum > 0) {
    const gpg = total / safeGames;
    const norm = Math.max(0, Math.min(1, gpg / maxGoalsPerGame));
    const totalSpanPct = Math.sqrt(norm) * 100;
    koPct = totalSpanPct * (koVal / splitSum);
    openPct = totalSpanPct * (openVal / splitSum);
  }

  const { text: chipText, compact } = formatChipTotal(total);
  const isZero = Math.round(total) === 0;
  const gpgText = games > 0 ? `${(total / games).toFixed(1)}/g across ${games}g` : null;

  const prefix = label ? `${label}: ` : '';
  let tooltip: string;
  if (hasSplit) {
    const openShare = splitSum > 0 ? Math.round((openVal / splitSum) * 100) : 0;
    const details = [
      `${koVal} KO / ${openVal} Open`,
      splitSum > 0 ? `${openShare}% Open` : null,
      gpgText,
    ]
      .filter(Boolean)
      .join(' · ');
    tooltip = `${prefix}${Math.round(total)} goals (${details})`;
  } else {
    const details = [gpgText, 'KO/Open split not recorded'].filter(Boolean).join(' · ');
    tooltip = `${prefix}${Math.round(total)} goals (${details})`;
  }

  const chipClasses = [
    'ko-open-chip',
    compact ? 'compact' : '',
    isZero ? 'zero' : '',
    !hasSplit && !isZero ? 'no-split' : '',
  ]
    .filter(Boolean)
    .join(' ');

  const trackClass = hasSplit ? '' : 'unrecorded';

  return (
    <div className="ko-open-bar" title={tooltip} aria-label={tooltip}>
      <span className={`ko-open-track left ${trackClass}`}>
        {koPct > 0 && (
          <span
            className="ko-open-fill ko"
            style={{ width: `${koPct.toFixed(2)}%`, minWidth: '2px' }}
          />
        )}
      </span>
      <span className={chipClasses}>{chipText}</span>
      <span className={`ko-open-track right ${trackClass}`}>
        {openPct > 0 && (
          <span
            className="ko-open-fill open"
            style={{ width: `${openPct.toFixed(2)}%`, minWidth: '2px' }}
          />
        )}
      </span>
    </div>
  );
};
