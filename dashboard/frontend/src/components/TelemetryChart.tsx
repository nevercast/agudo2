import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { computeEma, formatDuration, formatSteps } from '../format';

export interface ChartPoint {
  x: number;
  y: number | null;
  iter?: number;
  label?: string;
}

export interface MultiSeriesSpec {
  id: string;
  label: string;
  color: string;
  axis?: 'left' | 'right';
  points: ChartPoint[];
  format?: (val: number) => string;
}

export interface ChartMarker {
  id: string | number;
  x: number;
  label: string;
  color?: string;
  highlighted?: boolean;
}

export interface TelemetryChartProps {
  title: string;
  xMode: 'steps' | 'wall';
  emaAlpha: number;
  series: MultiSeriesSpec[];
  zoomXRange: [number, number] | null;
  onZoomXChange: (range: [number, number] | null) => void;
  leftDomain?: [number, number];
  rightDomain?: [number, number];
  referenceLineLeft?: { value: number; label?: string };
  markers?: ChartMarker[];
  highlighted?: boolean;
  showPoints?: boolean;
}

function niceTicks(min: number, max: number, count = 4): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  let lo = min;
  let hi = max;
  if (Math.abs(hi - lo) < 1e-12) {
    const pad = Math.abs(lo) * 0.1 || 1;
    lo -= pad;
    hi += pad;
  }
  const span = hi - lo;
  const rawStep = span / Math.max(1, count);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let step = mag;
  if (norm > 5) step = 10 * mag;
  else if (norm > 2) step = 5 * mag;
  else if (norm > 1) step = 2 * mag;

  const start = Math.ceil((lo - 1e-9) / step) * step;
  const ticks: number[] = [];
  for (let v = start; v <= hi + step * 0.01; v += step) {
    ticks.push(Number(v.toPrecision(10)));
    if (ticks.length > 8) break;
  }
  return ticks.length ? ticks : [lo, hi];
}

function defaultFormatAxis(val: number): string {
  if (!Number.isFinite(val)) return '—';
  const abs = Math.abs(val);
  if (abs >= 100000) return `${(val / 1000).toFixed(0)}K`;
  if (abs >= 1000) return `${(val / 1000).toFixed(1)}K`;
  if (abs >= 10) return val.toFixed(1);
  if (abs >= 1) return val.toFixed(2);
  if (abs === 0) return '0';
  return val.toFixed(3);
}

function formatAxisTickForScale(val: number, ticks: number[]): string {
  if (!Number.isFinite(val)) return '—';
  const abs = Math.abs(val);
  if (abs === 0) return '0';
  if (abs >= 1000) return defaultFormatAxis(val);
  let minGap = Infinity;
  for (let i = 1; i < ticks.length; i++) {
    const g = Math.abs(ticks[i] - ticks[i - 1]);
    if (g > 1e-12 && g < minGap) minGap = g;
  }
  if (minGap < 0.0005) return val.toFixed(5);
  if (minGap < 0.005) return val.toFixed(4);
  if (minGap < 0.05) return val.toFixed(3);
  return defaultFormatAxis(val);
}

function filterSpacedTicks(
  ticks: number[],
  toY: (v: number) => number,
  minPxGap = 24
): number[] {
  const out: number[] = [];
  let lastY = Infinity;
  // Ticks are ascending in value -> descending in SVG Y
  for (const t of ticks) {
    const y = toY(t);
    if (!Number.isFinite(y)) continue;
    if (Math.abs(lastY - y) >= minPxGap) {
      out.push(t);
      lastY = y;
    }
  }
  return out;
}

function findNearestPoint(points: ChartPoint[], targetX: number): { idx: number; pt: ChartPoint } | null {
  if (points.length === 0) return null;
  let lo = 0;
  let hi = points.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].x < targetX) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(points[lo - 1].x - targetX) < Math.abs(points[lo].x - targetX)) {
    lo -= 1;
  }
  return { idx: lo, pt: points[lo] };
}

export const TelemetryChart: React.FC<TelemetryChartProps> = ({
  title,
  xMode,
  emaAlpha,
  series,
  zoomXRange,
  onZoomXChange,
  leftDomain,
  rightDomain,
  referenceLineLeft,
  markers = [],
  highlighted = false,
  showPoints = false,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const touchHideTimerRef = useRef<number | null>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 300, h: 228 });
  const [hoverXVal, setHoverXVal] = useState<number | null>(null);
  const [dragStartPx, setDragStartPx] = useState<number | null>(null);
  const [dragCurrPx, setDragCurrPx] = useState<number | null>(null);

  useLayoutEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const w = Math.round(el.clientWidth);
    const h = Math.round(el.clientHeight || 228);
    if (w > 60) {
      setSize((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));
    }
  }, []);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect && rect.width > 60) {
        const w = Math.round(rect.width);
        const h = Math.round(rect.height || 228);
        setSize((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));
      }
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      if (touchHideTimerRef.current !== null) {
        window.clearTimeout(touchHideTimerRef.current);
      }
    };
  }, []);

  const hasRightAxis = series.some((s) => s.axis === 'right');
  const leftAxisColors = Array.from(
    new Set(series.filter((s) => (s.axis ?? 'left') === 'left').map((s) => s.color))
  );
  const rightAxisColors = Array.from(
    new Set(series.filter((s) => s.axis === 'right').map((s) => s.color))
  );
  const leftTickFill =
    hasRightAxis && leftAxisColors.length === 1 ? leftAxisColors[0] : '#5A6270';
  const leftTickOpacity = hasRightAxis && leftAxisColors.length === 1 ? 0.85 : 1;
  const rightTickFill =
    hasRightAxis && rightAxisColors.length === 1 ? rightAxisColors[0] : '#5A6270';
  const rightTickOpacity = hasRightAxis && rightAxisColors.length === 1 ? 0.72 : 1;
  const padL = 50;
  const padR = hasRightAxis ? 48 : 16;
  const padT = 14;
  const padB = 26;
  const plotW = Math.max(80, size.w - padL - padR);
  const plotH = Math.max(80, size.h - padT - padB);

  const prepared = useMemo(() => {
    return series.map((s) => {
      const cleanPts = s.points.filter((p) => Number.isFinite(p.x));
      const rawVals = cleanPts.map((p) =>
        p.y != null && Number.isFinite(p.y) ? p.y : null
      );
      const smoothedVals = emaAlpha > 0 ? computeEma(rawVals, emaAlpha) : rawVals;

      const visibleIndices: number[] = [];
      for (let i = 0; i < cleanPts.length; i++) {
        const x = cleanPts[i].x;
        if (!zoomXRange || (x >= zoomXRange[0] && x <= zoomXRange[1])) {
          visibleIndices.push(i);
        }
      }

      const visPts = visibleIndices.map((i) => cleanPts[i]);
      const visRaw = visibleIndices.map((i) => rawVals[i]);
      const visSmooth = visibleIndices.map((i) => smoothedVals[i]);
      return { spec: s, pts: visPts, raw: visRaw, smooth: visSmooth };
    });
  }, [series, emaAlpha, zoomXRange]);

  const { xMin, xMax, hasAnyPoint } = useMemo(() => {
    let mn = Infinity;
    let mx = -Infinity;
    for (const s of prepared) {
      for (const p of s.pts) {
        if (p.x < mn) mn = p.x;
        if (p.x > mx) mx = p.x;
      }
    }
    if (!Number.isFinite(mn) || !Number.isFinite(mx)) {
      return { xMin: 0, xMax: 1, hasAnyPoint: false };
    }
    if (Math.abs(mx - mn) < 1e-9) {
      return { xMin: mn - 1, xMax: mx + 1, hasAnyPoint: true };
    }
    return { xMin: mn, xMax: mx, hasAnyPoint: true };
  }, [prepared]);

  const { leftMin, leftMax, rightMin, rightMax } = useMemo(() => {
    const calc = (axis: 'left' | 'right', fixed?: [number, number]) => {
      if (fixed) return { min: fixed[0], max: fixed[1] };
      let mn = Infinity;
      let mx = -Infinity;
      for (const sd of prepared) {
        if ((sd.spec.axis ?? 'left') !== axis) continue;
        for (const v of sd.smooth) {
          if (v != null && Number.isFinite(v)) {
            if (v < mn) mn = v;
            if (v > mx) mx = v;
          }
        }
      }
      if (axis === 'left' && referenceLineLeft) {
        mn = Math.min(mn, referenceLineLeft.value);
        mx = Math.max(mx, referenceLineLeft.value);
      }
      if (!Number.isFinite(mn) || !Number.isFinite(mx)) return { min: 0, max: 1 };
      const pad = (mx - mn) * 0.08 || Math.abs(mx) * 0.1 || 0.5;
      const pMin = mn >= 0 ? Math.max(0, mn - pad) : mn - pad;
      return { min: pMin, max: mx + pad };
    };
    const l = calc('left', leftDomain);
    const r = calc('right', rightDomain);
    return { leftMin: l.min, leftMax: l.max, rightMin: r.min, rightMax: r.max };
  }, [prepared, emaAlpha, leftDomain, rightDomain, referenceLineLeft]);

  const xSpan = Math.max(1e-9, xMax - xMin);
  const toX = (xVal: number): number => {
    const px = padL + ((xVal - xMin) / xSpan) * plotW;
    return Number.isFinite(px) ? Math.max(padL, Math.min(padL + plotW, px)) : padL;
  };
  const toY = (val: number, axis: 'left' | 'right'): number => {
    const mn = axis === 'right' ? rightMin : leftMin;
    const mx = axis === 'right' ? rightMax : leftMax;
    const ratio = (val - mn) / Math.max(1e-9, mx - mn);
    const clamped = Math.max(0, Math.min(1, ratio));
    const py = padT + plotH - clamped * plotH;
    return Number.isFinite(py) ? py : padT + plotH;
  };

  const buildPath = (pts: ChartPoint[], vals: Array<number | null>, axis: 'left' | 'right'): string => {
    let d = '';
    let open = false;
    for (let i = 0; i < pts.length; i++) {
      const v = vals[i];
      if (v == null || !Number.isFinite(v) || !Number.isFinite(pts[i].x)) {
        open = false;
        continue;
      }
      const x = toX(pts[i].x).toFixed(1);
      const y = toY(v, axis).toFixed(1);
      d += open ? `L${x},${y}` : `M${x},${y}`;
      open = true;
    }
    return d;
  };

  const leftTicks = useMemo(
    () => filterSpacedTicks(niceTicks(leftMin, leftMax, 4), (v) => toY(v, 'left'), 26),
    [leftMin, leftMax, plotH]
  );
  const rightTicks = useMemo(
    () =>
      hasRightAxis
        ? filterSpacedTicks(niceTicks(rightMin, rightMax, 4), (v) => toY(v, 'right'), 26)
        : [],
    [hasRightAxis, rightMin, rightMax, plotH]
  );

  const xTicks = useMemo(() => {
    if (!hasAnyPoint) return [];
    const count = plotW < 280 ? 3 : 4;
    const out: Array<{ x: number; label: string }> = [];
    for (let i = 0; i <= count; i++) {
      const val = xMin + (xSpan * i) / count;
      const px = padL + (plotW * i) / count;
      out.push({
        x: px,
        label: xMode === 'wall' ? formatDuration(val) : formatSteps(val),
      });
    }
    return out;
  }, [hasAnyPoint, xMin, xSpan, plotW, xMode]);

  const updateHoverFromClientX = (clientX: number) => {
    const el = containerRef.current;
    if (!el || !hasAnyPoint) return;
    const rect = el.getBoundingClientRect();
    const relX = Math.max(padL, Math.min(padL + plotW, clientX - rect.left));
    const ratio = (relX - padL) / plotW;
    setHoverXVal(xMin + ratio * xSpan);
  };

  const handleTouchStartOrMove = (e: React.TouchEvent<HTMLDivElement>) => {
    if (!hasAnyPoint || e.touches.length !== 1) return;
    if (touchHideTimerRef.current !== null) {
      window.clearTimeout(touchHideTimerRef.current);
      touchHideTimerRef.current = null;
    }
    updateHoverFromClientX(e.touches[0].clientX);
  };

  const handleTouchEnd = () => {
    if (touchHideTimerRef.current !== null) {
      window.clearTimeout(touchHideTimerRef.current);
    }
    touchHideTimerRef.current = window.setTimeout(() => {
      setHoverXVal(null);
      touchHideTimerRef.current = null;
    }, 2400);
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = containerRef.current;
    if (!el || !hasAnyPoint) return;
    const rect = el.getBoundingClientRect();
    const relX = Math.max(padL, Math.min(padL + plotW, e.clientX - rect.left));
    if (dragStartPx !== null) {
      setDragCurrPx(relX);
    }
    const ratio = (relX - padL) / plotW;
    setHoverXVal(xMin + ratio * xSpan);
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !hasAnyPoint) return;
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const relX = Math.max(padL, Math.min(padL + plotW, e.clientX - rect.left));
    setDragStartPx(relX);
    setDragCurrPx(relX);
  };

  const handleMouseUp = () => {
    if (
      dragStartPx !== null &&
      dragCurrPx !== null &&
      Math.abs(dragCurrPx - dragStartPx) > 14 &&
      hasAnyPoint
    ) {
      const px1 = Math.min(dragStartPx, dragCurrPx);
      const px2 = Math.max(dragStartPx, dragCurrPx);
      const x1 = xMin + ((px1 - padL) / plotW) * xSpan;
      const x2 = xMin + ((px2 - padL) / plotW) * xSpan;
      if (Number.isFinite(x1) && Number.isFinite(x2) && x2 > x1) {
        onZoomXChange([x1, x2]);
      }
    }
    setDragStartPx(null);
    setDragCurrPx(null);
  };

  const hoverMatches = useMemo(() => {
    if (hoverXVal === null) return [];
    return prepared.map((sd) => {
      const found = findNearestPoint(sd.pts, hoverXVal);
      if (!found) return { spec: sd.spec, val: null, pt: null };
      const val = sd.smooth[found.idx];
      return { spec: sd.spec, val: val ?? null, pt: found.pt };
    });
  }, [hoverXVal, prepared]);

  const hoverPx = hoverXVal !== null && Number.isFinite(hoverXVal) ? toX(hoverXVal) : null;
  const tooltipOnLeft = hoverPx !== null && hoverPx > size.w * 0.6;

  const visibleMarkers = useMemo(
    () =>
      markers.filter(
        (m) => Number.isFinite(m.x) && m.x >= xMin && m.x <= xMax
      ),
    [markers, xMin, xMax]
  );

  return (
    <div className={`chart-card ${highlighted ? 'highlighted' : ''}`}>
      <div className="chart-header">
        <div className="chart-title">{title}</div>
        <div className="chart-legend">
          {prepared.map((sd) => {
            let lastVal: number | null = null;
            for (let i = sd.smooth.length - 1; i >= 0; i--) {
              if (sd.smooth[i] != null) {
                lastVal = sd.smooth[i];
                break;
              }
            }
            const formatted =
              lastVal != null
                ? sd.spec.format
                  ? sd.spec.format(lastVal)
                  : defaultFormatAxis(lastVal)
                : '—';
            return (
              <span
                key={sd.spec.id}
                className="legend-item"
                title={emaAlpha > 0 ? `${sd.spec.label} (EMA ${emaAlpha} latest)` : `${sd.spec.label} (raw latest)`}
              >
                <span className="legend-swatch" style={{ backgroundColor: sd.spec.color }} />
                <span>{sd.spec.label}</span>
                <span className="mono" style={{ color: '#EAECEF' }}>
                  {formatted}
                </span>
              </span>
            );
          })}
        </div>
      </div>

      <div
        ref={containerRef}
        className="chart-canvas-wrap"
        onMouseMove={handleMouseMove}
        onMouseDown={handleMouseDown}
        onMouseUp={handleMouseUp}
        onMouseLeave={() => {
          setHoverXVal(null);
          setDragStartPx(null);
          setDragCurrPx(null);
        }}
        onTouchStart={handleTouchStartOrMove}
        onTouchMove={handleTouchStartOrMove}
        onTouchEnd={handleTouchEnd}
        onTouchCancel={() => setHoverXVal(null)}
        onDoubleClick={() => onZoomXChange(null)}
        style={{ cursor: 'crosshair' }}
      >
        {!hasAnyPoint ? (
          <div className="empty-state" style={{ height: '100%', padding: '80px 12px', border: 'none' }}>
            No samples in range
          </div>
        ) : (
          <svg
            width="100%"
            height={size.h}
            viewBox={`0 0 ${size.w} ${size.h}`}
            style={{ display: 'block', maxWidth: '100%' }}
          >
            <defs>
              <clipPath id={`clip-${title.replace(/[^a-z0-9]/gi, '')}-${size.w}`}>
                <rect x={padL} y={padT} width={plotW} height={plotH} />
              </clipPath>
            </defs>
            {leftTicks.map((t) => {
              const y = toY(t, 'left');
              return (
                <g key={`lt-${t}`}>
                  <line
                    x1={padL}
                    x2={padL + plotW}
                    y1={y}
                    y2={y}
                    stroke="#232730"
                    strokeOpacity={0.65}
                    strokeWidth={1}
                  />
                  <text
                    x={padL - 7}
                    y={y + 3}
                    textAnchor="end"
                    fill={leftTickFill}
                    fillOpacity={leftTickOpacity}
                    fontSize={10}
                    className="tabular"
                  >
                    {formatAxisTickForScale(t, leftTicks)}
                  </text>
                </g>
              );
            })}

            {rightTicks.map((t) => {
              const y = toY(t, 'right');
              return (
                <text
                  key={`rt-${t}`}
                  x={padL + plotW + 7}
                  y={y + 3}
                  textAnchor="start"
                  fill={rightTickFill}
                  fillOpacity={rightTickOpacity}
                  fontSize={10}
                  className="tabular"
                >
                  {formatAxisTickForScale(t, rightTicks)}
                </text>
              );
            })}

            {xTicks.map((xt, idx) => (
              <g key={`xt-${idx}`}>
                <line
                  x1={xt.x}
                  x2={xt.x}
                  y1={padT + plotH}
                  y2={padT + plotH + 4}
                  stroke="#2E3340"
                  strokeWidth={1}
                />
                <text
                  x={xt.x}
                  y={padT + plotH + 16}
                  textAnchor={idx === 0 ? 'start' : idx === xTicks.length - 1 ? 'end' : 'middle'}
                  fill="#5A6270"
                  fontSize={10}
                  className="tabular"
                >
                  {xt.label}
                </text>
              </g>
            ))}

            <line
              x1={padL}
              x2={padL + plotW}
              y1={padT + plotH}
              y2={padT + plotH}
              stroke="#232730"
              strokeWidth={1}
            />

            {referenceLineLeft && (
              <g>
                <line
                  x1={padL}
                  x2={padL + plotW}
                  y1={toY(referenceLineLeft.value, 'left')}
                  y2={toY(referenceLineLeft.value, 'left')}
                  stroke="#5A6270"
                  strokeDasharray="4 4"
                  strokeWidth={1}
                />
                {referenceLineLeft.label && (
                  <text
                    x={padL + plotW - 4}
                    y={toY(referenceLineLeft.value, 'left') - 4}
                    textAnchor="end"
                    fill="#9AA2B1"
                    stroke="#101216"
                    strokeWidth={3.5}
                    paintOrder="stroke"
                    fontSize={10}
                  >
                    {referenceLineLeft.label}
                  </text>
                )}
              </g>
            )}

            {/* Alert vertical crossing markers */}
            {visibleMarkers.map((m) => {
              const mx = toX(m.x);
              const mkColor = m.highlighted ? '#FFB443' : (m.color ?? '#F59E2D');
              return (
                <g key={`mk-${m.id}`}>
                  <line
                    x1={mx}
                    x2={mx}
                    y1={padT}
                    y2={padT + plotH}
                    stroke={mkColor}
                    strokeDasharray={m.highlighted ? undefined : '3 3'}
                    strokeWidth={m.highlighted ? 1.6 : 1}
                    strokeOpacity={m.highlighted ? 0.95 : 0.72}
                  />
                  <text
                    x={mx + (mx > padL + plotW * 0.72 ? -5 : 5)}
                    y={padT + 10}
                    textAnchor={mx > padL + plotW * 0.72 ? 'end' : 'start'}
                    fill={mkColor}
                    stroke="#101216"
                    strokeWidth={3}
                    paintOrder="stroke"
                    fontSize={10}
                  >
                    {m.label}
                  </text>
                </g>
              );
            })}

            {emaAlpha > 0 && (
              <g clipPath={`url(#clip-${title.replace(/[^a-z0-9]/gi, '')}-${size.w})`}>
                {prepared.map((sd) => {
                  const path = buildPath(sd.pts, sd.raw, sd.spec.axis ?? 'left');
                  const rawOpacity = sd.pts.length > 300 ? 0.1 : 0.16;
                  return path ? (
                    <path
                      key={`raw-${sd.spec.id}`}
                      d={path}
                      fill="none"
                      stroke={sd.spec.color}
                      strokeOpacity={rawOpacity}
                      strokeWidth={1}
                    />
                  ) : null;
                })}
              </g>
            )}

            {prepared.map((sd) => {
              const path = buildPath(sd.pts, sd.smooth, sd.spec.axis ?? 'left');
              const axis = sd.spec.axis ?? 'left';
              return (
                <g key={`line-${sd.spec.id}`}>
                  {path && (
                    <path
                      d={path}
                      fill="none"
                      stroke={sd.spec.color}
                      strokeWidth={1.65}
                      strokeLinejoin="round"
                      strokeLinecap="round"
                    />
                  )}
                  {showPoints &&
                    sd.pts.map((pt, i) => {
                      const v = sd.smooth[i];
                      if (v == null || !Number.isFinite(v) || !Number.isFinite(pt.x)) return null;
                      return (
                        <circle
                          key={`pt-${sd.spec.id}-${i}`}
                          cx={toX(pt.x)}
                          cy={toY(v, axis)}
                          r={3.2}
                          fill={sd.spec.color}
                          stroke="#08090B"
                          strokeWidth={1.2}
                        />
                      );
                    })}
                </g>
              );
            })}

            {dragStartPx !== null && dragCurrPx !== null && Math.abs(dragCurrPx - dragStartPx) > 4 && (
              <rect
                x={Math.min(dragStartPx, dragCurrPx)}
                y={padT}
                width={Math.abs(dragCurrPx - dragStartPx)}
                height={plotH}
                fill="rgba(245, 158, 45, 0.14)"
                stroke="#F59E2D"
                strokeWidth={1}
              />
            )}

            {hoverPx !== null && (
              <g>
                <line
                  x1={hoverPx}
                  x2={hoverPx}
                  y1={padT}
                  y2={padT + plotH}
                  stroke="#2E3340"
                  strokeWidth={1}
                />
                {hoverMatches.map((hm) => {
                  if (hm.val == null || !hm.pt) return null;
                  const cx = toX(hm.pt.x);
                  const cy = toY(hm.val, hm.spec.axis ?? 'left');
                  return (
                    <circle
                      key={`dot-${hm.spec.id}`}
                      cx={cx}
                      cy={cy}
                      r={3}
                      fill={hm.spec.color}
                      stroke="#08090B"
                      strokeWidth={1.2}
                    />
                  );
                })}
              </g>
            )}
          </svg>
        )}

        {hoverPx !== null && hoverXVal !== null && hoverMatches.some((h) => h.pt) && (
          <div
            className="chart-tooltip"
            style={
              tooltipOnLeft
                ? { right: `${size.w - hoverPx + 10}px` }
                : { left: `${hoverPx + 10}px` }
            }
          >
            <div className="chart-tooltip-x">
              {(() => {
                const matched = hoverMatches.find((hm) => hm.pt)?.pt;
                const xStr =
                  xMode === 'wall'
                    ? formatDuration(matched ? matched.x : hoverXVal)
                    : formatSteps(matched ? matched.x : hoverXVal);
                return matched?.label ? `${matched.label} · ${xStr}` : xStr;
              })()}
            </div>
            {hoverMatches.map((hm) => {
              const formatted =
                hm.val != null
                  ? hm.spec.format
                    ? hm.spec.format(hm.val)
                    : defaultFormatAxis(hm.val)
                  : '—';
              return (
                <div key={`tt-${hm.spec.id}`} className="chart-tooltip-row">
                  <span style={{ color: hm.spec.color }}>{hm.spec.label}</span>
                  <span className="mono">{formatted}</span>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
