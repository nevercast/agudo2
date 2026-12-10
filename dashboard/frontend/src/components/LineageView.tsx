import React, { useCallback, useMemo, useRef, useState } from 'react';
import { formatFixed, formatPct, formatSteps } from '../format';
import type { LineageNode, LineageResponse } from '../types';

interface LineageViewProps {
  lineage: LineageResponse | null;
  selectedRunIds: string[];
  onToggleRunSelect: (runId: string) => void;
  onCompareInTraining: () => void;
  onCompareInBenchmarks: () => void;
  loading: boolean;
}

interface PositionedNode {
  node: LineageNode;
  x: number;
  y: number;
}

interface DragState {
  pointerId: number;
  startX: number;
  startY: number;
  startScrollLeft: number;
  startScrollTop: number;
  startWindowY: number;
  moved: boolean;
}

const NODE_W = 280;
const NODE_H = 84;
const COL_GAP = 104;
const ROW_GAP = 22;
const ISLAND_GAP = 42;
const MIN_ZOOM = 0.4;
const MAX_ZOOM = 1.5;

function wrapNodeLabel(label: string, maxChars = 30): [string, string | null] {
  if (label.length <= maxChars) return [label, null];
  // Prefer breaking cleanly on a delimiter (-, _, @, /, space) near maxChars
  let splitIdx = -1;
  for (let i = maxChars; i >= Math.floor(maxChars * 0.45); i--) {
    const ch = label[i - 1];
    if (ch === '-' || ch === '_' || ch === '/' || ch === ' ') {
      splitIdx = i;
      break;
    }
    if (label[i] === '@') {
      splitIdx = i;
      break;
    }
  }
  if (splitIdx === -1) splitIdx = maxChars;
  const line1 = label.slice(0, splitIdx).trimEnd();
  let line2 = label.slice(splitIdx).trimStart();
  if (line2.length > maxChars) {
    // Preserve the distinguishing suffix at the end via middle ellipsis
    const keepHead = Math.floor((maxChars - 1) * 0.35);
    const keepTail = maxChars - 1 - keepHead;
    line2 = `${line2.slice(0, keepHead)}…${line2.slice(-keepTail)}`;
  }
  return [line1, line2 || null];
}

function formatEdgeLabel(relation: string, branchStep?: number | null): string {
  const shortRel =
    relation === 'init_from_bundle'
      ? 'branch'
      : relation === 'init_actor_from_bundle'
        ? 'actor'
        : relation || 'branch';
  if (branchStep != null && branchStep > 0) {
    return `${shortRel} @ ${formatSteps(branchStep)}`;
  }
  return shortRel;
}

export const LineageView: React.FC<LineageViewProps> = ({
  lineage,
  selectedRunIds,
  onToggleRunSelect,
  onCompareInTraining,
  onCompareInBenchmarks,
  loading,
}) => {
  const canvasRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<DragState | null>(null);
  const suppressClickRef = useRef(false);
  const [isDragging, setIsDragging] = useState(false);
  const [zoom, setZoom] = useState(1);

  const layout = useMemo(() => {
    const nodes = lineage?.nodes ?? [];
    const edges = lineage?.edges ?? [];
    if (nodes.length === 0) {
      return {
        placed: [] as PositionedNode[],
        edges: [] as Array<{ x1: number; y1: number; x2: number; y2: number; label: string; isMidRun: boolean }>,
        width: 640,
        height: 320,
      };
    }

    const byId = new Map<string, LineageNode>();
    const children = new Map<string, string[]>();
    const hasParent = new Set<string>();

    for (const n of nodes) {
      byId.set(n.id, n);
      children.set(n.id, []);
    }
    for (const e of edges) {
      if (byId.has(e.source) && byId.has(e.target) && e.source !== e.target) {
        children.get(e.source)!.push(e.target);
        hasParent.add(e.target);
      }
    }

    const nodeTs = (n: LineageNode | undefined): number => {
      if (!n?.created_at) return 0;
      const ms = Date.parse(n.created_at);
      return Number.isFinite(ms) ? ms : 0;
    };

    const subtreeTsCache = new Map<string, number>();
    const subtreeLatestTs = (id: string, stack = new Set<string>()): number => {
      const cached = subtreeTsCache.get(id);
      if (cached !== undefined) return cached;
      if (stack.has(id)) return nodeTs(byId.get(id));
      stack.add(id);
      let best = nodeTs(byId.get(id));
      for (const cid of children.get(id) ?? []) {
        best = Math.max(best, subtreeLatestTs(cid, stack));
      }
      subtreeTsCache.set(id, best);
      return best;
    };

    const compareChronoDesc = (aId: string, bId: string): number => {
      const stDiff = subtreeLatestTs(bId) - subtreeLatestTs(aId);
      if (stDiff !== 0) return stDiff;
      const na = byId.get(aId);
      const nb = byId.get(bId);
      const tsDiff = nodeTs(nb) - nodeTs(na);
      if (tsDiff !== 0) return tsDiff;
      return (na?.label ?? '').localeCompare(nb?.label ?? '');
    };

    const roots = nodes
      .filter((n) => !hasParent.has(n.id))
      .sort((a, b) => compareChronoDesc(a.id, b.id));

    const placedMap = new Map<string, PositionedNode>();
    const visited = new Set<string>();
    let cursorY = 24;
    let maxCol = 0;

    const placeSubtree = (id: string, depth: number): number => {
      if (visited.has(id)) return placedMap.get(id)?.y ?? cursorY;
      visited.add(id);
      maxCol = Math.max(maxCol, depth);

      const kids = (children.get(id) ?? []).filter((cid) => !visited.has(cid));
      kids.sort(compareChronoDesc);

      let y: number;
      if (kids.length === 0) {
        y = cursorY;
        cursorY += NODE_H + ROW_GAP;
      } else {
        const childYs = kids.map((cid) => placeSubtree(cid, depth + 1));
        y = (childYs[0] + childYs[childYs.length - 1]) / 2;
      }

      const x = 24 + depth * (NODE_W + COL_GAP);
      placedMap.set(id, { node: byId.get(id)!, x, y });
      return y;
    };

    roots.forEach((r, idx) => {
      if (idx > 0) cursorY += ISLAND_GAP - ROW_GAP;
      placeSubtree(r.id, 0);
    });
    // Place any cycle/unvisited nodes cleanly
    for (const n of nodes) {
      if (!visited.has(n.id)) {
        placeSubtree(n.id, 0);
      }
    }

    const placed = Array.from(placedMap.values());
    const edgeLines = edges
      .map((e) => {
        const src = placedMap.get(e.source);
        const dst = placedMap.get(e.target);
        if (!src || !dst) return null;
        const isMidRun =
          e.branch_step != null &&
          e.branch_step > 0 &&
          src.node.step > 0 &&
          e.branch_step < src.node.step * 0.98;
        return {
          x1: src.x + NODE_W,
          y1: src.y + NODE_H / 2,
          x2: dst.x,
          y2: dst.y + NODE_H / 2,
          label: formatEdgeLabel(e.relation, e.cumulative_branch_step ?? e.branch_step),
          isMidRun,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);

    const width = Math.max(720, 48 + maxCol * (NODE_W + COL_GAP) + NODE_W);
    const height = Math.max(360, cursorY + 24);
    return { placed, edges: edgeLines, width, height };
  }, [lineage]);

  // Mouse-only click-and-drag panning on desktop; touch uses native browser
  // horizontal scroll + vertical page scroll + pinch-zoom untouched.
  const handlePointerDown = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType !== 'mouse' || e.button !== 0) return;
    const el = canvasRef.current;
    if (!el) return;
    dragRef.current = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startScrollLeft: el.scrollLeft,
      startScrollTop: el.scrollTop,
      startWindowY: window.scrollY,
      moved: false,
    };
  }, []);

  const handlePointerMove = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    const el = canvasRef.current;
    if (!drag || !el || drag.pointerId !== e.pointerId) return;

    const dx = e.clientX - drag.startX;
    const dy = e.clientY - drag.startY;

    if (!drag.moved) {
      if (Math.hypot(dx, dy) < 5) return;
      drag.moved = true;
      setIsDragging(true);
      try {
        el.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if capture fails on detached element
      }
    }

    el.scrollLeft = drag.startScrollLeft - dx;
    if (el.scrollHeight > el.clientHeight + 2) {
      el.scrollTop = drag.startScrollTop - dy;
    } else {
      window.scrollTo(window.scrollX, Math.max(0, drag.startWindowY - dy));
    }
  }, []);

  const finishDrag = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    const el = canvasRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;

    if (drag.moved) {
      suppressClickRef.current = true;
      window.setTimeout(() => {
        suppressClickRef.current = false;
      }, 0);
      if (el && el.hasPointerCapture(e.pointerId)) {
        try {
          el.releasePointerCapture(e.pointerId);
        } catch {
          // Ignore
        }
      }
      setIsDragging(false);
    }
    dragRef.current = null;
  }, []);

  const handleClickCapture = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    if (suppressClickRef.current) {
      e.stopPropagation();
      e.preventDefault();
      suppressClickRef.current = false;
    }
  }, []);

  const handleFitWidth = useCallback(() => {
    const el = canvasRef.current;
    if (!el || layout.width <= 0) return;
    const avail = Math.max(280, el.clientWidth - 36);
    const fitted = Math.min(1, Math.max(MIN_ZOOM, Math.floor((avail / layout.width) * 100) / 100));
    setZoom(fitted);
    el.scrollLeft = 0;
  }, [layout.width]);

  const adjustZoom = useCallback((delta: number) => {
    setZoom((prev) => Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, Math.round((prev + delta) * 100) / 100)));
  }, []);

  if (!lineage && loading) {
    return <div className="empty-state">Loading lineage tree…</div>;
  }

  const scaledWidth = Math.round(layout.width * zoom);
  const scaledHeight = Math.round(layout.height * zoom);

  return (
    <>
      <div className="section-toolbar">
        <div className="toolbar-group">
          <div className="section-label">Model Lineage Tree</div>
          <span className="muted-text" style={{ fontSize: '12px' }}>
            Drag to pan · click nodes to select ({selectedRunIds.length} selected)
          </span>
        </div>
        <div className="toolbar-group">
          <div className="segmented" role="group" aria-label="Lineage scale">
            <button
              type="button"
              className="seg-btn"
              onClick={() => adjustZoom(-0.15)}
              disabled={zoom <= MIN_ZOOM}
              title="Zoom out"
            >
              −
            </button>
            <button
              type="button"
              className={`seg-btn ${Math.abs(zoom - 1) < 0.005 ? 'active' : ''}`}
              onClick={() => setZoom(1)}
              title="Reset to 100%"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              className="seg-btn"
              onClick={() => adjustZoom(0.15)}
              disabled={zoom >= MAX_ZOOM}
              title="Zoom in"
            >
              +
            </button>
            <button
              type="button"
              className="seg-btn"
              onClick={handleFitWidth}
              title="Fit full lineage width in view"
            >
              Fit
            </button>
          </div>
          <button
            type="button"
            className="btn-control"
            disabled={selectedRunIds.length === 0}
            onClick={onCompareInTraining}
          >
            Compare in Training
          </button>
          <button
            type="button"
            className="btn-primary"
            style={{ height: '30px' }}
            disabled={selectedRunIds.length === 0}
            onClick={onCompareInBenchmarks}
          >
            Compare in Benchmarks
          </button>
        </div>
      </div>

      {layout.placed.length === 0 ? (
        <div className="empty-state">
          No runs or checkpoints recorded yet. Once runs push lineage metadata, their family tree appears here.
        </div>
      ) : (
        <div
          ref={canvasRef}
          className={`lineage-canvas ${isDragging ? 'dragging' : ''}`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={finishDrag}
          onPointerCancel={finishDrag}
          onClickCapture={handleClickCapture}
        >
          <svg
            viewBox={`0 0 ${layout.width} ${layout.height}`}
            width={scaledWidth}
            height={scaledHeight}
            style={{ display: 'block' }}
          >
            {layout.edges.map((e, i) => {
              const midX = (e.x1 + e.x2) / 2;
              const d = `M ${e.x1} ${e.y1} C ${midX} ${e.y1}, ${midX} ${e.y2}, ${e.x2} ${e.y2}`;
              return (
                <g key={`edge-${i}`}>
                  <path
                    d={d}
                    fill="none"
                    stroke={e.isMidRun ? '#E5942B' : '#7C8698'}
                    strokeDasharray={e.isMidRun ? '5 3' : undefined}
                    strokeWidth={e.isMidRun ? 1.8 : 1.65}
                  />
                  {e.label && (
                    <text
                      x={midX}
                      y={(e.y1 + e.y2) / 2 - 5}
                      textAnchor="middle"
                      fill={e.isMidRun ? '#FFB443' : '#C6CDD9'}
                      stroke="#0A0C10"
                      strokeWidth={3.5}
                      paintOrder="stroke"
                      fontSize={10}
                      fontWeight={500}
                      className="tabular"
                    >
                      {e.label}
                    </text>
                  )}
                </g>
              );
            })}

            {layout.placed.map(({ node, x, y }) => {
              const isSelectable = Boolean(node.run_id);
              const isSelected = Boolean(node.run_id && selectedRunIds.includes(node.run_id));
              const isRunning = node.status === 'running';
              const border = isSelected
                ? '#FFB443'
                : isRunning
                  ? '#F59E2D'
                  : '#4E5768';
              const bg = isSelected
                ? '#1E1810'
                : isRunning
                  ? '#181510'
                  : '#14171F';

              const [labelLine1, labelLine2] = wrapNodeLabel(node.label, 33);
              const cumBase = node.cumulative_base_steps ?? 0;
              const cumTotal = node.cumulative_step ?? node.step;

              return (
                <g
                  key={node.id}
                  className={`lineage-node ${isSelectable ? 'selectable' : ''} ${isSelected ? 'selected' : ''}`}
                  transform={`translate(${x}, ${y})`}
                  style={{ cursor: isDragging ? 'grabbing' : isSelectable ? 'pointer' : 'grab' }}
                  onClick={() => {
                    if (node.run_id) onToggleRunSelect(node.run_id);
                  }}
                >
                  <title>
                    {node.label}
                    {node.policy_hash ? ` · ${node.policy_hash.slice(0, 12)}` : ''}
                    {cumBase > 0
                      ? ` · Total ${formatSteps(cumTotal)} (Base ${formatSteps(cumBase)} + Run ${formatSteps(node.step)})`
                      : ''}
                  </title>
                  <rect
                    className="lineage-node-box"
                    width={NODE_W}
                    height={NODE_H}
                    rx={5}
                    fill={bg}
                    stroke={border}
                    strokeWidth={isSelected ? 2 : isRunning ? 1.6 : 1.25}
                  />
                  {/* Kind / Status header */}
                  <text
                    x={12}
                    y={18}
                    fill="#AAB3C2"
                    fontSize={10}
                    fontWeight={500}
                    letterSpacing="0.04em"
                    style={{ textTransform: 'uppercase' }}
                  >
                    {node.kind}
                  </text>
                  <text
                    x={NODE_W - 12}
                    y={18}
                    textAnchor="end"
                    fill={
                      isRunning
                        ? '#FFB443'
                        : node.status === 'completed'
                          ? '#3CE0A4'
                          : node.status === 'failed'
                            ? '#F06464'
                            : '#AAB3C2'
                    }
                    fontSize={10}
                    fontWeight={600}
                    letterSpacing="0.03em"
                    style={{ textTransform: 'uppercase' }}
                  >
                    {node.status}
                  </text>

                  {/* Node label (1 or 2 lines, preserving distinguishing suffixes) */}
                  {labelLine2 ? (
                    <>
                      <text
                        x={12}
                        y={36}
                        fill="#F4F6FA"
                        fontSize={11.5}
                        fontWeight={600}
                        className="mono"
                      >
                        {labelLine1}
                      </text>
                      <text
                        x={12}
                        y={51}
                        fill="#F4F6FA"
                        fontSize={11.5}
                        fontWeight={600}
                        className="mono"
                      >
                        {labelLine2}
                      </text>
                    </>
                  ) : (
                    <text
                      x={12}
                      y={43}
                      fill="#F4F6FA"
                      fontSize={12}
                      fontWeight={600}
                      className="mono"
                    >
                      {labelLine1}
                    </text>
                  )}

                  {/* Metrics line */}
                  <text x={12} y={70} fill="#C6CDD9" fontSize={10.5} className="tabular">
                    {cumBase > 0 ? (
                      <>
                        {formatSteps(cumTotal)}
                        <tspan fill="#9099AA">{` (+${formatSteps(node.step)})`}</tspan>
                      </>
                    ) : node.step > 0 ? (
                      formatSteps(node.step)
                    ) : (
                      '0'
                    )}
                    {node.elo != null ? ` · Elo ${Math.round(node.elo)}` : ''}
                    {node.ev_sparse != null ? ` · EV ${formatFixed(node.ev_sparse, 2)}` : ''}
                    {node.zoo_winrate != null ? ` · WR ${formatPct(node.zoo_winrate, 0, true)}` : ''}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      )}
    </>
  );
};
