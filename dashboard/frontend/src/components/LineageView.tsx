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

function formatEdgeLabel(relation: string, branchStep?: number | null, secondary?: boolean): string {
  if (secondary) {
    return `+${relation || 'ref'}`;
  }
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
  const [inspectedNodeId, setInspectedNodeId] = useState<string | null>(null);
  const [treeScope, setTreeScope] = useState<'recent' | 'selected' | 'all'>(() =>
    typeof window !== 'undefined' && window.innerWidth <= 680 ? 'recent' : 'all'
  );
  const [groupFilter, setGroupFilter] = useState<string>('all');

  const availableGroups = useMemo(() => {
    const s = new Set<string>();
    for (const n of lineage?.nodes ?? []) {
      if (n.experiment_group) s.add(n.experiment_group);
    }
    return Array.from(s).sort();
  }, [lineage]);

  const filteredLineage = useMemo(() => {
    const allNodes = lineage?.nodes ?? [];
    const allEdges = lineage?.edges ?? [];
    if (allNodes.length === 0) return { nodes: allNodes, edges: allEdges };

    const parents = new Map<string, string[]>();
    const children = new Map<string, string[]>();
    for (const e of allEdges) {
      const pList = parents.get(e.target) ?? [];
      pList.push(e.source);
      parents.set(e.target, pList);
      const cList = children.get(e.source) ?? [];
      cList.push(e.target);
      children.set(e.source, cList);
    }

    const addAncestors = (seedIds: Set<string>) => {
      const q = Array.from(seedIds);
      while (q.length > 0) {
        const cur = q.shift()!;
        for (const pid of parents.get(cur) ?? []) {
          if (!seedIds.has(pid)) {
            seedIds.add(pid);
            q.push(pid);
          }
        }
      }
    };

    let keepIds: Set<string> | null = null;
    if (groupFilter !== 'all') {
      keepIds = new Set(
        allNodes.filter((n) => n.experiment_group === groupFilter).map((n) => n.id)
      );
      addAncestors(keepIds);
    } else if (treeScope === 'selected' && selectedRunIds.length > 0) {
      keepIds = new Set(
        allNodes
          .filter((n) => n.run_id && selectedRunIds.includes(n.run_id))
          .map((n) => n.id)
      );
      // Include immediate children + full ancestor lineage
      for (const id of Array.from(keepIds)) {
        for (const cid of children.get(id) ?? []) keepIds.add(cid);
      }
      addAncestors(keepIds);
    } else if (treeScope === 'recent' && allNodes.length > 18) {
      const activeIds = allNodes
        .filter((n) => n.status === 'running' || n.status === 'stale' || (n.run_id && selectedRunIds.includes(n.run_id)))
        .map((n) => n.id);
      const newestRuns = [...allNodes]
        .filter((n) => n.node_type === 'run')
        .sort((a, b) => (Date.parse(b.created_at ?? '') || 0) - (Date.parse(a.created_at ?? '') || 0))
        .slice(0, 10)
        .map((n) => n.id);
      keepIds = new Set([...activeIds, ...newestRuns]);
      addAncestors(keepIds);
    }

    if (!keepIds || keepIds.size === 0) return { nodes: allNodes, edges: allEdges };
    const nodes = allNodes.filter((n) => keepIds!.has(n.id));
    const edges = allEdges.filter((e) => keepIds!.has(e.source) && keepIds!.has(e.target));
    return { nodes, edges };
  }, [lineage, treeScope, groupFilter, selectedRunIds]);

  const layout = useMemo(() => {
    const nodes = filteredLineage.nodes;
    const edges = filteredLineage.edges;
    if (nodes.length === 0) {
      return {
        placed: [] as PositionedNode[],
        edges: [] as Array<{ x1: number; y1: number; x2: number; y2: number; label: string; isMidRun: boolean; secondary: boolean }>,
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
      if (!e.secondary && byId.has(e.source) && byId.has(e.target) && e.source !== e.target) {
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
        const isSecondary = Boolean(e.secondary);
        const isMidRun =
          !isSecondary &&
          e.branch_step != null &&
          e.branch_step > 0 &&
          src.node.step > 0 &&
          e.branch_step < src.node.step * 0.98;
        return {
          x1: src.x + NODE_W,
          y1: src.y + (isSecondary ? NODE_H * 0.65 : NODE_H / 2),
          x2: dst.x,
          y2: dst.y + (isSecondary ? NODE_H * 0.65 : NODE_H / 2),
          label: formatEdgeLabel(e.relation, e.cumulative_branch_step ?? e.branch_step, isSecondary),
          isMidRun,
          secondary: isSecondary,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);

    const width = Math.max(720, 48 + maxCol * (NODE_W + COL_GAP) + NODE_W);
    const height = Math.max(360, cursorY + 24);
    return { placed, edges: edgeLines, width, height };
  }, [filteredLineage]);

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

  const handleFocusLatest = useCallback(() => {
    const el = canvasRef.current;
    if (!el || layout.placed.length === 0) return;
    const target =
      layout.placed.find((p) => p.node.run_id && selectedRunIds.includes(p.node.run_id)) ??
      layout.placed.find((p) => p.node.status === 'running') ??
      layout.placed.reduce((best, cur) => (cur.x > best.x ? cur : best), layout.placed[0]);
    const nextZoom = Math.max(0.85, zoom);
    setZoom(nextZoom);
    requestAnimationFrame(() => {
      const targetLeft = Math.max(0, target.x * nextZoom - el.clientWidth / 2 + (NODE_W * nextZoom) / 2);
      el.scrollTo({ left: targetLeft, behavior: 'smooth' });
    });
  }, [layout.placed, selectedRunIds, zoom]);

  const totalNodeCount = lineage?.nodes.length ?? 0;
  const nodeLookup = useMemo(
    () => new Map((lineage?.nodes ?? []).map((n) => [n.id, n])),
    [lineage]
  );
  const inspectedNode = inspectedNodeId ? nodeLookup.get(inspectedNodeId) ?? null : null;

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
            {layout.placed.length}
            {totalNodeCount > layout.placed.length ? ` / ${totalNodeCount}` : ''} nodes · {selectedRunIds.length} sel
          </span>
        </div>
        <div className="toolbar-group">
          <div className="segmented" role="group" aria-label="Lineage filter">
            <button
              type="button"
              className={`seg-btn ${treeScope === 'recent' && groupFilter === 'all' ? 'active' : ''}`}
              onClick={() => {
                setGroupFilter('all');
                setTreeScope('recent');
              }}
            >
              Active
            </button>
            <button
              type="button"
              className={`seg-btn ${treeScope === 'selected' && groupFilter === 'all' ? 'active' : ''}`}
              disabled={selectedRunIds.length === 0}
              onClick={() => {
                setGroupFilter('all');
                setTreeScope('selected');
              }}
            >
              Selected
            </button>
            <button
              type="button"
              className={`seg-btn ${treeScope === 'all' && groupFilter === 'all' ? 'active' : ''}`}
              onClick={() => {
                setGroupFilter('all');
                setTreeScope('all');
              }}
            >
              All ({totalNodeCount})
            </button>
          </div>
          {availableGroups.length > 1 && (
            <select
              className="select-control"
              value={groupFilter}
              onChange={(e) => setGroupFilter(e.target.value)}
              aria-label="Filter lineage by experiment group"
            >
              <option value="all">All Groups</option>
              {availableGroups.map((g) => (
                <option key={g} value={g}>
                  {g}
                </option>
              ))}
            </select>
          )}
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
              title="Fit visible lineage width in view"
            >
              Fit
            </button>
            <button
              type="button"
              className="seg-btn"
              onClick={handleFocusLatest}
              title="Pan to selected or latest branch tip"
            >
              Focus
            </button>
          </div>
          <button
            type="button"
            className="btn-control"
            disabled={selectedRunIds.length === 0}
            onClick={onCompareInTraining}
          >
            Training
          </button>
          <button
            type="button"
            className="btn-primary"
            style={{ height: '30px' }}
            disabled={selectedRunIds.length === 0}
            onClick={onCompareInBenchmarks}
          >
            Compare in Strength
          </button>
        </div>
      </div>

      {inspectedNode && (inspectedNode.annotation || (inspectedNode.extra_parents?.length ?? 0) > 0) && (
        <div className="status-bar warn" style={{ flexWrap: 'wrap', alignItems: 'flex-start' }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', minWidth: 0, flex: 1 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
              <span className="mono" style={{ fontWeight: 600, color: '#F4F6FA' }}>
                {inspectedNode.label}
              </span>
              <span className="tag-plain accent">{inspectedNode.kind}</span>
              {inspectedNode.cumulative_step != null && (
                <span className="dim-text mono" style={{ fontSize: '11px' }}>
                  {formatSteps(inspectedNode.cumulative_step)}
                  {inspectedNode.is_zero_step ? ' (0 PPO steps)' : ''}
                </span>
              )}
            </div>
            {inspectedNode.annotation && (
              <div style={{ fontSize: '12px', color: '#EAECEF' }}>{inspectedNode.annotation}</div>
            )}
            <div className="dim-text mono" style={{ fontSize: '11px', display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
              {inspectedNode.parent_node_id && (
                <span>
                  primary: {nodeLookup.get(inspectedNode.parent_node_id)?.label ?? inspectedNode.parent_node_id}
                </span>
              )}
              {(inspectedNode.extra_parents ?? []).map((ep) => (
                <span key={`${ep.node_id}-${ep.role}`} style={{ color: '#FFB443' }}>
                  +{ep.role}: {nodeLookup.get(ep.node_id)?.label ?? ep.node_id}
                </span>
              ))}
            </div>
          </div>
          <button type="button" className="btn-control" onClick={() => setInspectedNodeId(null)}>
            Dismiss
          </button>
        </div>
      )}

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
              const ctrlOffset = e.secondary ? 28 : 0;
              const d = e.secondary
                ? `M ${e.x1} ${e.y1} C ${midX + ctrlOffset} ${e.y1 + 14}, ${midX - ctrlOffset} ${e.y2 + 14}, ${e.x2} ${e.y2}`
                : `M ${e.x1} ${e.y1} C ${midX} ${e.y1}, ${midX} ${e.y2}, ${e.x2} ${e.y2}`;
              return (
                <g key={`edge-${i}`}>
                  <path
                    d={d}
                    fill="none"
                    stroke={e.secondary ? '#E5942B' : e.isMidRun ? '#E5942B' : '#7C8698'}
                    strokeDasharray={e.secondary ? '4 4' : e.isMidRun ? '5 3' : undefined}
                    strokeOpacity={e.secondary ? 0.78 : 1}
                    strokeWidth={e.secondary ? 1.4 : e.isMidRun ? 1.8 : 1.65}
                  />
                  {e.label && (
                    <text
                      x={midX}
                      y={(e.y1 + e.y2) / 2 + (e.secondary ? 14 : -5)}
                      textAnchor="middle"
                      fill={e.secondary || e.isMidRun ? '#FFB443' : '#C6CDD9'}
                      stroke="#0A0C10"
                      strokeWidth={3.5}
                      paintOrder="stroke"
                      fontSize={e.secondary ? 9.5 : 10}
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
              const hasProvenance = Boolean(node.annotation || (node.extra_parents?.length ?? 0) > 0);
              const isSelectable = Boolean(node.run_id) || hasProvenance;
              const isSelected = Boolean(node.run_id && selectedRunIds.includes(node.run_id));
              const isInspected = inspectedNodeId === node.id;
              const isRunning = node.status === 'running';
              const border =
                isSelected || isInspected
                  ? '#FFB443'
                  : isRunning
                    ? '#F59E2D'
                    : hasProvenance
                      ? '#C58632'
                      : '#4E5768';
              const bg =
                isSelected || isInspected
                  ? '#1E1810'
                  : isRunning
                    ? '#181510'
                    : hasProvenance
                      ? '#171512'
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
                    if (hasProvenance) {
                      setInspectedNodeId((prev) => (prev === node.id ? null : node.id));
                    }
                  }}
                >
                  <title>
                    {node.label}
                    {node.policy_hash ? ` · ${node.policy_hash.slice(0, 12)}` : ''}
                    {node.is_zero_step && cumBase > 0
                      ? ` · ${formatSteps(cumTotal)} (0 PPO steps)`
                      : cumBase > 0
                        ? ` · Total ${formatSteps(cumTotal)} (Base ${formatSteps(cumBase)} + Run ${formatSteps(node.step)})`
                        : ''}
                    {node.annotation ? `\n${node.annotation}` : ''}
                  </title>
                  <rect
                    className="lineage-node-box"
                    width={NODE_W}
                    height={NODE_H}
                    rx={5}
                    fill={bg}
                    stroke={border}
                    strokeWidth={isSelected || isInspected ? 2 : isRunning || hasProvenance ? 1.6 : 1.25}
                  />
                  {/* Kind / Status header */}
                  <text
                    x={12}
                    y={18}
                    fill={hasProvenance ? '#FFB443' : '#AAB3C2'}
                    fontSize={10}
                    fontWeight={hasProvenance ? 600 : 500}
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
                      hasProvenance && !node.run_id
                        ? '#FFB443'
                        : isRunning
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
                    {hasProvenance && !node.run_id ? 'RECIPE ⓘ' : node.status}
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
                    {node.is_zero_step && cumBase > 0 ? (
                      <>
                        {formatSteps(cumTotal)}
                        <tspan fill="#FFB443">{' (0 PPO)'}</tspan>
                      </>
                    ) : cumBase > 0 ? (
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
