import React, { useMemo } from 'react';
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

const NODE_W = 256;
const NODE_H = 84;
const COL_GAP = 104;
const ROW_GAP = 22;
const ISLAND_GAP = 42;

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

    const roots = nodes
      .filter((n) => !hasParent.has(n.id))
      .sort((a, b) => a.label.localeCompare(b.label));

    const placedMap = new Map<string, PositionedNode>();
    const visited = new Set<string>();
    let cursorY = 24;
    let maxCol = 0;

    const placeSubtree = (id: string, depth: number): number => {
      if (visited.has(id)) return placedMap.get(id)?.y ?? cursorY;
      visited.add(id);
      maxCol = Math.max(maxCol, depth);

      const kids = (children.get(id) ?? []).filter((cid) => !visited.has(cid));
      kids.sort((a, b) => (byId.get(a)?.label ?? '').localeCompare(byId.get(b)?.label ?? ''));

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
          label: formatEdgeLabel(e.relation, e.branch_step),
          isMidRun,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);

    const width = Math.max(760, 48 + (maxCol + 1) * (NODE_W + COL_GAP));
    const height = Math.max(360, cursorY + 24);
    return { placed, edges: edgeLines, width, height };
  }, [lineage]);

  if (!lineage && loading) {
    return <div className="empty-state">Loading lineage tree…</div>;
  }

  return (
    <>
      <div className="section-toolbar">
        <div className="toolbar-group">
          <div className="section-label">Model Lineage Tree</div>
          <span className="muted-text" style={{ fontSize: '12px' }}>
            Click nodes to select models for side-by-side comparison ({selectedRunIds.length} selected)
          </span>
        </div>
        <div className="toolbar-group">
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
        <div className="lineage-canvas">
          <svg width={layout.width} height={layout.height} style={{ display: 'block' }}>
            {layout.edges.map((e, i) => {
              const midX = (e.x1 + e.x2) / 2;
              const d = `M ${e.x1} ${e.y1} C ${midX} ${e.y1}, ${midX} ${e.y2}, ${e.x2} ${e.y2}`;
              return (
                <g key={`edge-${i}`}>
                  <path
                    d={d}
                    fill="none"
                    stroke={e.isMidRun ? '#B86A14' : '#2E3340'}
                    strokeDasharray={e.isMidRun ? '4 3' : undefined}
                    strokeWidth={1.5}
                  />
                  {e.label && (
                    <text
                      x={midX}
                      y={(e.y1 + e.y2) / 2 - 5}
                      textAnchor="middle"
                      fill={e.isMidRun ? '#F59E2D' : '#6F7785'}
                      stroke="#08090B"
                      strokeWidth={3}
                      paintOrder="stroke"
                      fontSize={9}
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
              const border = isSelected
                ? '#F59E2D'
                : node.status === 'running'
                  ? '#B86A14'
                  : '#232730';
              const bg = isSelected ? '#191611' : '#101216';

              const [labelLine1, labelLine2] = wrapNodeLabel(node.label, 30);

              return (
                <g
                  key={node.id}
                  transform={`translate(${x}, ${y})`}
                  style={{ cursor: isSelectable ? 'pointer' : 'default' }}
                  onClick={() => {
                    if (node.run_id) onToggleRunSelect(node.run_id);
                  }}
                >
                  <title>
                    {node.label}
                    {node.policy_hash ? ` · ${node.policy_hash.slice(0, 12)}` : ''}
                  </title>
                  <rect
                    width={NODE_W}
                    height={NODE_H}
                    rx={4}
                    fill={bg}
                    stroke={border}
                    strokeWidth={isSelected ? 1.5 : 1}
                  />
                  {/* Kind / Status header */}
                  <text x={12} y={18} fill="#8B929E" fontSize={9.5} style={{ textTransform: 'uppercase' }}>
                    {node.kind}
                  </text>
                  <text
                    x={NODE_W - 12}
                    y={18}
                    textAnchor="end"
                    fill={
                      node.status === 'running'
                        ? '#FFB443'
                        : node.status === 'completed'
                          ? '#34D399'
                          : '#8B929E'
                    }
                    fontSize={9.5}
                    style={{ textTransform: 'uppercase' }}
                  >
                    {node.status}
                  </text>

                  {/* Node label (1 or 2 lines, preserving distinguishing suffixes) */}
                  {labelLine2 ? (
                    <>
                      <text
                        x={12}
                        y={35}
                        fill="#EAECEF"
                        fontSize={11.5}
                        fontWeight={600}
                        className="mono"
                      >
                        {labelLine1}
                      </text>
                      <text
                        x={12}
                        y={50}
                        fill="#EAECEF"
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
                      y={42}
                      fill="#EAECEF"
                      fontSize={12}
                      fontWeight={600}
                      className="mono"
                    >
                      {labelLine1}
                    </text>
                  )}

                  {/* Metrics line */}
                  <text x={12} y={70} fill="#8B929E" fontSize={10.5} className="tabular">
                    {node.step > 0 ? formatSteps(node.step) : '0'}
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
