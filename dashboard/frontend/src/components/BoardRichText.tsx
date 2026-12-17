import React from 'react';
import type { BoardMessageItem } from '../types';

export type WakeBadgeKind = 'wake' | 'no-wake' | 'ack' | 'status' | 'fyi' | 'passive';

export interface BoardMessageAnalysis {
  isAdmin: boolean;
  targets: string[];
  wakeKind: WakeBadgeKind;
  wakeLabel: string;
  hop: number | null;
}

const SUPPRESSED_KINDS = new Set(['ack', 'status', 'fyi', 'no_wake']);
const MENTION_SCAN_SOURCE = '(?:^|[^A-Za-z0-9_.-])@([A-Za-z0-9][A-Za-z0-9_-]{1,39})\\b';

/**
 * Derive sender authority, addressed targets, wake/no-wake badge, and hop count
 * directly from the message payload & metadata (mirrors `tools/board_bridge/policy.py`).
 */
export function analyzeBoardMessage(m: BoardMessageItem): BoardMessageAnalysis {
  const isAdmin = m.device_id === 'admin' || m.device_name === 'admin';
  const meta = m.metadata && typeof m.metadata === 'object' ? m.metadata : {};
  const senderLower = (m.device_name || '').toLowerCase();

  // Collect addressed targets: explicit metadata.target_devices + inline @mentions
  const targets: string[] = [];
  const seenTargets = new Set<string>();
  const addTarget = (raw: string) => {
    const clean = raw.trim().replace(/^@+/, '');
    const low = clean.toLowerCase();
    if (!clean || low === senderLower || seenTargets.has(low)) return;
    seenTargets.add(low);
    targets.push(clean);
  };

  const rawTargetDevs = meta.target_devices;
  if (Array.isArray(rawTargetDevs)) {
    for (const t of rawTargetDevs) {
      if (typeof t === 'string') addTarget(t);
    }
  }

  let hasAnyMention = false;
  const mentionRe = new RegExp(MENTION_SCAN_SOURCE, 'g');
  let match: RegExpExecArray | null;
  while ((match = mentionRe.exec(m.message || '')) !== null) {
    const beforeLen = targets.length;
    addTarget(match[1]);
    if (targets.length > beforeLen) hasAnyMention = true;
  }

  const rawKind = typeof meta.kind === 'string' ? meta.kind.trim().toLowerCase() : '';
  const wakeFlag = meta.wake;
  const rawHop = meta.hop;
  const hop =
    typeof rawHop === 'number' && Number.isFinite(rawHop) && rawHop > 0
      ? Math.floor(rawHop)
      : null;

  if (isAdmin) {
    if (wakeFlag === false || rawKind === 'no_wake') {
      return { isAdmin: true, targets, wakeKind: 'no-wake', wakeLabel: 'no-wake', hop: null };
    }
    return { isAdmin: true, targets, wakeKind: 'wake', wakeLabel: 'wake', hop: null };
  }

  if (SUPPRESSED_KINDS.has(rawKind)) {
    const wk: WakeBadgeKind =
      rawKind === 'no_wake'
        ? 'no-wake'
        : rawKind === 'ack'
          ? 'ack'
          : rawKind === 'status'
            ? 'status'
            : 'fyi';
    return {
      isAdmin: false,
      targets,
      wakeKind: wk,
      wakeLabel: rawKind === 'no_wake' ? 'no-wake' : rawKind,
      hop,
    };
  }

  if (wakeFlag === false) {
    return { isAdmin: false, targets, wakeKind: 'no-wake', wakeLabel: 'no-wake', hop };
  }

  if ((wakeFlag === true && targets.length > 0) || hasAnyMention) {
    return { isAdmin: false, targets, wakeKind: 'wake', wakeLabel: 'wake', hop };
  }

  return { isAdmin: false, targets, wakeKind: 'passive', wakeLabel: 'no-wake', hop };
}

function formatDisplayUrl(rawUrl: string): string {
  try {
    const u = new URL(rawUrl);
    const path = u.pathname.length > 26 ? `${u.pathname.slice(0, 22)}…` : u.pathname;
    const suffix = u.search ? '?…' : '';
    return `${u.host}${path}${suffix}`;
  } catch {
    return rawUrl.length > 48 ? `${rawUrl.slice(0, 44)}…` : rawUrl;
  }
}

interface InlineOptions {
  knownTopics?: Set<string>;
  onTopicClick?: (topic: string) => void;
}

// NOTE: Zero lookbehind assertions (100% Safari/WebKit compatible) and fresh RegExp per call
// so recursive **bold** rendering NEVER shares mutable lastIndex state.
const INLINE_TOKEN_SOURCE =
  '(`[^`\\n]+`|\\*\\*[^*\\n]+?\\*\\*|\\*[^*\\n]+?\\*|https?:\\/\\/[^\\s<>)"\']+|@[A-Za-z0-9][A-Za-z0-9_-]{1,39}\\b|#[a-z0-9][a-z0-9_-]{1,63}\\b)';

function renderInline(
  text: string,
  opts: InlineOptions,
  keyPrefix: string,
  depth = 0
): React.ReactNode[] {
  if (!text || depth > 3) return [text];
  const nodes: React.ReactNode[] = [];
  const tokenRe = new RegExp(INLINE_TOKEN_SOURCE, 'g');
  let lastIndex = 0;
  let tokenIdx = 0;

  let m: RegExpExecArray | null;
  while ((m = tokenRe.exec(text)) !== null) {
    const tok = m[0];
    // Guard against matching @mention / #topic glued inside identifiers (e.g. email or path)
    if (tok.startsWith('@') && m.index > 0 && /[A-Za-z0-9_.-]/.test(text[m.index - 1])) {
      continue;
    }
    if (tok.startsWith('#') && m.index > 0 && /[A-Za-z0-9_/-]/.test(text[m.index - 1])) {
      continue;
    }
    if (m.index > lastIndex) {
      nodes.push(text.slice(lastIndex, m.index));
    }
    const key = `${keyPrefix}-${tokenIdx++}`;

    if (tok.startsWith('`') && tok.endsWith('`') && tok.length >= 2) {
      nodes.push(
        <code key={key} className="channel-rt-code mono">
          {tok.slice(1, -1)}
        </code>
      );
    } else if (tok.startsWith('**') && tok.endsWith('**') && tok.length >= 4) {
      nodes.push(
        <strong key={key} className="channel-rt-strong">
          {renderInline(tok.slice(2, -2), opts, `${key}b`, depth + 1)}
        </strong>
      );
    } else if (tok.startsWith('*') && tok.endsWith('*') && tok.length >= 3) {
      nodes.push(
        <em key={key} className="channel-rt-em">
          {tok.slice(1, -1)}
        </em>
      );
    } else if (tok.startsWith('http://') || tok.startsWith('https://')) {
      // Strip trailing punctuation like .,;:) if accidentally glued
      let url = tok;
      let trailing = '';
      while (/[.,;:!?)]$/.test(url)) {
        trailing = url.slice(-1) + trailing;
        url = url.slice(0, -1);
      }
      nodes.push(
        <React.Fragment key={key}>
          <a
            href={url}
            target="_blank"
            rel="noreferrer"
            className="channel-rt-link mono"
            title={url}
          >
            {formatDisplayUrl(url)}
          </a>
          {trailing}
        </React.Fragment>
      );
    } else if (tok.startsWith('@')) {
      const targetLower = tok.slice(1).toLowerCase();
      const isAdminMention = targetLower === 'admin';
      nodes.push(
        <span
          key={key}
          className={`channel-rt-mention mono ${isAdminMention ? 'admin' : 'device'}`}
        >
          {tok}
        </span>
      );
    } else if (tok.startsWith('#')) {
      const slug = tok.slice(1).toLowerCase();
      if (opts.onTopicClick && (!opts.knownTopics || opts.knownTopics.has(slug))) {
        nodes.push(
          <button
            key={key}
            type="button"
            className="channel-rt-topic mono"
            onClick={() => opts.onTopicClick?.(slug)}
          >
            {tok}
          </button>
        );
      } else {
        nodes.push(
          <span key={key} className="channel-rt-topic-plain mono">
            {tok}
          </span>
        );
      }
    } else {
      nodes.push(tok);
    }

    lastIndex = m.index + tok.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

interface BoardRichTextProps {
  text: string;
  knownTopics?: Set<string>;
  onTopicClick?: (topic: string) => void;
  compact?: boolean;
}

/**
 * Lightweight, XSS-safe Markdown + @mention + #topic renderer tuned for mobile telemetry cards.
 */
export const BoardRichText: React.FC<BoardRichTextProps> = React.memo(({
  text,
  knownTopics,
  onTopicClick,
  compact = false,
}) => {
  const opts: InlineOptions = { knownTopics, onTopicClick };

  if (compact) {
    const singleLine = (text || '').replace(/\s+/g, ' ').trim();
    return <span className="channel-rt-compact">{renderInline(singleLine, opts, 'c')}</span>;
  }

  const lines = (text || '').replace(/\r\n/g, '\n').split('\n');
  const blocks: React.ReactNode[] = [];
  let i = 0;
  let bIdx = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Skip blank lines between blocks
    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Fenced code block ```...```
    if (/^\s*```/.test(line)) {
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push(
        <pre key={`b-${bIdx++}`} className="channel-rt-pre mono">
          <code>{codeLines.join('\n')}</code>
        </pre>
      );
      continue;
    }

    // Heading (# / ## / ###)
    const headMatch = line.match(/^\s*(#{1,4})\s+(.*)$/);
    if (headMatch) {
      const hText = headMatch[2].trim();
      if (hText) {
        blocks.push(
          <div key={`b-${bIdx++}`} className="channel-rt-heading">
            {renderInline(hText, opts, `h${bIdx}`)}
          </div>
        );
      }
      i += 1;
      continue;
    }

    // Blockquote (> ...)
    if (/^\s*>\s?/.test(line)) {
      const qLines: string[] = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        qLines.push(lines[i].replace(/^\s*>\s?/, ''));
        i += 1;
      }
      blocks.push(
        <blockquote key={`b-${bIdx++}`} className="channel-rt-quote">
          {qLines.map((ql, qi) => (
            <div key={qi}>{renderInline(ql, opts, `q${bIdx}-${qi}`)}</div>
          ))}
        </blockquote>
      );
      continue;
    }

    // Unordered bullet list (- / * / •)
    if (/^\s*[-*•]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*•]\s+/, ''));
        i += 1;
      }
      blocks.push(
        <ul key={`b-${bIdx++}`} className="channel-rt-list">
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item, opts, `ul${bIdx}-${idx}`)}</li>
          ))}
        </ul>
      );
      continue;
    }

    // Ordered list (1. or 1))
    if (/^\s*\d+[.)]\s+/.test(line)) {
      const items: { num: string; body: string }[] = [];
      while (i < lines.length) {
        const om = lines[i].match(/^\s*(\d+)[.)]\s+(.*)$/);
        if (!om) break;
        items.push({ num: om[1], body: om[2] });
        i += 1;
      }
      blocks.push(
        <ol key={`b-${bIdx++}`} className="channel-rt-olist">
          {items.map((item, idx) => (
            <li key={idx} value={Number(item.num) || undefined}>
              {renderInline(item.body, opts, `ol${bIdx}-${idx}`)}
            </li>
          ))}
        </ol>
      );
      continue;
    }

    // Regular paragraph (consume consecutive non-special lines; always guarantee progress!)
    const pLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !/^\s*```/.test(lines[i]) &&
      !/^\s*#{1,4}\s+/.test(lines[i]) &&
      !/^\s*>\s?/.test(lines[i]) &&
      !/^\s*[-*•]\s+/.test(lines[i]) &&
      !/^\s*\d+[.)]\s+/.test(lines[i])
    ) {
      pLines.push(lines[i]);
      i += 1;
    }
    if (pLines.length === 0) {
      pLines.push(lines[i]);
      i += 1;
    }
    blocks.push(
      <p key={`b-${bIdx++}`} className="channel-rt-p">
        {pLines.map((pl, pi) => (
          <React.Fragment key={pi}>
            {pi > 0 && <br />}
            {renderInline(pl, opts, `p${bIdx}-${pi}`)}
          </React.Fragment>
        ))}
      </p>
    );
  }

  return <div className="channel-rt-root">{blocks}</div>;
});
