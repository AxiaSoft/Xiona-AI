import React from 'react';
import { Button, Glass, Progress } from 'glisse';
import { Icon, type IconName } from '../icons';
import type { Provenance } from '../types';

export { Modal } from 'glisse';

/** Official XIONA golden four-petal emblem (transparent PNG derived from the brand logo). */
export function BrandMark({
  size = 36,
  className = '',
  alt = '',
}: {
  size?: number;
  className?: string;
  alt?: string;
}) {
  const src = size > 72 ? '/brand/xiona-mark-256.png' : '/brand/xiona-mark-96.png';
  return (
    <img
      src={src}
      width={size}
      height={size}
      alt={alt}
      className={`brand-emblem ${className}`.trim()}
      draggable={false}
      decoding="async"
    />
  );
}

const PROVENANCE_META: Record<Provenance, { cls: string; label: string; title: string; icon: IconName }> = {
  EXTERNAL_PRETRAINED: {
    cls: 'badge-amber',
    label: 'External pretrained',
    title: 'Third-party pretrained weights — NOT trained by XIONA.',
    icon: 'package',
  },
  FINE_TUNED_EXTERNAL: {
    cls: 'badge-blue',
    label: 'Fine-tuned external',
    title: 'Fine-tuned derivative of third-party pretrained weights.',
    icon: 'layers',
  },
  XIONA_FINE_TUNED: {
    cls: 'badge-blue',
    label: 'XIONA fine-tuned',
    title: 'Fine-tuned from a base checkpoint with recorded dataset lineage.',
    icon: 'sparkles',
  },
  XIONA_FROM_SCRATCH: {
    cls: 'badge-green',
    label: 'XIONA from scratch',
    title: 'Trained from random initialization by XIONA on the referenced dataset.',
    icon: 'shield',
  },
};

export function ProvenanceBadge({ provenance }: { provenance?: Provenance | null }) {
  if (!provenance) {
    return (
      <span className="badge badge-muted">
        <Icon name="cpu" />
        system
      </span>
    );
  }
  const m = PROVENANCE_META[provenance];
  return (
    <span className={`badge ${m.cls}`} title={m.title}>
      <Icon name={m.icon} />
      {m.label}
    </span>
  );
}

/** XSS-safe lightweight renderer: fenced code blocks + inline code + bold, no raw HTML injection. */
export const SafeRichText = React.memo(function SafeRichText({ text }: { text: string }) {
  const blocks = text.split(/```([a-zA-Z0-9_+-]*)\n?/g);
  const nodes: React.ReactNode[] = [];
  for (let i = 0; i < blocks.length; i += 2) {
    const plain = blocks[i];
    if (plain) {
      const inlineParts = plain.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/g);
      nodes.push(
        <span key={`p-${i}`}>
          {inlineParts.map((part, j) => {
            if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
              return (
                <code key={j} className="inline-code">
                  {part.slice(1, -1)}
                </code>
              );
            }
            if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
              return <strong key={j}>{part.slice(2, -2)}</strong>;
            }
            return <React.Fragment key={j}>{part}</React.Fragment>;
          })}
        </span>,
      );
    }
    if (i + 1 < blocks.length) {
      const lang = blocks[i + 1];
      const code = blocks[i + 2] ?? '';
      nodes.push(
        <pre key={`c-${i}`} className="code-block" dir="ltr">
          {lang && (
            <div className="code-lang">
              <Icon name="code" />
              {lang}
            </div>
          )}
          <code>{code.replace(/\n$/, '')}</code>
        </pre>,
      );
      i += 2;
    }
  }
  return <div className="rich-text">{nodes}</div>;
});

export function ErrorBanner({
  message,
  onClose,
  closeLabel = 'Dismiss',
}: {
  message: string | null;
  onClose?: () => void;
  closeLabel?: string;
}) {
  if (!message) return null;
  return (
    <Glass variant="regular" className="error-banner" role="alert">
      <span className="notice-icon" aria-hidden="true">
        <Icon name="alert" />
      </span>
      <span className="error-text" dir="auto">
        {message}
      </span>
      {onClose && (
        <Button size="sm" icon={<Icon name="close" />} aria-label={closeLabel} onClick={onClose} />
      )}
    </Glass>
  );
}

export function StatCard({
  label,
  value,
  sub,
  tone,
  icon,
  inset = false,
}: {
  label: string;
  value: React.ReactNode;
  sub?: string;
  tone?: string;
  icon?: IconName;
  /** Inside a GlassCard: render a quiet well rather than stacking a second Glass pane. */
  inset?: boolean;
}) {
  const cls = `stat-card ${inset ? 'inset' : ''} ${tone ?? ''}`.replace(/\s+/g, ' ').trim();
  const body = (
    <>
      <div className="stat-top">
        <span className="stat-label">{label}</span>
        {icon && (
          <span className="stat-icon" aria-hidden="true">
            <Icon name={icon} />
          </span>
        )}
      </div>
      <div className="stat-value" dir="auto">
        {value}
      </div>
      {sub && <div className="stat-sub">{sub}</div>}
    </>
  );
  if (inset) return <div className={cls}>{body}</div>;
  return (
    <Glass variant="regular" className={cls}>
      {body}
    </Glass>
  );
}

export function RamBar({ usedMb, totalMb, label }: { usedMb: number; totalMb: number; label?: string }) {
  const pct = Math.min(100, Math.max(0, (usedMb / Math.max(totalMb, 1)) * 100));
  const tone = pct > 85 ? 'danger' : pct > 70 ? 'warn' : 'ok';
  return (
    <div className={`ram-widget ${tone}`} title={`${label ?? 'RAM'} · ${Math.round(pct)}%`}>
      <div className="ram-row">
        <span className="ram-name">
          <Icon name="cpu" />
          {label ?? 'RAM'}
        </span>
        <span className="mono" dir="ltr">
          {Math.round(usedMb)} / {Math.round(totalMb)} MB
        </span>
      </div>
      <Progress
        value={Math.min(usedMb, totalMb)}
        max={Math.max(totalMb, 1)}
        aria-label={`${label ?? 'RAM'} ${Math.round(pct)}%`}
      />
    </div>
  );
}
