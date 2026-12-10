import React, { useEffect, useId, useState } from 'react';
import {
  Button,
  Checkbox,
  Combobox,
  Dialog,
  Glass,
  Input,
  SegmentedControl,
  Sheet,
  Slider,
  Stepper,
  Switch,
  TabBar,
} from 'glisse';
import { Icon, type IconName } from '../icons';

const cx = (...names: Array<string | false | null | undefined>) => names.filter(Boolean).join(' ');

/** Glisse's searchable glass picker; unlike Select, its option list is rendered as Glisse glass too. */
type GlisseSelectProps = Omit<
  React.ComponentProps<typeof Combobox>,
  'value' | 'defaultValue' | 'onValueChange'
> & {
  value?: string;
  onValueChange: (value: string) => void;
};

export function GlisseSelect({ value, onValueChange, ...props }: GlisseSelectProps) {
  return (
    <Combobox
      {...props}
      readOnly
      value={value ?? ''}
      onValueChange={(next) => {
        if (next !== null) onValueChange(next);
      }}
    />
  );
}

/** Reactive media query so overlays can switch between bottom Sheet (phones) and Modal (desktop). */
export function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(() =>
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia(query).matches
      : false,
  );
  useEffect(() => {
    const mq = window.matchMedia(query);
    const onChange = (e: MediaQueryListEvent) => setMatches(e.matches);
    setMatches(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, [query]);
  return matches;
}

/**
 * Glisse 1.0.2 positions TabBar / SegmentedControl lenses from the physical left edge
 * (`x = index * slot`), while RTL flex lays item 0 at the right edge. In RTL we keep the
 * control's internal axis LTR with reversed items (public props only — no lens CSS hacks)
 * so rest, press and drag lenses always land under the selected tab, while each label
 * keeps `dir="auto"` for natural Persian/Arabic shaping.
 */
export function LiquidTabBar({
  items,
  value,
  onValueChange,
  rtl,
  className,
  ariaLabel,
}: {
  items: Array<{ value: string; label: React.ReactNode; icon?: React.ReactNode }>;
  value: string;
  onValueChange: (value: string) => void;
  rtl: boolean;
  className?: string;
  ariaLabel: string;
}) {
  const ordered = rtl ? [...items].reverse() : items;
  return (
    <TabBar
      dir={rtl ? 'ltr' : undefined}
      className={className}
      aria-label={ariaLabel}
      items={ordered.map((it) => ({
        value: it.value,
        icon: it.icon,
        label: (
          <span dir="auto" className="tab-bidi-label">
            {it.label}
          </span>
        ),
      }))}
      value={value}
      onValueChange={onValueChange}
    />
  );
}

export function LiquidSegmented<T extends string>({
  items,
  value,
  onValueChange,
  rtl,
  size = 'sm',
  className,
  ariaLabel,
}: {
  items: Array<{ value: T; label: React.ReactNode }>;
  value: T;
  onValueChange: (value: T) => void;
  rtl: boolean;
  size?: 'sm' | 'md' | 'lg';
  className?: string;
  ariaLabel: string;
}) {
  const ordered = rtl ? [...items].reverse() : items;
  return (
    <SegmentedControl
      dir={rtl ? 'ltr' : undefined}
      size={size}
      className={className}
      aria-label={ariaLabel}
      items={ordered.map((it) => ({
        value: it.value,
        label: (
          <span dir="auto" className="tab-bidi-label">
            {it.label}
          </span>
        ),
      }))}
      value={value}
      onValueChange={(v) => onValueChange(v as T)}
    />
  );
}

export function SwitchField({
  checked,
  onCheckedChange,
  label,
  hint,
  showHint = false,
  icon,
  disabled,
  className,
  ariaLabel,
}: {
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  label: React.ReactNode;
  hint?: string;
  showHint?: boolean;
  icon?: IconName;
  disabled?: boolean;
  className?: string;
  ariaLabel?: string;
}) {
  return (
    <label
      className={cx('switch-field', showHint && 'with-hint', disabled && 'is-disabled', className)}
      title={showHint ? undefined : hint}
    >
      <Switch
        checked={checked}
        onCheckedChange={onCheckedChange}
        disabled={disabled}
        aria-label={ariaLabel ?? (typeof label === 'string' ? label : undefined)}
      />
      <span className="switch-field-copy">
        <span className="switch-field-label">
          {icon && <Icon name={icon} />}
          <span>{label}</span>
        </span>
        {showHint && hint && <span className="switch-field-hint muted">{hint}</span>}
      </span>
    </label>
  );
}

export function CheckField({
  checked,
  onCheckedChange,
  children,
  disabled,
  className,
}: {
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  children: React.ReactNode;
  disabled?: boolean;
  className?: string;
}) {
  return (
    <label className={cx('check-field', disabled && 'is-disabled', className)}>
      <Checkbox checked={checked} onCheckedChange={onCheckedChange} disabled={disabled} />
      <span>{children}</span>
    </label>
  );
}

/** Glisse glass surface for multiline text (Glisse 1.0.2 has no dedicated Textarea control). */
export const GlassTextarea = React.forwardRef<
  HTMLTextAreaElement,
  React.TextareaHTMLAttributes<HTMLTextAreaElement>
>(function GlassTextarea({ className, ...props }, ref) {
  return (
    <Glass variant="regular" className="glass-textarea">
      <textarea ref={ref} className={cx('glass-textarea-control', className)} {...props} />
    </Glass>
  );
});

export function StepperField({
  label,
  value,
  onValueChange,
  min,
  max,
  step = 1,
  disabled,
  icon,
  format,
}: {
  label: string;
  value: number;
  onValueChange: (value: number) => void;
  min: number;
  max: number;
  step?: number;
  disabled?: boolean;
  icon?: IconName;
  format?: (v: number) => string;
}) {
  return (
    <div className={cx('stepper-field', disabled && 'is-disabled')}>
      <span className="stepper-label">
        {icon && <Icon name={icon} />}
        {label}
      </span>
      <output className="stepper-output mono" dir="ltr" aria-live="polite">
        {format ? format(value) : value}
      </output>
      <Stepper
        size="sm"
        value={value}
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        onValueChange={onValueChange}
        aria-label={label}
      />
    </div>
  );
}

export function NumericStepperField({
  label,
  value,
  onValueChange,
  min,
  max,
  step = 1,
  fallback,
  placeholder,
  disabled,
  inputMode = 'numeric',
}: {
  label: string;
  value: string;
  onValueChange: (value: string) => void;
  min: number;
  max: number;
  step?: number;
  fallback: number;
  placeholder?: string;
  disabled?: boolean;
  inputMode?: React.HTMLAttributes<HTMLInputElement>['inputMode'];
}) {
  const id = useId();
  const typed = value.trim() === '' ? fallback : Number(value);
  const stepperValue = Math.max(min, Math.min(max, Number.isFinite(typed) ? typed : fallback));
  return (
    <div className={cx('number-stepper-field', disabled && 'is-disabled')}>
      <label className="number-stepper-label" htmlFor={id}>{label}</label>
      <div className="number-stepper-controls">
        <Input
          id={id}
          size="sm"
          type="text"
          inputMode={inputMode}
          value={value}
          placeholder={placeholder}
          aria-label={label}
          disabled={disabled}
          onValueChange={onValueChange}
        />
        <Stepper
          size="sm"
          value={stepperValue}
          min={min}
          max={max}
          step={step}
          disabled={disabled}
          onValueChange={(next) => onValueChange(String(next))}
          aria-label={label}
        />
      </div>
    </div>
  );
}

export function SliderField({
  label,
  value,
  onValueChange,
  min,
  max,
  step,
  disabled,
  icon,
  format,
}: {
  label: string;
  value: number;
  onValueChange: (value: number) => void;
  min: number;
  max: number;
  step: number;
  disabled?: boolean;
  icon?: IconName;
  format?: (v: number) => string;
}) {
  return (
    <div className={cx('slider-field', disabled && 'is-disabled')}>
      <div className="slider-field-head">
        <span className="slider-label">
          {icon && <Icon name={icon} />}
          {label}
        </span>
        <output className="mono" dir="ltr">
          {format ? format(value) : value}
        </output>
      </div>
      {/* Glisse 1.0.2 computes fill & thumb from the physical left edge while a
          native <input type="range"> flips under dir="rtl"; an LTR axis host
          keeps pointer/keyboard input, fill and thumb on one consistent axis. */}
      <div dir="ltr" className="slider-axis">
        <Slider
          value={value}
          min={min}
          max={max}
          step={step}
          disabled={disabled}
          onValueChange={onValueChange}
          aria-label={label}
        />
      </div>
    </div>
  );
}

export function PanelHeader({
  icon,
  title,
  description,
  actions,
}: {
  icon: IconName;
  title: React.ReactNode;
  description: React.ReactNode;
  actions?: React.ReactNode;
}) {
  return (
    <div className="panel-header">
      <div className="panel-heading">
        <span className="panel-icon" aria-hidden="true">
          <Icon name={icon} />
        </span>
        <div className="panel-heading-copy">
          <h2>{title}</h2>
          <p className="muted">{description}</p>
        </div>
      </div>
      {actions && <div className="panel-actions">{actions}</div>}
    </div>
  );
}

export function StatusBadge({
  tone = 'muted',
  icon,
  children,
  title,
}: {
  tone?: 'green' | 'amber' | 'blue' | 'muted' | 'red';
  icon?: IconName;
  children: React.ReactNode;
  title?: string;
}) {
  return (
    <span className={`badge badge-${tone}`} title={title}>
      {icon && <Icon name={icon} />}
      {children}
    </span>
  );
}

/** Glass container for controls Glisse intentionally leaves to the app (textarea / table / custom rows). */
export function GlassCard({
  title,
  subtitle,
  icon,
  actions,
  children,
  className,
  id,
}: {
  title?: React.ReactNode;
  subtitle?: React.ReactNode;
  icon?: IconName;
  actions?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  id?: string;
}) {
  return (
    <Glass variant="regular" id={id} className={cx('card', 'glass-card', className)}>
      {(title || actions) && (
        <div className="card-head">
          <div className="card-title-wrap">
            {icon && (
              <span className="card-icon" aria-hidden="true">
                <Icon name={icon} />
              </span>
            )}
            <div className="card-title-copy">
              {title && <h3>{title}</h3>}
              {subtitle && <p className="muted small">{subtitle}</p>}
            </div>
          </div>
          {actions && <div className="card-actions">{actions}</div>}
        </div>
      )}
      {children}
    </Glass>
  );
}

export function NoticeCard({
  tone = 'info',
  title,
  children,
  actions,
  className,
  inset = false,
}: {
  tone?: 'info' | 'success' | 'warn' | 'danger';
  title?: React.ReactNode;
  children: React.ReactNode;
  actions?: React.ReactNode;
  className?: string;
  /** Inside a GlassCard: use a quiet semantic well instead of stacking a second glass pane. */
  inset?: boolean;
}) {
  const icon: IconName =
    tone === 'success' ? 'checkCircle' : tone === 'warn' || tone === 'danger' ? 'alert' : 'info';
  const inner = (
    <>
      <span className="notice-icon" aria-hidden="true">
        <Icon name={icon} />
      </span>
      <div className="notice-body">
        {title && <div className="notice-title">{title}</div>}
        <div className="notice-content">{children}</div>
      </div>
      {actions && <div className="notice-actions">{actions}</div>}
    </>
  );
  if (inset) {
    return <div className={cx('notice-card', 'inset', tone, className)}>{inner}</div>;
  }
  return (
    <Glass variant="regular" className={cx('notice-card', tone, className)}>
      {inner}
    </Glass>
  );
}

/**
 * Accessible local file picker on glass: keeps a real <input type="file"> covering the
 * target (keyboard-focusable, native picker, Playwright `set_input_files` compatible).
 */
export function FileField({
  accept,
  fileName,
  label,
  hint,
  icon = 'upload',
  disabled,
  inputRef,
  onFile,
}: {
  accept: string;
  fileName?: string | null;
  label: string;
  hint?: string;
  icon?: IconName;
  disabled?: boolean;
  inputRef?: React.Ref<HTMLInputElement>;
  onFile: (file: File | null) => void;
}) {
  const id = useId();
  return (
    <div className={cx('file-field-shell', disabled && 'is-disabled')}>
      {hint && (
        <label className="field-caption" htmlFor={id}>
          {hint}
        </label>
      )}
      <Glass variant="regular" className={cx('file-field', fileName && 'has-file')}>
        <span className="file-icon" aria-hidden="true">
          <Icon name={fileName ? 'file' : icon} />
        </span>
        <span className="file-name" dir="auto">
          {fileName || label}
        </span>
        <span className="file-action" aria-hidden="true">
          {fileName ? <Icon name="check" /> : <Icon name="plus" />}
        </span>
        <input
          id={id}
          ref={inputRef}
          type="file"
          accept={accept}
          disabled={disabled}
          aria-label={hint ? `${hint} — ${label}` : label}
          onChange={(e) => onFile(e.target.files?.[0] ?? null)}
        />
      </Glass>
    </div>
  );
}

export function ConfirmDialog({
  open,
  title,
  description,
  confirmLabel,
  cancelLabel,
  busy = false,
  onConfirm,
  onOpenChange,
}: {
  open: boolean;
  title: string;
  description: React.ReactNode;
  confirmLabel: string;
  cancelLabel: string;
  busy?: boolean;
  onConfirm: () => void;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title={title}
      description={description}
      dismissible={!busy}
      actions={
        <>
          <Button size="sm" disabled={busy} onClick={() => onOpenChange(false)}>
            {cancelLabel}
          </Button>
          <Button size="sm" destructive loading={busy} onClick={onConfirm}>
            {confirmLabel}
          </Button>
        </>
      }
    />
  );
}

/** Bottom glass sheet used for compact/mobile parameter panels. */
export function ControlSheet({
  open,
  onOpenChange,
  title,
  doneLabel,
  children,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  doneLabel: string;
  children: React.ReactNode;
}) {
  return (
    <Sheet
      open={open}
      onOpenChange={onOpenChange}
      title={title}
      handle
      closeButton
      action={
        <Button size="sm" onClick={() => onOpenChange(false)}>
          {doneLabel}
        </Button>
      }
    >
      <div className="sheet-content">{children}</div>
    </Sheet>
  );
}
