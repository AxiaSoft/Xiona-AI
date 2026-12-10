import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Button, Glass, Modal, Spinner } from 'glisse';
import { apiGet, apiSend, cancelChat, streamChat } from '../api/client';
import { isRtlCode, translator } from '../i18n';
import { Icon, type IconName } from '../icons';
import type { ChatTurnResult, MemoryItem, ModelDescriptor, RetrievedMemory, StoredMessage, StreamMeta, SystemStatus } from '../types';
import { BrandMark, ErrorBanner, ProvenanceBadge, SafeRichText } from './common';
import {
  ControlSheet,
  GlassTextarea,
  GlisseSelect,
  LiquidSegmented,
  NoticeCard,
  SliderField,
  StepperField,
  SwitchField,
  useMediaQuery,
} from './glisse';

interface Props {
  uiLang: string;
  status: SystemStatus | null;
  sessionId: string | null;
  onSessionChange: (sid: string) => void;
  onOpenModels: () => void;
  onDataChanged: () => void;
}

interface DisplayMsg {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  model_id?: string | null;
  provenance?: any;
  usage?: ChatTurnResult['usage'];
  memories?: RetrievedMemory[];
  reasoning?: string[];
  generated_by?: string | null;
  streaming?: boolean;
  finish_reason?: string;
  approved_for_learning?: number;
}

const RESPONSE_LANGS = [
  { value: 'auto', label: 'auto' },
  { value: 'fa', label: 'فارسی' },
  { value: 'en', label: 'English' },
  { value: 'ar', label: 'العربية' },
  { value: 'de', label: 'Deutsch' },
  { value: 'fr', label: 'Français' },
  { value: 'es', label: 'Español' },
  { value: 'zh', label: '中文' },
  { value: 'ja', label: '日本語' },
  { value: 'ko', label: '한국어' },
  { value: 'ru', label: 'Русский' },
  { value: 'tr', label: 'Türkçe' },
  { value: 'hi', label: 'हिन्दी' },
];

type TempPreset = 'precise' | 'balanced' | 'creative';

export default function ChatPanel({ uiLang, status, sessionId, onSessionChange, onOpenModels, onDataChanged }: Props) {
  const t = useMemo(() => translator(uiLang), [uiLang]);
  const rtl = isRtlCode(uiLang);
  const compactOverlay = useMediaQuery('(max-width: 700px)');
  const [messages, setMessages] = useState<DisplayMsg[]>([]);
  const [availableModels, setAvailableModels] = useState<ModelDescriptor[]>([]);
  const [selectedModelId, setSelectedModelId] = useState('');
  const [modelBusy, setModelBusy] = useState(false);
  const [input, setInput] = useState('');
  const [lang, setLang] = useState('auto');
  const [useMemory, setUseMemory] = useState(true);
  const [approveTurn, setApproveTurn] = useState(false);
  const [maxTokens, setMaxTokens] = useState(256);
  const [temperature, setTemperature] = useState(0.7);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [noModel, setNoModel] = useState(false);
  const [pendingCandidates, setPendingCandidates] = useState<MemoryItem[]>([]);
  const [expandedMeta, setExpandedMeta] = useState<string | null>(null);
  const [correctionFor, setCorrectionFor] = useState<string | null>(null);
  const [correctionText, setCorrectionText] = useState('');
  const [feedbackSaved, setFeedbackSaved] = useState<Record<string, string>>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef<string>('');
  const streamSessionRef = useRef<string | null>(null);
  const sessionIdRef = useRef<string | null>(sessionId);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  sessionIdRef.current = sessionId;

  useEffect(() => {
    let cancelled = false;
    apiGet<{ models: ModelDescriptor[] }>('/models')
      .then((res) => {
        if (cancelled) return;
        setAvailableModels(res.models.filter((model) => model.installed));
        setSelectedModelId(status?.models.active_model_id ?? res.models.find((m) => m.loaded)?.id ?? res.models.find((m) => m.installed)?.id ?? '');
      })
      .catch((e) => !cancelled && setError(e.message));
    return () => { cancelled = true; };
  }, [status?.models.active_model_id]);

  const loadSelectedModel = async () => {
    if (!selectedModelId || modelBusy || busy) return;
    setModelBusy(true);
    setError(null);
    try {
      await apiSend(`/models/load/${encodeURIComponent(selectedModelId)}`, 'POST', {});
      await onDataChanged();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setModelBusy(false);
    }
  };

  useEffect(() => {
    let cancelled = false;
    setError(null);
    if (!sessionId) {
      if (streamSessionRef.current === null) setMessages([]);
      return;
    }
    // Never overwrite in-flight streamed tokens with a pre-persist fetch of the same session.
    if (streamSessionRef.current === sessionId) return;
    apiGet<{ messages: StoredMessage[] }>(`/sessions/${sessionId}/messages`)
      .then((res) => {
        if (cancelled) return;
        setMessages(
          res.messages
            .filter((m) => m.role === 'user' || m.role === 'assistant')
            .map((m) => ({
              id: m.id,
              role: m.role as 'user' | 'assistant',
              content: m.content,
              model_id: m.model_id,
              provenance: m.metadata?.provenance,
              usage: m.usage,
              generated_by: m.metadata?.source,
              approved_for_learning: m.approved_for_learning,
            })),
        );
      })
      .catch((e) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, [sessionId]);

  useEffect(() => {
    const scroller = bottomRef.current?.parentElement;
    if (!scroller) return;
    if (messages.length === 0) {
      scroller.scrollTop = 0;
      return;
    }
    // Scroll only the message list; scrollIntoView also drags outer mobile ancestors.
    scroller.scrollTo({ top: scroller.scrollHeight, behavior: busy ? 'auto' : 'smooth' });
  }, [messages, busy]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    const maxHeight = window.matchMedia('(max-width: 640px)').matches ? 76 : 100;
    el.style.height = `${Math.min(el.scrollHeight, maxHeight)}px`;
  }, [input]);

  const loadPending = async (ids: string[]) => {
    if (!ids.length) return;
    const items = await Promise.all(
      ids.map(async (id) => {
        try {
          return await apiGet<MemoryItem>(`/memories/${id}`);
        } catch {
          return null;
        }
      }),
    );
    setPendingCandidates((prev) => {
      const map = new Map(prev.map((p) => [p.id, p]));
      items.forEach((it) => it && map.set(it.id, it));
      return Array.from(map.values());
    });
  };

  const handleSend = async () => {
    const text = input.trim();
    if (!text || busy) return;
    setError(null);
    setNoModel(false);
    setInput('');
    const tempUserId = `tmp-u-${Date.now()}`;
    const tempAsstId = `tmp-a-${Date.now()}`;
    setMessages((prev) => [
      ...prev,
      { id: tempUserId, role: 'user', content: text },
      { id: tempAsstId, role: 'assistant', content: '', streaming: true },
    ]);
    setBusy(true);
    const startingSession = sessionIdRef.current;
    streamSessionRef.current = startingSession ?? 'pending-new-session';
    const reqId = crypto.randomUUID();
    requestIdRef.current = reqId;
    const controller = new AbortController();
    abortRef.current = controller;
    let localSession = startingSession;
    let pendingDelta = '';
    let deltaFlushTimer: number | null = null;
    const flushDelta = () => {
      if (deltaFlushTimer !== null) {
        window.clearTimeout(deltaFlushTimer);
        deltaFlushTimer = null;
      }
      if (!pendingDelta) return;
      const chunk = pendingDelta;
      pendingDelta = '';
      setMessages((prev) =>
        prev.map((m) => (m.id === tempAsstId ? { ...m, content: m.content + chunk } : m)),
      );
    };
    let provenance: any = null;
    let modelId: string | null = null;
    let memories: RetrievedMemory[] = [];
    let reasoning: string[] = [];
    let generatedBy: string | null = null;

    await streamChat(
      {
        message: text,
        session_id: startingSession,
        request_id: reqId,
        language: lang,
        use_memory: useMemory,
        memory_top_k: 5,
        approved_for_learning: approveTurn,
        params: { max_tokens: maxTokens, temperature, top_p: 0.9, top_k: 40, repeat_penalty: 1.1 },
      },
      {
        onMeta: (meta: StreamMeta) => {
          localSession = meta.session_id;
          streamSessionRef.current = meta.session_id;
          sessionIdRef.current = meta.session_id;
          provenance = meta.provenance;
          modelId = meta.model_id;
          generatedBy = meta.generated_by ?? null;
          memories = meta.memories_used ?? [];
          reasoning = meta.reasoning_steps ?? [];
          if (!startingSession) onSessionChange(meta.session_id);
          if (meta.pending_memory_candidates?.length) void loadPending(meta.pending_memory_candidates);
          if (meta.warnings?.length) setError(meta.warnings.join(' '));
          setMessages((prev) =>
            prev.map((m) =>
              m.id === tempAsstId
                ? { ...m, model_id: modelId, provenance, generated_by: generatedBy, memories, reasoning }
                : m,
            ),
          );
        },
        onDelta: (delta) => {
          pendingDelta += delta;
          // Coalesce fast SSE fragments into at most ~30 UI updates per second.
          if (deltaFlushTimer === null) {
            deltaFlushTimer = window.setTimeout(flushDelta, 33);
          }
        },
        onDone: (done) => {
          flushDelta();
          setMessages((prev) =>
            prev.map((m) => {
              if (m.id === tempUserId)
                return { ...m, id: done.user_message_id, approved_for_learning: approveTurn ? 1 : 0 };
              if (m.id === tempAsstId)
                return {
                  ...m,
                  id: done.message_id,
                  streaming: false,
                  usage: done.usage,
                  finish_reason: done.finish_reason,
                };
              return m;
            }),
          );
          if (!localSession && done.session_id) {
            localSession = done.session_id;
            onSessionChange(done.session_id);
          }
          onDataChanged();
        },
        onError: (err: any) => {
          flushDelta();
          if (err?.code === 'no_model_available') setNoModel(true);
          setError(err.message ?? String(err));
          setMessages((prev) => prev.filter((m) => !(m.id === tempAsstId && !m.content)));
        },
        onCancelled: () => {
          flushDelta();
          setMessages((prev) => prev.filter((m) => m.id !== tempAsstId && m.id !== tempUserId));
          const sid = localSession;
          if (sid) {
            window.setTimeout(() => {
              void apiGet<{ messages: StoredMessage[] }>(`/sessions/${sid}/messages`)
                .then((res) => {
                  if (sessionIdRef.current !== sid) return;
                  setMessages(
                    res.messages
                      .filter((m) => m.role === 'user' || m.role === 'assistant')
                      .map((m) => ({
                        id: m.id,
                        role: m.role as 'user' | 'assistant',
                        content: m.content,
                        model_id: m.model_id,
                        provenance: m.metadata?.provenance,
                        usage: m.usage,
                        generated_by: m.metadata?.source,
                        finish_reason: m.metadata?.finish_reason,
                        approved_for_learning: m.approved_for_learning,
                      })),
                  );
                })
                .catch(() => undefined);
            }, 350);
          }
          onDataChanged();
        },
      },
      controller.signal,
    );
    flushDelta();
    streamSessionRef.current = null;
    setBusy(false);
    setMessages((prev) => prev.map((m) => (m.id === tempAsstId ? { ...m, streaming: false } : m)));
  };

  const handleStop = async () => {
    abortRef.current?.abort();
    if (requestIdRef.current) await cancelChat(requestIdRef.current, sessionIdRef.current);
  };

  const sendFeedback = async (messageId: string, rating: number, correction?: string) => {
    try {
      await apiSend('/learning/feedback', 'POST', {
        message_id: messageId,
        rating,
        correction: correction || null,
        approve_for_learning: true,
      });
      setFeedbackSaved((p) => ({
        ...p,
        [messageId]: rating > 0 ? 'Approved turn for learning' : 'Correction saved (SFT + DPO)',
      }));
      setCorrectionFor(null);
      setCorrectionText('');
      onDataChanged();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const copyMessage = async (m: DisplayMsg) => {
    try {
      await navigator.clipboard.writeText(m.content);
      setCopiedId(m.id);
      window.setTimeout(() => setCopiedId((cur) => (cur === m.id ? null : cur)), 1600);
    } catch {
      setError('Clipboard is unavailable in this browser context.');
    }
  };

  const moderateCandidate = async (id: string, nextStatus: 'approved' | 'rejected') => {
    await apiSend(`/memories/${id}/status`, 'POST', { status: nextStatus });
    setPendingCandidates((prev) => prev.filter((p) => p.id !== id));
    onDataChanged();
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void handleSend();
    }
  };

  const preset: TempPreset = temperature <= 0.35 ? 'precise' : temperature <= 0.85 ? 'balanced' : 'creative';
  const presetItems = useMemo(
    () => [
      { value: 'precise' as TempPreset, label: t('chat.precise') },
      { value: 'balanced' as TempPreset, label: t('chat.balanced') },
      { value: 'creative' as TempPreset, label: t('chat.creative') },
    ],
    [t],
  );
  const langItems = useMemo(
    () =>
      RESPONSE_LANGS.map((l) => ({
        value: l.value,
        label: l.value === 'auto' ? t('chat.auto') : l.label,
      })),
    [t],
  );

  const isPersianUi = uiLang.startsWith('fa');
  const suggestions: Array<{ icon: IconName; label: string; prompt: string }> = isPersianUi
    ? [
        {
          icon: 'brain',
          label: 'جواب‌ها را کوتاه و روشن کن',
          prompt: 'از این به بعد پاسخ‌ها را کوتاه و روشن بده.',
        },
        {
          icon: 'calculator',
          label: 'یک محاسبه را مرحله‌به‌مرحله حل کن',
          prompt: '۲۳ × ۱۹ را مرحله‌به‌مرحله حساب کن.',
        },
        {
          icon: 'code',
          label: 'یک قطعه‌کد را توضیح بده',
          prompt: 'یک نمونهٔ کوتاه Rust بنویس و هر خط را توضیح بده.',
        },
      ]
    : [
        {
          icon: 'brain',
          label: 'Keep answers concise and clear',
          prompt: 'From now on, keep your answers concise and clear.',
        },
        {
          icon: 'calculator',
          label: 'Solve a calculation step by step',
          prompt: 'Calculate 23 × 19 step by step.',
        },
        {
          icon: 'code',
          label: 'Explain a short code sample',
          prompt: 'Write a short Rust example and explain each line.',
        },
      ];

  const settingsBody = (
    <div className="gen-settings-body">
      <div className="settings-row">
        <span className="field-caption">{t('chat.preset')}</span>
        <LiquidSegmented
          items={presetItems}
          value={preset}
          onValueChange={(p) => setTemperature(p === 'precise' ? 0.2 : p === 'balanced' ? 0.7 : 1.2)}
          rtl={rtl}
          size="md"
          className="preset-segments"
          ariaLabel={t('chat.preset')}
        />
      </div>
      <SliderField
        label={t('chat.temperature')}
        icon="thermometer"
        value={temperature}
        min={0}
        max={2}
        step={0.05}
        onValueChange={setTemperature}
        format={(v) => v.toFixed(2)}
      />
      <StepperField
        label={t('chat.maxTokens')}
        icon="hash"
        value={maxTokens}
        min={16}
        max={2048}
        step={16}
        onValueChange={(v) => setMaxTokens(Math.round(v))}
      />
      <div className="settings-divider" role="separator" />
      <SwitchField
        checked={approveTurn}
        onCheckedChange={setApproveTurn}
        icon="sparkles"
        label={t('chat.approveTurn')}
        hint={t('chat.approveTurnHint')}
        showHint
        className="settings-switch"
      />
      <p className="muted small settings-note">
        <Icon name="info" />
        {t('chat.settingsNote')}
      </p>
    </div>
  );

  return (
    <div className="chat-layout">
      <header className="chat-heading">
        <div className="chat-heading-copy">
          <span className="chat-eyebrow">XIONA</span>
          <h1>{uiLang.startsWith('fa') ? (sessionId ? 'گفت‌وگو' : 'گفت‌وگوی تازه') : (sessionId ? 'Conversation' : 'New chat')}</h1>
        </div>
        <div className="chat-model-control" aria-label={uiLang.startsWith('fa') ? 'انتخاب مدل زیونا' : 'XIONA model selector'}>
          <span className={`dot ${status?.models.active_model_id ? 'dot-green' : 'dot-grey'}`} aria-hidden="true" />
          {availableModels.length ? (
            <>
              <GlisseSelect
                size="sm"
                value={selectedModelId}
                onValueChange={setSelectedModelId}
                items={availableModels.map((model) => ({ value: model.id, label: model.name }))}
                aria-label={uiLang.startsWith('fa') ? 'مدل' : 'Model'}
              />
              {selectedModelId !== status?.models.active_model_id && (
                <Button size="sm" loading={modelBusy} disabled={busy || modelBusy} onClick={loadSelectedModel}>
                  {uiLang.startsWith('fa') ? 'بارگذاری' : 'Load model'}
                </Button>
              )}
            </>
          ) : (
            <span className="chat-model-empty">{uiLang.startsWith('fa') ? 'مدل آموزش‌دیده‌ای در دسترس نیست' : 'No trained XIONA model yet'}</span>
          )}
        </div>
      </header>
      <div className="chat-toolbar">
        <div className="toolbar-primary">
          <div className="lang-control">
            <Icon name="globe" />
            <GlisseSelect
              size="sm"
              value={lang}
              onValueChange={setLang}
              items={langItems}
              aria-label={t('chat.language')}
            />
          </div>
          <SwitchField
            checked={useMemory}
            onCheckedChange={setUseMemory}
            icon="brain"
            ariaLabel={t('chat.useMemory')}
            label={
              <>
                <span className="label-wide">{t('chat.useMemory')}</span>
                <span className="label-narrow">{t('chat.useMemoryShort')}</span>
              </>
            }
            hint="Only approved/verified memories are ever injected"
            className="toolbar-switch"
          />
          {approveTurn && (
            <span className="learning-optin-dot" title={t('chat.approveTurn')}>
              <Icon name="sparkles" />
              <span>{t('chat.learningOn')}</span>
            </span>
          )}
        </div>
        <div className="toolbar-secondary">
          <span className="gen-readout mono" dir="ltr" title={t('chat.settings')}>
            T {temperature.toFixed(2)} · {maxTokens} tok
          </span>
          <Button
            size="sm"
            icon={<Icon name="sliders" />}
            data-testid="gen-settings"
            aria-label={t('chat.settings')}
            title={t('chat.settings')}
            aria-expanded={settingsOpen}
            onClick={() => setSettingsOpen(true)}
          >
            <span className="settings-btn-label">{t('chat.settingsShort')}</span>
          </Button>
        </div>
      </div>

      <ErrorBanner message={error} onClose={() => setError(null)} closeLabel={t('common.dismiss')} />

      {noModel && (
        <NoticeCard
          tone="warn"
          title={t('chat.noModel')}
          actions={
            <Button size="sm" icon={<Icon name="layers" />} onClick={onOpenModels}>
              {t('chat.openModels')}
            </Button>
          }
        >
          No XIONA language checkpoint is installed yet. Prepare a rights-reviewed corpus and train an independent Xio pilot; external pretrained downloads are disabled.
        </NoticeCard>
      )}

      {pendingCandidates.length > 0 && (
        <Glass variant="regular" className="notice-card info candidates-card">
          <div className="notice-icon" aria-hidden="true">
            <Icon name="sparkles" />
          </div>
          <div className="notice-body">
            <div className="notice-title">{t('chat.pendingTitle')}</div>
            <div className="candidate-list">
              {pendingCandidates.map((c) => (
                <div key={c.id} className="candidate-row">
                  <span className="candidate-text" dir="auto">
                    {c.content}
                  </span>
                  <div className="row-actions">
                    <Button
                      size="sm"
                      icon={<Icon name="check" />}
                      tint="var(--accent-strong)"
                      className="candidate-approve"
                      onClick={() => moderateCandidate(c.id, 'approved')}
                    >
                      {t('chat.approve')}
                    </Button>
                    <Button
                      size="sm"
                      icon={<Icon name="close" />}
                      onClick={() => moderateCandidate(c.id, 'rejected')}
                    >
                      {t('chat.reject')}
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </Glass>
      )}

      <div className="messages-scroll">
        {messages.length === 0 && !busy && (
          <div className="empty-state">
            <div className="empty-hero">
              <div className="empty-halo" aria-hidden="true" />
              <div className="empty-logo">
                <BrandMark size={92} alt="XIONA" />
              </div>
            </div>
            <div className="empty-lockup" dir="ltr">
              <span className="empty-wordmark">xiona</span>
              <span className="brand-ai">AI</span>
            </div>
            <h2>{t('chat.emptyTitle')}</h2>
            <p>{t('chat.emptyBody')}</p>
            <div className="empty-chips">
              {suggestions.map((s) => (
                <Glass
                  key={s.icon}
                  variant="regular"
                  interactive
                  className="chip"
                  role="button"
                  tabIndex={0}
                  dir="auto"
                  onClick={() => {
                    setInput(s.prompt);
                    textareaRef.current?.focus();
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      setInput(s.prompt);
                      textareaRef.current?.focus();
                    }
                  }}
                >
                  <span className="chip-icon" aria-hidden="true">
                    <Icon name={s.icon} />
                  </span>
                  <span>{s.label}</span>
                </Glass>
              ))}
            </div>
            <div className="empty-meta">
              {status?.models.active_model_id && (
                <>
                  <ProvenanceBadge provenance={status.models.active_provenance} />
                  <code dir="ltr">{status.models.active_model_id}</code>
                </>
              )}
              <span className="empty-privacy">
                <Icon name="lock" />
                {t('common.offlineLocal')}
              </span>
            </div>
          </div>
        )}

        {messages.map((m) => (
          <div key={m.id} className={`msg-row ${m.role}`}>
            <div className={`msg-avatar ${m.role}`} aria-hidden="true">
              {m.role === 'user' ? <Icon name="user" /> : <BrandMark size={24} />}
            </div>
            <div className="msg-body">
              <div className="msg-head">
                <span className="msg-author">{m.role === 'user' ? t('common.you') : 'XIONA'}</span>
                {m.role === 'assistant' && m.provenance && <ProvenanceBadge provenance={m.provenance} />}
                {m.role === 'assistant' && m.generated_by?.startsWith('memory_engine') && (
                  <span
                    className="badge badge-muted"
                    title="Deterministic memory confirmation — no LLM tokens used"
                  >
                    <Icon name="brain" />
                    Memory engine
                  </span>
                )}
                {m.finish_reason === 'cancelled' && (
                  <span className="badge badge-muted">
                    <Icon name="stop" />
                    stopped
                  </span>
                )}
                {m.approved_for_learning === 1 && (
                  <span className="badge badge-green">
                    <Icon name="check" />
                    learning-approved
                  </span>
                )}
              </div>
              {m.role === 'user' ? (
                <Glass variant="regular" className="msg-bubble user">
                  <div className="msg-content" dir="auto">
                    {m.content ? (
                      <SafeRichText text={m.content} />
                    ) : m.streaming ? (
                      <span className="streaming-indicator" aria-label={t('common.loading')}>
                        <Spinner size="sm" />
                        <span className="stream-caret" aria-hidden="true" />
                      </span>
                    ) : null}
                  </div>
                </Glass>
              ) : (
                <div className="msg-bubble assistant">
                  <div className="msg-content" dir="auto">
                    {m.content ? (
                      <SafeRichText text={m.content} />
                    ) : m.streaming ? (
                      <span className="streaming-indicator" aria-label={t('common.loading')}>
                        <Spinner size="sm" />
                        <span className="stream-caret" aria-hidden="true" />
                      </span>
                    ) : null}
                  </div>
                </div>
              )}
              {m.role === 'assistant' && !m.streaming && m.content && (
                <div className="msg-footer">
                  {m.usage?.tokens_per_second ? (
                    <span className="msg-usage mono" dir="ltr">
                      <Icon name="activity" />
                      {m.usage.tokens_per_second} tok/s · {m.usage.prompt_tokens ?? '?'}→
                      {m.usage.completion_tokens ?? '?'}
                    </span>
                  ) : m.generated_by ? (
                    <span className="msg-usage">{m.generated_by}</span>
                  ) : null}
                  <div className="msg-actions">
                    {!!m.memories?.length && (
                      <Button
                        size="sm"
                        icon={<Icon name="brain" />}
                        className="msg-action"
                        aria-expanded={expandedMeta === m.id}
                        onClick={() => setExpandedMeta(expandedMeta === m.id ? null : m.id)}
                      >
                        {m.memories.length} {t('chat.memoriesUsed')}
                      </Button>
                    )}
                    <Button
                      size="sm"
                      icon={<Icon name={copiedId === m.id ? 'check' : 'copy'} />}
                      className="msg-action icon-only-action"
                      aria-label={copiedId === m.id ? t('common.copied') : t('common.copy')}
                      title={copiedId === m.id ? t('common.copied') : t('common.copy')}
                      onClick={() => copyMessage(m)}
                    />
                    {!m.id.startsWith('tmp-') && (
                      <>
                        <Button
                          size="sm"
                          icon={<Icon name="thumbUp" />}
                          className="msg-action"
                          title={t('chat.feedbackGood')}
                          onClick={() => sendFeedback(m.id, 1)}
                        >
                          {t('chat.feedbackGood')}
                        </Button>
                        <Button
                          size="sm"
                          icon={<Icon name="thumbDown" />}
                          className="msg-action"
                          title={t('chat.feedbackBad')}
                          onClick={() => {
                            setCorrectionFor(correctionFor === m.id ? null : m.id);
                            setCorrectionText(m.content);
                          }}
                        >
                          {t('chat.feedbackBad')}
                        </Button>
                      </>
                    )}
                  </div>
                  {feedbackSaved[m.id] && (
                    <span className="feedback-saved text-green">
                      <Icon name="checkCircle" />
                      {feedbackSaved[m.id]}
                    </span>
                  )}
                </div>
              )}
              {expandedMeta === m.id && !!m.memories?.length && (
                <Glass variant="regular" className="memory-popover">
                  {m.memories.map((mem) => (
                    <div key={mem.id} className="memory-ref">
                      <span className="badge badge-muted">{mem.kind}</span>
                      <span className="memory-ref-text" dir="auto">
                        {mem.content}
                      </span>
                      <span className="muted mono small" dir="ltr">
                        cos={mem.metadata?.cosine ?? '?'}
                      </span>
                    </div>
                  ))}
                </Glass>
              )}
              {correctionFor === m.id && (
                <div className="correction-box">
                  <GlassTextarea
                    rows={4}
                    dir="auto"
                    aria-label={t('chat.feedbackBad')}
                    value={correctionText}
                    placeholder={t('chat.correctionPlaceholder')}
                    onChange={(e) => setCorrectionText(e.target.value)}
                  />
                  <div className="row-actions">
                    <Button
                      size="sm"
                      variant="filled"
                      icon={<Icon name="check" />}
                      disabled={!correctionText.trim() || correctionText.trim() === m.content.trim()}
                      onClick={() => sendFeedback(m.id, -1, correctionText.trim())}
                    >
                      {t('chat.submitCorrection')}
                    </Button>
                    <Button size="sm" onClick={() => setCorrectionFor(null)}>
                      {t('common.cancel')}
                    </Button>
                  </div>
                </div>
              )}
            </div>
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      <div className={`composer ${busy ? 'is-busy' : ''}`}>
        <Glass variant="regular" className="composer-field">
          <textarea
            ref={textareaRef}
            value={input}
            dir="auto"
            rows={1}
            enterKeyHint="send"
            aria-label={t('nav.chat')}
            placeholder={t('chat.placeholder')}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
          />
          {busy ? (
            <Button
              size="lg"
              destructive
              icon={<Icon name="stop" />}
              className="composer-btn composer-stop"
              aria-label={t('chat.stop')}
              title={t('chat.stop')}
              onClick={handleStop}
            />
          ) : (
            <Button
              size="lg"
              variant="filled"
              icon={<Icon name="send" />}
              className="composer-btn composer-send"
              aria-label={t('chat.send')}
              title={t('chat.send')}
              disabled={!input.trim() || busy}
              onClick={handleSend}
            />
          )}
        </Glass>
      </div>

      {compactOverlay ? (
        <ControlSheet
          open={settingsOpen}
          onOpenChange={setSettingsOpen}
          title={t('chat.settings')}
          doneLabel={t('common.done')}
        >
          {settingsBody}
        </ControlSheet>
      ) : (
        <Modal
          open={settingsOpen}
          onOpenChange={setSettingsOpen}
          title={t('chat.settings')}
          size="sm"
          action={
            <Button variant="filled" onClick={() => setSettingsOpen(false)}>
              {t('common.done')}
            </Button>
          }
        >
          {settingsBody}
        </Modal>
      )}
    </div>
  );
}
