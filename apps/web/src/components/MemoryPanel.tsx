import { useCallback, useEffect, useMemo, useState } from 'react';
import { Button, SearchField, Toolbar } from 'glisse';
import { apiGet, apiSend } from '../api/client';
import { isRtlCode, translator } from '../i18n';
import { Icon } from '../icons';
import type { MemoryItem, MemoryKind, MemoryStats, MemoryStatus, RetrievedMemory } from '../types';
import { ErrorBanner, StatCard } from './common';
import { GlassCard, GlassTextarea, GlisseSelect, LiquidSegmented, NoticeCard, PanelHeader, StatusBadge, SwitchField } from './glisse';

interface Props {
  uiLang: string;
  onChanged: () => void;
}

type StatusFilter = 'all' | MemoryStatus;

const KIND_ITEMS = [
  { value: 'personal', label: 'personal (encrypted)' },
  { value: 'semantic', label: 'semantic (verified knowledge)' },
  { value: 'episodic', label: 'episodic (event)' },
  { value: 'summary', label: 'summary' },
];

export default function MemoryPanel({ uiLang, onChanged }: Props) {
  const t = translator(uiLang);
  const rtl = isRtlCode(uiLang);
  const [items, setItems] = useState<MemoryItem[]>([]);
  const [stats, setStats] = useState<MemoryStats | null>(null);
  const [kind, setKind] = useState<string>('all');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');
  const [search, setSearch] = useState('');
  const [searchResults, setSearchResults] = useState<RetrievedMemory[] | null>(null);
  const [newContent, setNewContent] = useState('');
  const [newKind, setNewKind] = useState<MemoryKind>('personal');
  const [newApproved, setNewApproved] = useState(true);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editText, setEditText] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const qs = new URLSearchParams();
      if (kind !== 'all') qs.set('kind', kind);
      if (statusFilter !== 'all') qs.set('status', statusFilter);
      qs.set('limit', '200');
      const res = await apiGet<{ memories: MemoryItem[]; stats: MemoryStats }>(`/memories?${qs.toString()}`);
      setItems(res.memories);
      setStats(res.stats);
    } catch (e: any) {
      setError(e.message);
    }
  }, [kind, statusFilter]);

  useEffect(() => {
    void load();
  }, [load]);

  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
      await load();
      onChanged();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const addMemory = () =>
    act(async () => {
      if (!newContent.trim()) return;
      await apiSend('/memories', 'POST', {
        content: newContent.trim(),
        kind: newKind,
        status: newApproved ? 'approved' : 'pending',
      });
      setNewContent('');
    });

  const runSearch = () =>
    act(async () => {
      if (!search.trim()) {
        setSearchResults(null);
        return;
      }
      const res = await apiSend<{ results: RetrievedMemory[] }>('/memories/search', 'POST', {
        query: search.trim(),
        k: 8,
      });
      setSearchResults(res.results);
    });

  const sumStatus = (st: MemoryStatus) =>
    Object.entries(stats?.memories ?? {})
      .filter(([k]) => k.endsWith(`:${st}`))
      .reduce((acc, [, v]) => acc + v, 0);

  const statusItems = useMemo(
    () => [
      { value: 'all' as StatusFilter, label: 'All' },
      { value: 'approved' as StatusFilter, label: 'Approved' },
      { value: 'pending' as StatusFilter, label: 'Pending' },
      { value: 'rejected' as StatusFilter, label: 'Rejected' },
    ],
    [],
  );

  return (
    <div className="panel-stack">
      <PanelHeader
        icon="brain"
        title="Persistent Memory Engine"
        description={`SQLite WAL + ${stats?.vector_backend ?? 'vector index'} · survives restarts · pending/rejected memories are never injected into prompts.`}
        actions={
          <Button size="sm" icon={<Icon name="refresh" />} onClick={load} loading={busy}>
            {t('common.refresh')}
          </Button>
        }
      />

      <ErrorBanner message={error} onClose={() => setError(null)} closeLabel={t('common.dismiss')} />

      <div className="stat-grid four">
        <StatCard
          icon="checkCircle"
          label="Approved"
          value={sumStatus('approved')}
          sub="eligible for retrieval"
          tone="green"
        />
        <StatCard
          icon="alert"
          label="Pending approval"
          value={sumStatus('pending')}
          sub="quarantined from prompts"
          tone="amber"
        />
        <StatCard
          icon="sparkles"
          label="Embedder"
          value={stats?.semantic_neural_embedder ? 'Neural' : 'Lexical TF-IDF'}
          sub={`${stats?.embedder ?? ''} · dim ${stats?.embedding_dim ?? ''}`}
        />
        <StatCard
          icon="lock"
          label="Encryption at rest"
          value={stats?.encrypted_at_rest ? 'Enabled' : 'Disabled'}
          sub={stats?.encrypted_at_rest ? 'AES-128-CBC + HMAC (personal + index)' : 'plaintext local DB'}
          tone={stats?.encrypted_at_rest ? 'green' : 'amber'}
        />
      </div>

      <GlassCard
        icon="search"
        title="Semantic / lexical retrieval test"
        subtitle="Searches approved memories only (hybrid lexical + cosine reranking)"
      >
        <Toolbar
          className="memory-search-bar"
          aria-label={t('common.search')}
          items={[
            <SearchField
              key="q"
              size="sm"
              dir="auto"
              value={search}
              placeholder="Ask across long-term memory, e.g. 'What drink does the user prefer?'"
              aria-label={t('common.search')}
              onValueChange={setSearch}
              onKeyDown={(e) => e.key === 'Enter' && runSearch()}
            />,
            [
              {
                label: t('common.search'),
                icon: <Icon name="search" />,
                disabled: busy,
                onSelect: () => void runSearch(),
              },
            ],
            ...(searchResults !== null
              ? [
                  [
                    {
                      label: 'Clear',
                      icon: <Icon name="close" />,
                      onSelect: () => {
                        setSearchResults(null);
                        setSearch('');
                      },
                    },
                  ],
                ]
              : []),
          ]}
        />
        {searchResults !== null && (
          <div className="result-list">
            {searchResults.length === 0 && (
              <p className="muted small empty-inline">
                <Icon name="info" />
                No approved memories matched above threshold.
              </p>
            )}
            {searchResults.map((r) => (
              <div key={r.id} className="result-item">
                <div className="row-between">
                  <StatusBadge tone="muted" icon="database">
                    {r.kind}
                  </StatusBadge>
                  <span className="mono muted small" dir="ltr">
                    hybrid={r.score.toFixed(3)} · cos={String(r.metadata?.cosine ?? '')}
                  </span>
                </div>
                <div dir="auto">{r.content}</div>
              </div>
            ))}
          </div>
        )}
      </GlassCard>

      <GlassCard
        icon="plus"
        title="Add memory"
        subtitle="Personal memories are encrypted at rest when local encryption is enabled"
      >
        <div className="form-grid">
          <GlassTextarea
            dir="auto"
            rows={2}
            value={newContent}
            aria-label="New memory content"
            placeholder="Fact, preference, summary, or verified knowledge…"
            onChange={(e) => setNewContent(e.target.value)}
          />
          <div className="inline-form wrap space-between">
            <div className="inline-form wrap">
              <GlisseSelect
                size="sm"
                value={newKind}
                onValueChange={(v) => setNewKind(v as MemoryKind)}
                items={KIND_ITEMS}
                aria-label="Memory kind"
              />
              <SwitchField
                checked={newApproved}
                onCheckedChange={setNewApproved}
                icon="shield"
                label="Approved immediately"
              />
            </div>
            <Button
              size="sm"
              variant="filled"
              icon={<Icon name="database" />}
              loading={busy}
              disabled={!newContent.trim() || busy}
              onClick={addMemory}
            >
              Store memory
            </Button>
          </div>
        </div>
      </GlassCard>

      <GlassCard
        icon="database"
        title={`Stored memories (${items.length})`}
        subtitle="Edit re-embeds immediately; quarantined items stay out of prompts"
        actions={
          <div className="memory-filters">
            <div className="memory-status-wrap">
              <LiquidSegmented
                items={statusItems}
                value={statusFilter}
                onValueChange={setStatusFilter}
                rtl={rtl}
                size="sm"
                ariaLabel="Filter by status"
              />
            </div>
            <GlisseSelect
              size="sm"
              value={kind}
              onValueChange={setKind}
              aria-label="Filter by kind"
              items={[{ value: 'all', label: 'All kinds' }, ...KIND_ITEMS.map((k) => ({ value: k.value, label: k.value }))]}
            />
          </div>
        }
      >
        <div className="table-list">
          {items.length === 0 && (
            <div className="empty-inline muted">
              <Icon name="brain" />
              <span>No memories yet. Say “Remember that …” in chat or add one above.</span>
            </div>
          )}
          {items.map((m) => (
            <div key={m.id} className={`memory-row status-${m.status}`}>
              <div className="memory-meta">
                <StatusBadge
                  tone={m.status === 'approved' ? 'green' : m.status === 'pending' ? 'amber' : 'muted'}
                  icon={m.status === 'approved' ? 'checkCircle' : m.status === 'pending' ? 'alert' : 'xCircle'}
                >
                  {m.status}
                </StatusBadge>
                <StatusBadge tone="muted">{m.kind}</StatusBadge>
                {!!m.encrypted && (
                  <StatusBadge tone="blue" icon="lock" title="Encrypted at rest">
                    encrypted
                  </StatusBadge>
                )}
                {m.language && <span className="mono muted small">{m.language}</span>}
                <span className="muted small memory-date" dir="ltr">
                  {new Date(m.created_at * 1000).toLocaleString()}
                </span>
              </div>
              {editingId === m.id ? (
                <div className="form-grid memory-edit">
                  <GlassTextarea
                    dir="auto"
                    rows={2}
                    aria-label={`${t('common.edit')}: ${m.kind}`}
                    value={editText}
                    onChange={(e) => setEditText(e.target.value)}
                  />
                  <div className="row-actions">
                    <Button
                      size="sm"
                      variant="filled"
                      icon={<Icon name="check" />}
                      loading={busy}
                      disabled={!editText.trim()}
                      onClick={() =>
                        act(async () => {
                          await apiSend(`/memories/${m.id}`, 'PATCH', { content: editText });
                          setEditingId(null);
                        })
                      }
                    >
                      {t('common.save')} (re-embeds)
                    </Button>
                    <Button size="sm" onClick={() => setEditingId(null)}>
                      {t('common.cancel')}
                    </Button>
                  </div>
                </div>
              ) : (
                <div className="memory-content" dir="auto">
                  {m.content}
                </div>
              )}
              {editingId !== m.id && (
                <div className="row-actions memory-actions">
                  {m.status !== 'approved' && (
                    <Button
                      size="sm"
                      icon={<Icon name="check" />}
                      tint="var(--accent-strong)"
                      disabled={busy}
                      onClick={() => act(() => apiSend(`/memories/${m.id}/status`, 'POST', { status: 'approved' }))}
                    >
                      {t('chat.approve')}
                    </Button>
                  )}
                  {m.status !== 'rejected' && m.status !== 'approved' && (
                    <Button
                      size="sm"
                      icon={<Icon name="close" />}
                      disabled={busy}
                      onClick={() => act(() => apiSend(`/memories/${m.id}/status`, 'POST', { status: 'rejected' }))}
                    >
                      {t('chat.reject')}
                    </Button>
                  )}
                  <Button
                    size="sm"
                    icon={<Icon name="edit" />}
                    disabled={busy}
                    onClick={() => {
                      setEditingId(m.id);
                      setEditText(m.content);
                    }}
                  >
                    {t('common.edit')}
                  </Button>
                  <Button
                    size="sm"
                    destructive
                    icon={<Icon name="trash" />}
                    disabled={busy}
                    onClick={() => act(() => apiSend(`/memories/${m.id}`, 'DELETE'))}
                  >
                    {t('common.delete')}
                  </Button>
                </div>
              )}
            </div>
          ))}
        </div>
      </GlassCard>

      <NoticeCard tone="info" className="small">
        Approved memories are eligible for retrieval; pending and rejected items remain strictly quarantined from prompts.
      </NoticeCard>
    </div>
  );
}
