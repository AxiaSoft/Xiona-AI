import { useCallback, useEffect, useRef, useState } from 'react';
import { Button, Input, Progress } from 'glisse';
import { apiGet, apiSend } from '../api/client';
import { translator } from '../i18n';
import { Icon } from '../icons';
import type { DatasetInfo, ModelDescriptor, TrainingJob } from '../types';
import { ErrorBanner, StatCard } from './common';
import { FileField, GlassCard, GlassTextarea, GlisseSelect, NoticeCard, PanelHeader, StatusBadge, StepperField, SwitchField } from './glisse';

interface Props {
  uiLang?: string;
  onChanged: () => void;
}

interface DocItem {
  id: string;
  title: string;
  verified: boolean;
  chunk_count: number;
  language: string | null;
  sha256: string;
}

const DOC_ACCEPT = '.txt,.md,.markdown,.rst,.pdf,.html,.htm,.csv,.json';

export default function LearningPanel({ uiLang = 'en', onChanged }: Props) {
  const t = translator(uiLang);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [docs, setDocs] = useState<DocItem[]>([]);
  const [models, setModels] = useState<ModelDescriptor[]>([]);
  const [activeJob, setActiveJob] = useState<TrainingJob | null>(null);
  const [evalReport, setEvalReport] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  // Knowledge update without retraining
  const [kTitle, setKTitle] = useState('');
  const [kText, setKText] = useState('');
  const [kQuery, setKQuery] = useState('');
  const [kVerified, setKVerified] = useState(true);
  const [kResult, setKResult] = useState<any>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [docFileName, setDocFileName] = useState<string | null>(null);

  // Training config
  const [mode, setMode] = useState<'from_scratch' | 'lora' | 'full_finetune'>('from_scratch');
  const [selectedDataset, setSelectedDataset] = useState<string>('');
  const [baseModel, setBaseModel] = useState<string>('');
  const [steps, setSteps] = useState(200);
  const [vocabSize, setVocabSize] = useState(4000);
  const [lr, setLr] = useState(0.001);
  const [loraRank, setLoraRank] = useState(8);
  const [loraAlpha, setLoraAlpha] = useState(16);

  const refreshAll = useCallback(async () => {
    try {
      const [ds, dc, md] = await Promise.all([
        apiGet<{ datasets: DatasetInfo[] }>('/learning/datasets'),
        apiGet<{ documents: DocItem[] }>('/learning/documents'),
        apiGet<{ models: ModelDescriptor[] }>('/models'),
      ]);
      setDatasets(ds.datasets);
      setDocs(dc.documents);
      setModels(md.models.filter((m) => m.installed && m.backend === 'torch_xiona'));
    } catch (e: any) {
      setError(e.message);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  // Poll active training job
  useEffect(() => {
    if (!activeJob || ['completed', 'failed', 'cancelled'].includes(activeJob.status)) return;
    const timer = window.setInterval(async () => {
      try {
        const j = await apiGet<TrainingJob>(`/learning/jobs/${activeJob.job_id}`);
        setActiveJob(j);
        if (['completed', 'failed', 'cancelled'].includes(j.status)) {
          await refreshAll();
          onChanged();
        }
      } catch (e: any) {
        setError(e.message);
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [activeJob?.job_id, activeJob?.status, refreshAll, onChanged]);

  const run = async (label: string, fn: () => Promise<void>) => {
    setBusy(label);
    setError(null);
    setNotice(null);
    try {
      await fn();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(null);
    }
  };

  const buildDataset = () =>
    run('dataset', async () => {
      const ds = await apiSend<any>('/learning/datasets/build', 'POST', {});
      setNotice(
        ds.deduplicated
          ? `Content unchanged — reused immutable dataset ${ds.version} (idempotent).`
          : `Built dataset ${ds.version}: ${ds.train_count} train / ${ds.val_count} val samples, ${ds.dpo_count} DPO pairs.`,
      );
      setSelectedDataset(ds.version);
      await refreshAll();
      onChanged();
    });

  const submitKnowledge = () =>
    run('knowledge', async () => {
      const res = await apiSend<any>('/learning/knowledge-update', 'POST', {
        title: kTitle.trim(),
        text: kText.trim(),
        verified: kVerified,
        test_query: kQuery.trim() || null,
      });
      setKResult(res);
      await refreshAll();
      onChanged();
    });

  const uploadDoc = (file: File) =>
    run('upload', async () => {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('verified', String(kVerified));
      const res = await apiSend<any>('/learning/documents/ingest', 'POST', fd);
      setNotice(
        res.deduplicated
          ? `Document already ingested (${res.chunk_count} chunks).`
          : `Ingested ${res.chunk_count} chunks (${res.status}).`,
      );
      setDocFileName(null);
      if (fileRef.current) fileRef.current.value = '';
      await refreshAll();
      onChanged();
    });

  const startTraining = () =>
    run('train', async () => {
      const res = await apiSend<{ job_id: string }>('/learning/train', 'POST', {
        dataset_version: selectedDataset || null,
        mode,
        steps,
        vocab_size: vocabSize,
        base_model_id: mode === 'from_scratch' ? null : baseModel || null,
        learning_rate: lr,
        lora_rank: loraRank,
        lora_alpha: loraAlpha,
        auto_promote: true,
      });
      const j = await apiGet<TrainingJob>(`/learning/jobs/${res.job_id}`);
      setActiveJob(j);
    });

  const runEvals = (includeGen: boolean) =>
    run('eval', async () => {
      const res = await apiSend<any>('/learning/evaluate', 'POST', { include_generation: includeGen });
      setEvalReport(res);
    });

  const nativeModels = models.filter((m) => m.backend === 'torch_xiona');
  const jobRunning = !!activeJob && !['completed', 'failed', 'cancelled'].includes(activeJob.status);
  const lastStep = activeJob?.progress?.length ? activeJob.progress[activeJob.progress.length - 1].step : 0;

  return (
    <div className="panel-stack">
      <PanelHeader
        icon="learning"
        title="Continuous Learning & Verifiable Evaluation"
        description="Learning is gated: only user-approved turns, corrections, and verified documents enter datasets. Models are promoted only when held-out validation loss measurably improves."
        actions={
          <div className="row-actions">
            <Button
              size="sm"
              icon={<Icon name="flask" />}
              loading={busy === 'eval'}
              disabled={busy !== null && busy !== 'eval'}
              onClick={() => runEvals(false)}
            >
              Run fast evals
            </Button>
            <Button
              size="sm"
              icon={<Icon name="sparkles" />}
              loading={busy === 'eval'}
              disabled={busy !== null && busy !== 'eval'}
              onClick={() => runEvals(true)}
            >
              Run all + LLM QA
            </Button>
          </div>
        }
      />

      <ErrorBanner message={error} onClose={() => setError(null)} closeLabel={t('common.dismiss')} />
      {notice && <NoticeCard tone="success">{notice}</NoticeCard>}

      {evalReport && (
        <GlassCard
          icon="flask"
          title="Latest evaluation report"
          subtitle="Deterministic language & retrieval suites + honest generation smoke tests"
        >
          <div className="stat-grid four">
            <StatCard
              inset
              icon="translate"
              label="Detection accuracy (12 langs)"
              value={`${(evalReport.language_detection.accuracy * 100).toFixed(1)}%`}
              sub={`macro-F1 ${(evalReport.language_detection.macro_f1 * 100).toFixed(1)}% · ${evalReport.language_detection.samples} sentences`}
              tone="green"
            />
            <StatCard
              inset
              icon="search"
              label="Memory Recall@3"
              value={`${(evalReport.memory_retrieval.recall_at_3 * 100).toFixed(1)}%`}
              sub={`MRR@3 ${Number(evalReport.memory_retrieval.mrr_at_3 ?? 0).toFixed(3)} · nDCG@3 ${Number(evalReport.memory_retrieval.ndcg_at_3 ?? 0).toFixed(3)}`}
              tone="green"
            />
            <StatCard
              inset
              icon="brain"
              label="Retrieval embedder"
              value={evalReport.memory_retrieval.is_semantic_neural ? 'Neural' : 'Lexical TF-IDF'}
              sub={evalReport.memory_retrieval.note}
            />
            <StatCard
              inset
              icon="chat"
              label="LLM QA smoke (6 prompts)"
              value={
                !evalReport.generation_qa || evalReport.generation_qa.skipped
                  ? 'Not run'
                  : `${evalReport.generation_qa.passed ?? 0}/${evalReport.generation_qa.total ?? 6}`
              }
              sub={
                !evalReport.generation_qa
                  ? 'Fast mode skips generation. Use "Run all + LLM QA" to measure real model outputs.'
                  : evalReport.generation_qa.skipped
                    ? evalReport.generation_qa.reason
                    : `${evalReport.generation_qa.avg_tokens_per_second} tok/s · ${evalReport.generation_qa.model_id}`
              }
              tone={
                !evalReport.generation_qa || evalReport.generation_qa.skipped
                  ? undefined
                  : evalReport.generation_qa.accuracy === 1
                    ? 'green'
                    : 'amber'
              }
            />
          </div>
          <div className="two-col top-gap">
            <div className="sub-panel">
              <h4>Per-language detection F1</h4>
              <div className="lang-bars">
                {Object.entries(evalReport.language_detection.per_language as Record<string, any>).map(([code, m]) => (
                  <div key={code} className="lang-bar-row">
                    <span className="mono">{code}</span>
                    <Progress value={m.f1} max={1} aria-label={`${code} F1`} />
                    <span className="mono">{m.f1.toFixed(2)}</span>
                  </div>
                ))}
              </div>
            </div>
            {evalReport.generation_qa?.cases && (
              <div className="sub-panel">
                <h4>Generation QA cases (honest per-language results)</h4>
                <div className="table-list compact-list">
                  {evalReport.generation_qa.cases.map((c: any) => (
                    <div key={c.id} className="qa-row">
                      <span className={`qa-status ${c.passed ? 'text-green' : 'text-amber'}`} aria-label={c.passed ? 'pass' : 'fail'}>
                        <Icon name={c.passed ? 'checkCircle' : 'xCircle'} />
                      </span>
                      <code>{c.id}</code>
                      <span dir="auto" className="qa-output">
                        {c.output || '(empty)'}
                      </span>
                    </div>
                  ))}
                </div>
                <p className="small muted">{evalReport.generation_qa.limitation}</p>
              </div>
            )}
          </div>
        </GlassCard>
      )}

      <div className="two-col">
        <GlassCard
          icon="book"
          title="1. Knowledge update without retraining"
          subtitle="Updates verified semantic memory immediately and proves retrieval on your test query (before → after)."
        >
          <div className="form-grid">
            <Input
              size="sm"
              dir="auto"
              icon={<Icon name="edit" />}
              placeholder="Title (e.g. Project Falcon specification)"
              aria-label="Knowledge title"
              value={kTitle}
              onValueChange={setKTitle}
            />
            <GlassTextarea
              dir="auto"
              rows={4}
              aria-label="Verified knowledge text"
              placeholder="Verified fact or document excerpt…"
              value={kText}
              onChange={(e) => setKText(e.target.value)}
            />
            <Input
              size="sm"
              dir="auto"
              icon={<Icon name="search" />}
              placeholder="Verification query (optional, e.g. What is Project Falcon's range?)"
              aria-label="Verification query"
              value={kQuery}
              onValueChange={setKQuery}
            />
            <SwitchField
              checked={kVerified}
              onCheckedChange={setKVerified}
              icon="shield"
              label="I verify this content as accurate (approved for retrieval & datasets)"
            />
            <div className="row-actions">
              <Button
                size="sm"
                variant="filled"
                icon={<Icon name="check" />}
                loading={busy === 'knowledge'}
                disabled={(busy !== null && busy !== 'knowledge') || kTitle.trim().length < 1 || kText.trim().length < 10}
                onClick={submitKnowledge}
              >
                Update knowledge & verify retrieval
              </Button>
            </div>
          </div>
          {kResult && (
            <NoticeCard tone="info" inset className="small top-gap">
              <div>
                <strong>Rank-1 retrieval after update:</strong>{' '}
                {kResult.new_knowledge_retrieved_at_rank1 === null
                  ? 'no test query provided'
                  : kResult.new_knowledge_retrieved_at_rank1
                    ? 'PASS (new knowledge ranked #1)'
                    : 'NOT #1 — check verification status or lexical overlap'}
              </div>
              {kResult.top_results_after?.map((r: any, i: number) => (
                <div key={i} dir="auto" className="small mono-ish">
                  [{i + 1}] {r.content} (score {r.score})
                </div>
              ))}
            </NoticeCard>
          )}
          <div className="divider" />
          <h4 className="sub-heading">
            <Icon name="upload" />
            Upload local document (.txt .md .pdf .html .csv .json)
          </h4>
          <FileField
            inputRef={fileRef}
            accept={DOC_ACCEPT}
            fileName={docFileName}
            label="Choose a local document to ingest"
            disabled={busy !== null}
            onFile={(f) => {
              if (!f) return;
              setDocFileName(f.name);
              void uploadDoc(f);
            }}
          />
          <div className="table-list compact-list">
            {docs.map((d) => (
              <div key={d.id} className="row-between wrap qa-row">
                <div className="doc-info">
                  <div className="doc-title">
                    <Icon name="file" />
                    <strong dir="auto">{d.title}</strong>{' '}
                    <StatusBadge tone={d.verified ? 'green' : 'amber'} icon={d.verified ? 'check' : 'alert'}>
                      {d.verified ? 'verified' : 'pending verification'}
                    </StatusBadge>
                  </div>
                  <div className="small muted">
                    {d.chunk_count} chunks · {d.language ?? 'und'}
                  </div>
                </div>
                <div className="row-actions">
                  {!d.verified && (
                    <Button
                      size="sm"
                      icon={<Icon name="check" />}
                      tint="var(--accent-strong)"
                      disabled={busy !== null}
                      onClick={() =>
                        run('verify', async () => {
                          await apiSend(`/learning/documents/${d.id}/verify`, 'POST', { verified: true });
                          await refreshAll();
                          onChanged();
                        })
                      }
                    >
                      Verify
                    </Button>
                  )}
                  <Button
                    size="sm"
                    destructive
                    icon={<Icon name="trash" />}
                    disabled={busy !== null}
                    onClick={() =>
                      run('deldoc', async () => {
                        await apiSend(`/learning/documents/${d.id}`, 'DELETE');
                        await refreshAll();
                        onChanged();
                      })
                    }
                  >
                    Delete
                  </Button>
                </div>
              </div>
            ))}
          </div>
        </GlassCard>

        <div className="stack-col">
          <GlassCard
            icon="database"
            title="2. Versioned dataset builder"
            subtitle="Content-addressed (SHA-256), deduplicated, PII-redacted, deterministic train/val split + DPO pairs."
            actions={
              <Button
                size="sm"
                icon={<Icon name="plus" />}
                loading={busy === 'dataset'}
                disabled={busy !== null && busy !== 'dataset'}
                onClick={buildDataset}
              >
                Build dataset from approved data
              </Button>
            }
          >
            <div className="table-list compact-list">
              {datasets.length === 0 && (
                <p className="muted small empty-inline">
                  <Icon name="info" />
                  No datasets yet. Approve a chat turn, add a correction, or verify a document first.
                </p>
              )}
              {datasets.map((d) => (
                <div key={d.id} className="dataset-row">
                  <div className="row-between">
                    <code dir="ltr">{d.version}</code>
                    <span className="small muted mono" dir="ltr">
                      {d.train_count} train / {d.val_count} val
                    </span>
                  </div>
                  <div className="small muted break-anywhere" dir="ltr">
                    sources: {JSON.stringify(d.summary.sources)} · langs: {JSON.stringify(d.summary.languages)}
                    {d.summary.pii && Object.keys(d.summary.pii).length > 0 && (
                      <> · PII redacted: {JSON.stringify(d.summary.pii)}</>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </GlassCard>

          <GlassCard
            icon="cpu"
            title="3. Train XIONA-native Transformer"
            subtitle="Real PyTorch training with holdout validation & promotion gate"
          >
            <div className="form-grid">
              <div className="inline-form wrap">
                <GlisseSelect
                  size="sm"
                  value={mode}
                  onValueChange={(v) => setMode(v as any)}
                  aria-label="Training mode"
                  items={[
                    { value: 'from_scratch', label: 'From random init (XIONA_FROM_SCRATCH)' },
                    { value: 'lora', label: 'LoRA fine-tune (XIONA_FINE_TUNED)' },
                    { value: 'full_finetune', label: 'Full fine-tune (XIONA_FINE_TUNED)' },
                  ]}
                />
                <GlisseSelect
                  size="sm"
                  value={selectedDataset}
                  onValueChange={setSelectedDataset}
                  aria-label="Dataset version"
                  items={[
                    { value: '', label: 'Latest approved data (auto-build)' },
                    ...datasets.map((d) => ({ value: d.version, label: d.version })),
                  ]}
                />
              </div>
              {mode !== 'from_scratch' && (
                <GlisseSelect
                  size="sm"
                  value={baseModel}
                  onValueChange={setBaseModel}
                  aria-label="Base XIONA checkpoint"
                  items={[
                    { value: '', label: 'Select base XIONA checkpoint…' },
                    ...nativeModels.map((m) => ({ value: m.id, label: m.name })),
                  ]}
                />
              )}
              <div className="train-params">
                <StepperField
                  label="steps"
                  value={steps}
                  min={10}
                  max={5000}
                  step={10}
                  onValueChange={(v) => setSteps(Math.round(v))}
                />
                {mode === 'from_scratch' && (
                  <StepperField
                    label="Vocabulary size"
                    value={vocabSize}
                    min={512}
                    max={32000}
                    step={256}
                    onValueChange={(v) => setVocabSize(Math.round(v))}
                  />
                )}
                {mode === 'lora' && (
                  <>
                    <StepperField
                      label="LoRA rank"
                      value={loraRank}
                      min={1}
                      max={128}
                      step={1}
                      onValueChange={(v) => setLoraRank(Math.round(v))}
                    />
                    <StepperField
                      label="LoRA alpha"
                      value={loraAlpha}
                      min={1}
                      max={512}
                      step={1}
                      onValueChange={(v) => setLoraAlpha(Math.round(v))}
                    />
                  </>
                )}
                <StepperField
                  label="Learning rate (lr)"
                  value={lr}
                  min={0.00001}
                  max={0.1}
                  step={0.0001}
                  onValueChange={setLr}
                  format={(v) => (v < 0.001 ? v.toPrecision(2) : v.toFixed(4))}
                />
              </div>
              <div className="row-actions">
                <Button
                  size="sm"
                  variant="filled"
                  icon={<Icon name="sparkles" />}
                  loading={busy === 'train'}
                  disabled={busy !== null || jobRunning || (mode !== 'from_scratch' && !baseModel)}
                  onClick={startTraining}
                >
                  Start real training
                </Button>
                {activeJob && jobRunning && (
                  <Button
                    size="sm"
                    destructive
                    icon={<Icon name="stop" />}
                    onClick={() => apiSend(`/learning/jobs/${activeJob.job_id}/cancel`, 'POST', {})}
                  >
                    Cancel job
                  </Button>
                )}
              </div>
            </div>

            {activeJob && (
              <div className="job-box">
                <div className="row-between wrap">
                  <strong>
                    Job <code dir="ltr">{activeJob.job_id}</code>
                  </strong>
                  <StatusBadge
                    tone={activeJob.status === 'completed' ? 'green' : activeJob.status === 'failed' ? 'amber' : 'blue'}
                    icon={activeJob.status === 'completed' ? 'checkCircle' : jobRunning ? 'activity' : 'alert'}
                  >
                    {activeJob.status}
                  </StatusBadge>
                </div>
                <div className="small muted">dataset: {activeJob.dataset_version}</div>
                {jobRunning && (
                  <div className="job-progress">
                    <Progress aria-label="Training progress" />
                    <span className="small muted mono" dir="ltr">
                      step {lastStep} / {steps}
                    </span>
                  </div>
                )}
                {!!activeJob.progress?.length && (
                  <div className="table-card slim">
                    <table className="data-table small-table">
                      <thead>
                        <tr>
                          <th>step</th>
                          <th>train loss</th>
                          <th>val loss</th>
                          <th>val PPL</th>
                          <th>tok/s</th>
                        </tr>
                      </thead>
                      <tbody>
                        {activeJob.progress.slice(-6).map((p) => (
                          <tr key={p.step} dir="ltr">
                            <td>{p.step}</td>
                            <td>{p.train_loss.toFixed(4)}</td>
                            <td>{p.val_loss.toFixed(4)}</td>
                            <td>{p.val_perplexity.toFixed(2)}</td>
                            <td>{p.tokens_per_second}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                {activeJob.error && <div className="text-amber small">{activeJob.error}</div>}
                {activeJob.result?.promotion_gate && (
                  <NoticeCard
                    tone={activeJob.result.promotion_gate.passed ? 'success' : 'warn'}
                    inset
                    className="small"
                  >
                    <div>
                      <strong>Promotion gate:</strong>{' '}
                      {activeJob.result.promotion_gate.auto_promoted
                        ? 'PASSED — registered in Models'
                        : activeJob.result.promotion_gate.passed
                          ? 'PASSED — checkpoint saved (auto-promote off)'
                          : 'NOT PROMOTED'}
                      {activeJob.result.promotion_gate.val_is_holdout === false &&
                        ' · train-only diagnostic (no holdout)'}
                    </div>
                    {activeJob.result.promotion_gate.reason && (
                      <div className="small muted">{activeJob.result.promotion_gate.reason}</div>
                    )}
                    <div dir="ltr" className="small mono">
                      val loss {activeJob.result.promotion_gate.val_loss_before?.toFixed?.(4)} →{' '}
                      {activeJob.result.promotion_gate.val_loss_after?.toFixed?.(4)} · PPL improvement{' '}
                      {activeJob.result.perplexity_improvement_pct}%
                    </div>
                    {activeJob.result.registered_model_id && (
                      <code className="small" dir="ltr">
                        {activeJob.result.registered_model_id}
                      </code>
                    )}
                  </NoticeCard>
                )}
              </div>
            )}
          </GlassCard>
        </div>
      </div>
    </div>
  );
}
