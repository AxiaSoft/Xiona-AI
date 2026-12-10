import { useCallback, useEffect, useState } from 'react';
import { Button } from 'glisse';
import { apiGet, apiSend } from '../api/client';
import { translator } from '../i18n';
import { Icon } from '../icons';
import type { ModelDescriptor, SystemStatus } from '../types';
import { ErrorBanner, ProvenanceBadge, StatCard } from './common';
import { GlassCard, NoticeCard, NumericStepperField, PanelHeader, StatusBadge } from './glisse';

interface Props {
  uiLang?: string;
  onChanged: () => void;
  status: SystemStatus | null;
}

const MODEL_FAMILIES = [
  { id: 'xio', name: 'Xio', version: 'v1.0 target · unreleased', task: 'General · text', taskFa: 'عمومی · متن', ready: true },
  { id: 'xode', name: 'Xode', version: 'v1.0 target · unreleased', task: 'Code generation', taskFa: 'تولید کد', ready: true },
  { id: 'hoto', name: 'Hoto', version: 'v1.0 target · unreleased', task: 'Image generation', taskFa: 'تولید تصویر', ready: false },
  { id: 'dio', name: 'Dio', version: 'v1.0 target · unreleased', task: 'Video generation', taskFa: 'تولید ویدیو', ready: false },
] as const;

export default function ModelsPanel({ uiLang = 'en', onChanged, status }: Props) {
  const t = translator(uiLang);
  const [models, setModels] = useState<ModelDescriptor[]>([]);
  const [loadingList, setLoadingList] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);
  const [ctxOverride, setCtxOverride] = useState<string>('');

  const load = useCallback(async () => {
    setLoadingList(true);
    try {
      const res = await apiGet<{ models: ModelDescriptor[] }>('/models');
      setModels(
        res.models.filter((model) =>
          MODEL_FAMILIES.some(({ id }) => {
            const modelId = model.id.toLowerCase();
            return modelId === id || modelId.startsWith(`${id}-`);
          }),
        ),
      );
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoadingList(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const doLoad = async (m: ModelDescriptor) => {
    setBusyId(m.id);
    setError(null);
    setInfo(null);
    try {
      const nCtx = ctxOverride ? Number(ctxOverride) : null;
      const res = await apiSend<any>(`/models/load/${encodeURIComponent(m.id)}`, 'POST', { n_ctx: nCtx });
      setInfo(`Loaded ${res.model_id} in ${res.load_seconds ?? 0}s (n_ctx=${res.n_ctx ?? 'native'})`);
      await load();
      onChanged();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusyId(null);
    }
  };

  const doUnload = async () => {
    setBusyId('unload');
    setError(null);
    try {
      await apiSend('/models/unload', 'POST', {});
      await load();
      onChanged();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusyId(null);
    }
  };

  const doExportOnnx = async (m: ModelDescriptor) => {
    setBusyId(m.id);
    setError(null);
    try {
      const res = await apiSend<any>('/models/export-onnx', 'POST', { model_id: m.id, quantize_int8: true });
      setInfo(
        `ONNX exported (max |diff| vs PyTorch = ${res.numerical_max_abs_diff_vs_torch}); INT8 size ${(res.int8.quantized_bytes / 1048576).toFixed(2)} MB (${res.int8.compression_ratio}× smaller)`,
      );
      await load();
      onChanged();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusyId(null);
    }
  };

  const active = models.find((m) => m.loaded);
  const installedCount = models.filter((m) => m.installed).length;

  return (
    <div className="panel-stack">
      <PanelHeader
        icon="layers"
        title={uiLang.startsWith('fa') ? 'خانواده‌مدل‌های زیونا' : 'XIONA Model Families'}
        description={
          uiLang.startsWith('fa')
            ? 'فقط checkpointهای تأییدشدهٔ Xio، Xode، Hoto و Dio قابل بارگذاری‌اند؛ نسخهٔ v1.0 هنوز منتشر نشده و دانلود مدل بیرونی غیرفعال است.'
            : 'Only verified Xio, Xode, Hoto, and Dio checkpoints can load. v1.0 is a target, not a released version; external model downloads are disabled.'
        }
        actions={
          <>
            <NumericStepperField
              label="Context window override (tokens)"
              value={ctxOverride}
              onValueChange={(next) => setCtxOverride(next.replace(/[^0-9]/g, ''))}
              min={512}
              max={status?.profile.spec.n_ctx ?? 8192}
              step={128}
              fallback={status?.profile.effective_n_ctx ?? 2048}
              placeholder={String(status?.profile.effective_n_ctx ?? 2048)}
            />
            <Button
              size="sm"
              icon={<Icon name="refresh" />}
              loading={loadingList}
              onClick={load}
            >
              {t('common.refresh')}
            </Button>
          </>
        }
      />

      <ErrorBanner message={error} onClose={() => setError(null)} closeLabel={t('common.dismiss')} />
      {info && (
        <NoticeCard tone="success" className="small" >
          <span dir="auto">{info}</span>
        </NoticeCard>
      )}

      <GlassCard
        className="family-panel"
        title={uiLang.startsWith('fa') ? 'مدل‌های اختصاصی' : 'Independent model families'}
        subtitle={uiLang.startsWith('fa') ? 'همه از مقداردهی تصادفی؛ هیچ checkpoint بیرونی استفاده نمی‌شود.' : 'From random initialization only · no external checkpoints.'}
        icon="sparkles"
      >
        <div className="family-grid">
          {MODEL_FAMILIES.map((family) => (
            <article key={family.id} className={`family-card ${family.ready ? 'family-ready' : 'family-planned'}`}>
              <div className="family-card-top">
                <strong>{family.name}</strong>
                <span className="family-version">{uiLang.startsWith('fa') ? 'هدف نسخهٔ v1.0 · منتشرنشده' : family.version}</span>
                <span className={`family-status ${family.ready ? 'is-ready' : 'is-planned'}`}>
                  {uiLang.startsWith('fa')
                    ? family.ready ? 'خط آموزش پایلوت موجود است' : 'در حال توسعه'
                    : family.ready ? 'Pilot training path available' : 'In development'}
                </span>
              </div>
              <div className="family-task" dir={uiLang.startsWith('fa') ? 'rtl' : undefined}>
                {uiLang.startsWith('fa') ? family.taskFa : family.task}
              </div>
              <p className="family-note">
                {uiLang.startsWith('fa')
                  ? family.ready
                    ? 'مسیر آموزش پایلوت وجود دارد، اما هنوز checkpoint آموزش‌دیده یا نسخهٔ منتشرشده‌ای نداریم.'
                    : 'معماری و خط آموزش اختصاصی هنوز آماده نیست.'
                  : family.ready
                    ? 'Pilot training path only; no trained checkpoint or released version exists yet.'
                    : 'Dedicated architecture and training pipeline are not ready yet.'}
              </p>
            </article>
          ))}
        </div>
      </GlassCard>

      <div className="stat-grid three">
        <StatCard
          icon="cpu"
          label="Active model"
          value={active ? active.name : 'None loaded'}
          sub={active ? `backend=${active.backend} · ctx=${status?.models.load_info?.n_ctx ?? ''}` : 'Load a model or let chat auto-load'}
        />
        <StatCard
          icon="gauge"
          label="Safe model RAM budget"
          value={`${Math.round(status?.profile.model_ram_budget_mb ?? 0)} MB`}
          sub={`${Math.round(status?.hardware.memory.available_mb ?? 0)} MB currently available · 192 MB reserve`}
        />
        <StatCard
          icon="shield"
          label="Provenance policy"
          value="Strict"
          sub={`EXTERNAL_PRETRAINED ≠ XIONA_FROM_SCRATCH · ${installedCount}/${models.length || '…'} installed`}
          tone="green"
        />
      </div>

      {active && (
        <GlassCard className="active-model-card" icon="activity">
          <div className="active-model-row">
            <div className="active-model-info">
              <div className="active-model-title">
                <ProvenanceBadge provenance={active.provenance} />
                <strong>{active.name}</strong>
              </div>
              <div className="muted small">{active.disclaimer}</div>
            </div>
            <Button
              size="sm"
              destructive
              icon={<Icon name="eject" />}
              loading={busyId === 'unload'}
              disabled={busyId !== null && busyId !== 'unload'}
              onClick={doUnload}
            >
              Unload & free RAM
            </Button>
          </div>
        </GlassCard>
      )}

      <GlassCard
        className="table-card models-table-wrap"
        title={uiLang.startsWith('fa') ? 'checkpointهای محلی خانواده‌ها' : 'Local family checkpoints'}
        subtitle={
          uiLang.startsWith('fa')
            ? 'دانلود مدل شخص ثالث غیرفعال است؛ فقط checkpointهای Xio، Xode، Hoto و Dio نمایش داده می‌شوند.'
            : 'Third-party downloads are off. Only Xio, Xode, Hoto, and Dio checkpoints are shown.'
        }
        icon="database"
      >
        <table className="data-table models-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Provenance</th>
              <th>Format / Quant</th>
              <th>Est. RAM</th>
              <th>Status</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {models.length === 0 && (
              <tr>
                <td colSpan={6} className="empty-family-models">
                  {uiLang.startsWith('fa')
                    ? 'هنوز checkpoint آموزش‌دیده‌ای برای این خانواده‌ها وجود ندارد.'
                    : 'No trained checkpoints for these families yet.'}
                </td>
              </tr>
            )}
            {models.map((m) => (
              <tr key={m.id} className={m.loaded ? 'row-active' : ''}>
                <td data-label="Model" className="model-cell-main">
                  <div className="model-name-line">
                    <span className="model-row-icon" aria-hidden="true">
                      <Icon name={m.backend === 'torch_xiona' ? 'sparkles' : 'package'} />
                    </span>
                    <div>
                      <div className="strong">{m.name}</div>
                      <div className="mono small muted break-anywhere" dir="ltr">
                        {m.id}
                      </div>
                    </div>
                  </div>
                  <div className="small muted" title={m.disclaimer}>
                    {m.publisher} · {m.license}
                    {m.dataset_version ? ` · ${m.dataset_version}` : ''}
                  </div>
                </td>
                <td data-label="Provenance">
                  <ProvenanceBadge provenance={m.provenance} />
                </td>
                <td dir="ltr" data-label="Format / Quant">
                  <div className="cell-stack">
                    <div>{m.format}</div>
                    <div className="small muted">{m.quantization ?? '—'}</div>
                  </div>
                </td>
                <td dir="ltr" data-label="Est. RAM">
                  <div className="cell-stack">
                    <div className="mono">{Math.round(m.estimated_ram_mb)} MB</div>
                    {m.installed && !m.fits_current_budget && !m.loaded && (
                      <div className="small text-amber over-budget">
                        <Icon name="alert" />
                        exceeds current budget
                      </div>
                    )}
                  </div>
                </td>
                <td data-label="Status">
                  {m.loaded ? (
                    <StatusBadge tone="green" icon="checkCircle">
                      loaded
                    </StatusBadge>
                  ) : m.installed ? (
                    <StatusBadge tone="blue" icon="check">
                      installed
                    </StatusBadge>
                  ) : (
                    <StatusBadge tone="muted" icon="lock">
                      {uiLang.startsWith('fa') ? 'نصب نشده' : 'not installed'}
                    </StatusBadge>
                  )}
                </td>
                <td data-label="Actions" className="model-cell-actions">
                  <div className="row-actions">
                    {m.installed ? (
                      <Button
                        size="sm"
                        icon={<Icon name="cpu" />}
                        loading={busyId === m.id}
                        disabled={(busyId !== null && busyId !== m.id) || m.loaded || (!m.fits_current_budget && !!active)}
                        title={!m.fits_current_budget ? 'Unloading active model may free enough RAM; otherwise blocked by RAM gate.' : ''}
                        onClick={() => doLoad(m)}
                      >
                        {busyId === m.id ? 'Loading…' : 'Load'}
                      </Button>
                    ) : (
                      <StatusBadge tone="muted" icon="lock">
                        {uiLang.startsWith('fa') ? 'دانلود غیرفعال' : 'Downloads off'}
                      </StatusBadge>
                    )}
                    {m.backend === 'torch_xiona' && m.installed && (
                      <Button
                        size="sm"
                        icon={<Icon name="package" />}
                        loading={busyId === m.id}
                        disabled={busyId !== null && busyId !== m.id}
                        onClick={() => doExportOnnx(m)}
                      >
                        Export ONNX + INT8
                      </Button>
                    )}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </GlassCard>

    </div>
  );
}
