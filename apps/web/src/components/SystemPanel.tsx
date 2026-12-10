import { useCallback, useEffect, useState } from 'react';
import { Button, Input, Spinner } from 'glisse';
import { apiGet, apiSend } from '../api/client';
import { translator } from '../i18n';
import { Icon, type IconName } from '../icons';
import type { CapabilityStatus, HealthReport, SystemStatus } from '../types';
import { ErrorBanner, StatCard } from './common';
import { FileField, GlassCard, GlassTextarea, GlisseSelect, NoticeCard, PanelHeader, SliderField, StatusBadge, SwitchField } from './glisse';

interface Props {
  uiLang?: string;
  status: SystemStatus | null;
  onChanged: () => void;
}

function capabilityIcon(name: string): IconName {
  const n = name.toLowerCase();
  if (/stt|whisper|transcrib|asr/.test(n)) return 'mic';
  if (/tts|piper|voice|speech/.test(n)) return 'volume';
  if (/vision|vlm|mmproj/.test(n)) return 'eye';
  if (/image|diffus|inpaint|img2img/.test(n)) return 'image';
  if (/translat|nllb/.test(n)) return 'translate';
  if (/memor|embed|faiss|vector/.test(n)) return 'brain';
  if (/train|lora|finetun|learn/.test(n)) return 'learning';
  if (/onnx|quant|export/.test(n)) return 'package';
  if (/lang|detect|multiling/.test(n)) return 'globe';
  if (/gpu|cuda|metal|vulkan/.test(n)) return 'gauge';
  if (/chat|llm|gguf|generat/.test(n)) return 'chat';
  return 'cpu';
}

const IMAGE_ACCEPT = 'image/png,image/jpeg,image/webp';
const TARGET_LANGS = ['en', 'fa', 'ar', 'de', 'fr', 'es', 'zh', 'ja', 'ko', 'ru', 'tr', 'hi'];

export default function SystemPanel({ uiLang = 'en', status, onChanged }: Props) {
  const t = translator(uiLang);
  const [caps, setCaps] = useState<CapabilityStatus[]>([]);
  const [health, setHealth] = useState<HealthReport[]>([]);
  const [audit, setAudit] = useState<any[]>([]);
  const [styles, setStyles] = useState<Record<string, any>>({});
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);

  const [probeText, setProbeText] = useState('لطفاً توضیح بده که حافظه بلندمدت چگونه کار می‌کند.');
  const [detection, setDetection] = useState<any>(null);
  const [targetLang, setTargetLang] = useState('en');
  const [translation, setTranslation] = useState<string | null>(null);

  const [imgPrompt, setImgPrompt] = useState('A quiet library inside a glass greenhouse at sunrise');
  const [imgStyle, setImgStyle] = useState('photorealistic');
  const [imgSize, setImgSize] = useState(256);
  const [lowEndOverride, setLowEndOverride] = useState(false);
  const [initImageFile, setInitImageFile] = useState<File | null>(null);
  const [maskImageFile, setMaskImageFile] = useState<File | null>(null);
  const [strength, setStrength] = useState(0.75);
  const [imageUrl, setImageUrl] = useState<string | null>(null);

  const [ttsText, setTtsText] = useState('Hello, I am XIONA running entirely on your device.');
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [sttResult, setSttResult] = useState<string | null>(null);
  const [sttFile, setSttFile] = useState<File | null>(null);
  const [visionResult, setVisionResult] = useState<string | null>(null);
  const [visionFile, setVisionFile] = useState<File | null>(null);

  const load = useCallback(async () => {
    setRefreshing(true);
    try {
      const [c, h, a, s] = await Promise.all([
        apiGet<{ capabilities: CapabilityStatus[] }>('/system/capabilities'),
        apiGet<{ reports: HealthReport[] }>('/system/health'),
        apiGet<{ entries: any[] }>('/system/audit?limit=12'),
        apiGet<{ styles: Record<string, any> }>('/multimodal/styles'),
      ]);
      setCaps(c.capabilities);
      setHealth(h.reports);
      setAudit(a.entries);
      setStyles(s.styles);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load, status?.models.active_model_id]);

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

  const setProfile = (p: string) =>
    run('profile', async () => {
      await apiSend('/system/profile', 'POST', { profile: p });
      onChanged();
      await load();
    });

  const hw = status?.hardware;
  const prof = status?.profile;
  const activeCaps = caps.filter((c) => c.available).length;

  return (
    <div className="panel-stack">
      <PanelHeader
        icon="system"
        title="Hardware Optimization, Capabilities & Multimodal"
        description="Grey capabilities are genuinely unavailable on this machine until their local weights/runtimes are installed — XIONA never simulates them."
        actions={
          <Button size="sm" icon={<Icon name="refresh" />} loading={refreshing} onClick={load}>
            {t('common.refresh')}
          </Button>
        }
      />

      <ErrorBanner message={error} onClose={() => setError(null)} closeLabel={t('common.dismiss')} />
      {notice && <NoticeCard tone="success">{notice}</NoticeCard>}

      <GlassCard
        icon="gauge"
        title="Adaptive Hardware Profile"
        subtitle={hw?.cpu.brand}
        actions={
          <div className="profile-select-row">
            <span className="field-caption">Profile override</span>
            <GlisseSelect
              size="sm"
              value={prof?.auto_selected ? 'auto' : prof?.spec.name}
              onValueChange={setProfile}
              disabled={busy === 'profile'}
              aria-label="Hardware profile override"
              items={[
                { value: 'auto', label: 'Auto (recommended)' },
                { value: 'low_end', label: 'Profile A — Low-End' },
                { value: 'standard', label: 'Profile B — Standard' },
                { value: 'high_performance', label: 'Profile C — High Performance' },
              ]}
            />
          </div>
        }
      >
        <div className="stat-grid four">
          <StatCard
            inset
            icon="sliders"
            label="Execution profile"
            value={prof?.spec.name ?? '…'}
            sub={`ctx=${prof?.effective_n_ctx} · ${prof?.effective_threads} thread(s) · pressure=${prof?.pressure_level}`}
            tone={prof?.degraded ? 'amber' : 'green'}
          />
          <StatCard
            inset
            icon="cpu"
            label="CPU / SIMD"
            value={hw?.cpu.simd_level ?? '…'}
            sub={`${hw?.cpu.physical_cores}P / ${hw?.cpu.logical_cores}L cores · effective ${hw?.cpu.effective_cores}`}
          />
          <StatCard
            inset
            icon="database"
            label="Memory"
            value={`${Math.round(hw?.memory.available_mb ?? 0)} MB free`}
            sub={`of ${Math.round(hw?.memory.total_mb ?? 0)} MB · process RSS ${Math.round(hw?.process_rss_mb ?? 0)} MB`}
          />
          <StatCard
            inset
            icon="activity"
            label="GPU acceleration"
            value={hw?.gpus.length ? hw.gpus[0].backend : 'CPU only'}
            sub={hw?.gpus.length ? hw.gpus[0].name : 'No supported GPU detected'}
          />
        </div>
        {!!prof?.reasons.length && (
          <ul className="reason-list">
            {prof.reasons.map((r, i) => (
              <li key={i}>
                <Icon name="info" />
                <span>{r}</span>
              </li>
            ))}
          </ul>
        )}
      </GlassCard>

      <GlassCard
        icon="shield"
        title={`Honest Capability Matrix (${activeCaps}/${caps.length || '…'} active)`}
        subtitle="Availability reflects real local runtimes & weights on this device"
      >
        <div className="cap-grid">
          {caps.map((c) => (
            <div key={c.name} className={`cap-item ${c.available ? 'on' : 'off'}`}>
              <div className="cap-top">
                <span className="cap-icon" aria-hidden="true">
                  <Icon name={capabilityIcon(c.name)} />
                </span>
                <code className="small">{c.name}</code>
                <span
                  className={`cap-state ${c.available ? 'text-green' : 'muted'}`}
                  aria-label={c.available ? 'available' : 'unavailable'}
                >
                  <Icon name={c.available ? 'checkCircle' : 'xCircle'} />
                </span>
              </div>
              <div className="small cap-detail">{c.detail}</div>
              {c.install_hint && !c.available && (
                <div className="small muted mono cap-hint" dir="ltr">
                  {c.install_hint}
                </div>
              )}
            </div>
          ))}
        </div>
      </GlassCard>

      <div className="two-col">
        <GlassCard
          icon="translate"
          title="Multilingual detection & translation status"
          subtitle="Offline script/statistical detection · neural translation disabled until a XIONA-owned model exists"
        >
          <div className="form-grid">
            <GlassTextarea
              dir="auto"
              rows={3}
              aria-label="Language detection sample"
              value={probeText}
              onChange={(e) => setProbeText(e.target.value)}
            />
            <div className="row-actions wrap">
              <Button
                size="sm"
                icon={<Icon name="globe" />}
                loading={busy === 'detect'}
                disabled={busy !== null && busy !== 'detect'}
                onClick={() =>
                  run('detect', async () => {
                    const d = await apiSend<any>('/system/detect-language', 'POST', { text: probeText });
                    setDetection(d);
                    setTranslation(null);
                  })
                }
              >
                Detect language
              </Button>
              <GlisseSelect
                size="sm"
                value={targetLang}
                onValueChange={setTargetLang}
                aria-label="Target language"
                items={TARGET_LANGS.map((l) => ({ value: l, label: `→ ${l}` }))}
              />
              <Button
                size="sm"
                icon={<Icon name="translate" />}
                disabled
                title="Unavailable: XIONA-owned translation weights have not been trained"
              >
                Translation unavailable
              </Button>
            </div>
          </div>
          {detection && (
            <NoticeCard tone="info" inset className="small top-gap">
              <span dir="ltr" className="mono-ish">
                <strong>{detection.language}</strong> · script={detection.script} · RTL={String(detection.rtl)} ·
                confidence={detection.confidence} · method={detection.method}
                {detection.short_text && ' · (short text: conservative confidence)'}
              </span>
            </NoticeCard>
          )}
          {translation && (
            <NoticeCard tone="success" inset className="top-gap">
              <span dir="auto">{translation}</span>
            </NoticeCard>
          )}
        </GlassCard>

        <GlassCard
          icon="image"
          title="Image Generation Engine (independent)"
          subtitle="Text-to-image, img2img & mask inpainting with local diffusion weights"
        >
          <div className="form-grid">
            <GlassTextarea
              rows={2}
              dir="auto"
              aria-label="Image prompt"
              value={imgPrompt}
              onChange={(e) => setImgPrompt(e.target.value)}
            />
            <div className="inline-form wrap">
              <GlisseSelect
                size="sm"
                value={imgStyle}
                onValueChange={setImgStyle}
                aria-label="Image style"
                items={(Object.keys(styles).length ? Object.keys(styles) : [imgStyle]).map((s) => ({ value: s, label: s }))}
              />
              <GlisseSelect
                size="sm"
                value={String(imgSize)}
                onValueChange={(v) => setImgSize(Number(v))}
                aria-label="Image resolution"
                items={[256, 512, 768, 1024].map((s) => ({ value: String(s), label: `${s}×${s}` }))}
              />
            </div>
            {!prof?.spec.allow_local_image_gen && (
              <SwitchField
                checked={lowEndOverride}
                onCheckedChange={setLowEndOverride}
                icon="gauge"
                label="Profile A ≤256px override"
              />
            )}
            <FileField
              accept={IMAGE_ACCEPT}
              fileName={initImageFile?.name}
              hint="Optional base image (img2img / editing)"
              label="Choose base image"
              icon="image"
              disabled={busy !== null}
              onFile={(f) => {
                setInitImageFile(f);
                if (!f) setMaskImageFile(null);
              }}
            />
            {initImageFile && (
              <div className="img-edit-sub form-grid">
                <FileField
                  accept={IMAGE_ACCEPT}
                  fileName={maskImageFile?.name}
                  hint="Optional inpaint mask (white = repaint)"
                  label="Choose inpaint mask"
                  icon="edit"
                  disabled={busy !== null}
                  onFile={setMaskImageFile}
                />
                <SliderField
                  label="strength"
                  icon="sliders"
                  value={strength}
                  min={0.1}
                  max={1}
                  step={0.05}
                  onValueChange={setStrength}
                  format={(v) => v.toFixed(2)}
                />
              </div>
            )}
            <div className="row-actions">
              <Button
                size="sm"
                variant="filled"
                icon={<Icon name={maskImageFile ? 'edit' : initImageFile ? 'image' : 'sparkles'} />}
                loading={busy === 'image'}
                disabled={busy !== null && busy !== 'image'}
                onClick={() =>
                  run('image', async () => {
                    let initPath: string | null = null;
                    let maskPath: string | null = null;
                    if (initImageFile) {
                      const fd = new FormData();
                      fd.append('file', initImageFile);
                      initPath = (await apiSend<{ path: string }>('/multimodal/upload-image', 'POST', fd)).path;
                    }
                    if (maskImageFile) {
                      const fd = new FormData();
                      fd.append('file', maskImageFile);
                      maskPath = (await apiSend<{ path: string }>('/multimodal/upload-image', 'POST', fd)).path;
                    }
                    const r = await apiSend<any>('/multimodal/image', 'POST', {
                      prompt: imgPrompt,
                      style: imgStyle,
                      width: imgSize,
                      height: imgSize,
                      steps: 4,
                      guidance_scale: 0.0,
                      init_image_path: initPath,
                      mask_image_path: maskPath,
                      strength,
                      allow_low_end_override: lowEndOverride,
                    });
                    setImageUrl(r.url);
                    setNotice(`Mode: ${r.mode ?? (maskPath ? 'inpaint' : initPath ? 'img2img' : 'text2img')}`);
                  })
                }
              >
                {busy === 'image'
                  ? 'Generating on CPU…'
                  : maskImageFile
                    ? 'Inpaint image'
                    : initImageFile
                      ? 'Run img2img'
                      : 'Generate image'}
              </Button>
            </div>
          </div>
          {imageUrl && <img className="generated-img" src={imageUrl} alt="Generated locally" />}
        </GlassCard>
      </div>

      <div className="two-col">
        <GlassCard
          icon="mic"
          title="Speech Recognition (Whisper local)"
          subtitle="Transcribes audio on-device when Whisper weights are installed"
          actions={busy === 'stt' ? <Spinner size="sm" aria-label="Transcribing" /> : undefined}
        >
          <FileField
            accept="audio/*"
            fileName={sttFile?.name}
            label="Choose an audio file to transcribe"
            icon="mic"
            disabled={busy !== null}
            onFile={(f) => {
              setSttFile(f);
              if (!f) return;
              void run('stt', async () => {
                const fd = new FormData();
                fd.append('file', f);
                const r = await apiSend<any>('/multimodal/transcribe', 'POST', fd);
                setSttResult(`${r.text} (${r.language}, ${r.backend}, ${r.seconds}s)`);
              });
            }}
          />
          {sttResult && (
            <NoticeCard tone="success" inset className="top-gap">
              <span dir="auto">{sttResult}</span>
            </NoticeCard>
          )}
        </GlassCard>

        <GlassCard
          icon="volume"
          title="Voice Generation (Piper local)"
          subtitle="Local neural text-to-speech to WAV"
        >
          <div className="form-grid">
            <Input
              size="sm"
              dir="auto"
              icon={<Icon name="volume" />}
              aria-label="Text to synthesize"
              value={ttsText}
              onValueChange={setTtsText}
            />
            <div className="row-actions">
              <Button
                size="sm"
                icon={<Icon name="volume" />}
                loading={busy === 'tts'}
                disabled={(busy !== null && busy !== 'tts') || !ttsText.trim()}
                onClick={() =>
                  run('tts', async () => {
                    const r = await apiSend<any>('/multimodal/tts', 'POST', { text: ttsText });
                    setAudioUrl(r.url);
                    setNotice(
                      `Synthesized ${r.audio_duration_seconds}s audio in ${r.synthesis_seconds}s (RTF=${r.realtime_factor})`,
                    );
                  })
                }
              >
                Synthesize WAV
              </Button>
            </div>
          </div>
          {audioUrl && <audio className="top-gap audio-player" controls src={audioUrl} />}
        </GlassCard>
      </div>

      <div className="two-col">
        <GlassCard
          icon="eye"
          title="Vision Understanding (VLM mmproj)"
          subtitle="Concise image description with a local multimodal projector"
          actions={busy === 'vision' ? <Spinner size="sm" aria-label="Analyzing image" /> : undefined}
        >
          <FileField
            accept="image/*"
            fileName={visionFile?.name}
            label="Choose an image to describe"
            icon="eye"
            disabled={busy !== null}
            onFile={(f) => {
              setVisionFile(f);
              if (!f) return;
              void run('vision', async () => {
                const fd = new FormData();
                fd.append('file', f);
                fd.append('question', 'Describe this image concisely.');
                const r = await apiSend<any>('/multimodal/vision', 'POST', fd);
                setVisionResult(r.text);
              });
            }}
          />
          {visionResult && (
            <NoticeCard tone="success" inset className="top-gap">
              <span dir="auto">{visionResult}</span>
            </NoticeCard>
          )}
        </GlassCard>

        <GlassCard
          icon="activity"
          title="Local audit log (append-only)"
          subtitle="Latest security & provenance events on this device"
        >
          <div className="table-list compact-list audit-list">
            {audit.map((a) => (
              <div key={a.id} className="small audit-row" dir="ltr">
                <Icon name="file" />
                <code>{a.action}</code>
                <span className="muted">{new Date(a.ts * 1000).toLocaleTimeString()}</span>
              </div>
            ))}
          </div>
          <div className="health-chips top-gap">
            {health.map((h) => (
              <StatusBadge
                key={h.component}
                tone={h.status === 'ok' ? 'green' : h.status === 'degraded' ? 'amber' : 'muted'}
                icon={h.status === 'ok' ? 'checkCircle' : 'alert'}
              >
                {h.component}
              </StatusBadge>
            ))}
          </div>
        </GlassCard>
      </div>
    </div>
  );
}
