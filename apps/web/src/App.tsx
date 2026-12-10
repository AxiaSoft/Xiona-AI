import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Button,
  Glass,
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuAction,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  SidebarSeparator,
  SidebarTrigger,
  useSidebar,
} from 'glisse';
import { apiGet, apiSend } from './api/client';
import ChatPanel from './components/ChatPanel';
import LearningPanel from './components/LearningPanel';
import MemoryPanel from './components/MemoryPanel';
import ModelsPanel from './components/ModelsPanel';
import SystemPanel from './components/SystemPanel';
import { BrandMark, ErrorBanner, RamBar } from './components/common';
import { ConfirmDialog, GlisseSelect, LiquidTabBar } from './components/glisse';
import { UI_LANGUAGES, isRtlCode, translator } from './i18n';
import { Icon, type IconName } from './icons';
import type { SessionItem, SystemStatus } from './types';

type Tab = 'chat' | 'memory' | 'models' | 'learning' | 'system';

const NAV_ICONS: Record<Tab, IconName> = {
  chat: 'chat',
  memory: 'brain',
  models: 'layers',
  learning: 'learning',
  system: 'system',
};

const TABS = Object.keys(NAV_ICONS) as Tab[];

export default function App() {
  return (
    <SidebarProvider className="app-shell" breakpoint={960} defaultOpen>
      <AppWorkspace />
    </SidebarProvider>
  );
}

function AppWorkspace() {
  const { isMobile: sidebarIsMobile, openMobile: sidebarOpenMobile, setOpenMobile } = useSidebar();
  const [uiLang, setUiLang] = useState<string>(() => localStorage.getItem('xiona_ui_lang') || 'en');
  const [theme, setTheme] = useState<string>(() => {
    const saved = localStorage.getItem('xiona_theme');
    if (saved === 'light' || saved === 'dark') return saved;
    return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
  });
  const [tab, setTab] = useState<Tab>('chat');
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [sessions, setSessions] = useState<SessionItem[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<SessionItem | null>(null);
  const [deleting, setDeleting] = useState(false);
  const t = useMemo(() => translator(uiLang), [uiLang]);
  const rtl = isRtlCode(uiLang);

  useEffect(() => {
    document.documentElement.lang = uiLang;
    document.documentElement.dir = rtl ? 'rtl' : 'ltr';
    document.documentElement.dataset.theme = theme;
    document
      .getElementById('meta-theme-color')
      ?.setAttribute('content', theme === 'light' ? '#faf6ec' : '#14110a');
    localStorage.setItem('xiona_ui_lang', uiLang);
    localStorage.setItem('xiona_theme', theme);
  }, [uiLang, rtl, theme]);

  const selectTab = useCallback((next: Tab) => {
    setTab(next);
    setOpenMobile(false);
  }, [setOpenMobile]);

  const refreshStatus = useCallback(async () => {
    try {
      const st = await apiGet<SystemStatus>('/system/status');
      setStatus(st);
      setBootError(null);
    } catch (e: any) {
      setBootError(e.message);
    }
  }, []);

  const refreshSessions = useCallback(async () => {
    try {
      const res = await apiGet<{ sessions: SessionItem[] }>('/sessions?limit=40');
      setSessions(res.sessions);
    } catch {
      /* surfaced by refreshStatus */
    }
  }, []);

  const refreshAll = useCallback(() => {
    void refreshStatus();
    void refreshSessions();
  }, [refreshStatus, refreshSessions]);

  useEffect(() => {
    refreshAll();
    const timer = window.setInterval(refreshStatus, 8000);
    return () => window.clearInterval(timer);
  }, [refreshAll, refreshStatus]);

  const confirmDeleteSession = async () => {
    if (!deleteTarget) return;
    const sid = deleteTarget.id;
    setDeleting(true);
    try {
      await apiSend(`/sessions/${sid}`, 'DELETE');
      if (sessionId === sid) setSessionId(null);
      setDeleteTarget(null);
      refreshAll();
    } catch (e: any) {
      setBootError(e.message);
    } finally {
      setDeleting(false);
    }
  };

  const profileShort =
    status?.profile.spec.name === 'low_end'
      ? 'Profile A'
      : status?.profile.spec.name === 'standard'
        ? 'Profile B'
        : 'Profile C';

  const toggleTheme = () => setTheme(theme === 'dark' ? 'light' : 'dark');
  const hasModel = Boolean(status?.models.active_model_id);
  const activeModelLabel = status?.models.active_model_id ?? 'no model loaded';

  const tabItems = useMemo(
    () =>
      TABS.map((key) => ({
        value: key,
        label: t(`navShort.${key}`),
        icon: <Icon name={NAV_ICONS[key]} />,
      })),
    [t],
  );

  return (
    <>
      {/* Static same-origin golden light field: refracted by Glisse without per-token re-measurement. */}
      <div className="ambient-backdrop" data-glisse-backdrop="" aria-hidden="true" />

      <Glass variant="regular" className="mobile-topbar" role="banner">
          <SidebarTrigger
            icon={<Icon name={sidebarIsMobile && sidebarOpenMobile ? 'close' : 'menu'} />}
            className="nav-toggle"
            data-testid="nav-toggle"
            aria-label={t('common.menu')}
          />
          <div className="topbar-brand">
            <BrandMark size={30} />
            <span className="topbar-word" dir="ltr">
              xiona
            </span>
            <span className="topbar-sep" aria-hidden="true" />
            <span className="topbar-section">{t(`navShort.${tab}`)}</span>
          </div>
          <div className="topbar-actions">
            <span
              className={`topbar-model ${hasModel ? 'has-model' : ''}`}
              title={activeModelLabel}
            >
              <span className={`dot ${hasModel ? 'dot-green' : 'dot-grey'}`} />
              <span className="topbar-model-name" dir="ltr">
                {status?.models.active_model_id
                  ? status.models.active_model_id.split('-').slice(0, 2).join(' ')
                  : 'no model'}
              </span>
            </span>
            <Button
              size="lg"
              icon={<Icon name={theme === 'dark' ? 'sun' : 'moon'} />}
              className="theme-toggle"
              data-testid="theme-toggle"
              aria-label={t('common.theme')}
              title={t('common.theme')}
              onClick={toggleTheme}
            />
          </div>
        </Glass>

        <Sidebar
          className="sidebar"
          side="start"
          collapsible="offcanvas"
          value={tab}
          onValueChange={(value) => setTab(value as Tab)}
          aria-label={t('common.menu')}
        >
          <SidebarHeader className="sidebar-header">
            <div className="brand">
              <div className="brand-mark">
                <BrandMark size={38} alt="" />
              </div>
              <div className="brand-copy">
                <div className="brand-name" dir="ltr">
                  <span className="brand-word">xiona</span>
                  <span className="brand-ai">AI</span>
                </div>
                <div className="brand-sub">v{status?.version ?? '0.1.0'} · independent</div>
              </div>
              <Button
                size="md"
                icon={<Icon name="close" />}
                className="drawer-close"
                data-testid="nav-close"
                aria-label={t('common.close')}
                title={t('common.close')}
                onClick={() => setOpenMobile(false)}
              />
            </div>
          </SidebarHeader>

          <SidebarContent className="sidebar-content">
            <SidebarGroup className="primary-nav-group">
              <SidebarGroupLabel className="sr-only">Primary navigation</SidebarGroupLabel>
              <SidebarGroupContent>
                <SidebarMenu className="nav-list" aria-label="Primary">
                  {TABS.map((key) => (
                    <SidebarMenuItem key={key}>
                      <SidebarMenuButton
                        value={key}
                        isActive={tab === key}
                        className="nav-item"
                        onClick={() => selectTab(key)}
                      >
                        <span className="nav-icon"><Icon name={NAV_ICONS[key]} /></span>
                        <span className="nav-label">{t(`nav.${key}`)}</span>
                      </SidebarMenuButton>
                    </SidebarMenuItem>
                  ))}
                </SidebarMenu>
              </SidebarGroupContent>
            </SidebarGroup>

            {tab === 'chat' && <SidebarSeparator className="sidebar-separator" />}
            {tab === 'chat' && (
              <SidebarGroup className="sessions-block">
                <SidebarGroupLabel className="sessions-head">
                  <span className="section-caption">{t('common.sessions')}</span>
                  <span className="session-total mono">{sessions.length}</span>
                </SidebarGroupLabel>
                <SidebarGroupContent className="sessions-content">
                  <Button
                    size="sm"
                    icon={<Icon name="plus" />}
                    className="new-session-btn btn-block"
                    onClick={() => {
                      setSessionId(null);
                      setTab('chat');
                      setOpenMobile(false);
                    }}
                  >
                    {t('chat.new')}
                  </Button>
                  <SidebarMenu className="session-list" aria-label={t('common.sessions')}>
                    {sessions.length === 0 && (
                      <SidebarMenuItem>
                        <div className="session-empty">
                          <Icon name="chat" />
                          <span>{t('chat.emptyTitle')}</span>
                        </div>
                      </SidebarMenuItem>
                    )}
                    {sessions.map((s) => (
                      <SidebarMenuItem key={s.id} className="session-item">
                        <SidebarMenuButton
                          className="session-select"
                          isActive={s.id === sessionId}
                          title={s.title}
                          onClick={() => {
                            setSessionId(s.id);
                            setOpenMobile(false);
                          }}
                        >
                          <Icon name="chat" />
                          <span className="session-title" dir="auto">
                            {s.title || 'Untitled'}
                          </span>
                        </SidebarMenuButton>
                        <SidebarMenuBadge className="session-count mono">
                          {s.message_count}
                        </SidebarMenuBadge>
                        <SidebarMenuAction
                          showOnHover
                          className="session-del"
                          onClick={() => setDeleteTarget(s)}
                          title={t('common.delete')}
                          aria-label={`${t('common.delete')}: ${s.title || s.id}`}
                        >
                          <Icon name="trash" />
                        </SidebarMenuAction>
                      </SidebarMenuItem>
                    ))}
                  </SidebarMenu>
                </SidebarGroupContent>
              </SidebarGroup>
            )}
          </SidebarContent>

          <SidebarFooter className="sidebar-footer">
              {status && (
                <>
                  <div className="profile-pill" title={status.profile.reasons.join('\n')}>
                    <Icon name="gauge" />
                    <span>{profileShort}</span>
                    <span className={`dot ${status.profile.degraded ? 'dot-amber' : 'dot-green'}`} />
                    <span className="muted mono" dir="ltr">
                      {status.hardware.cpu.simd_level}
                    </span>
                  </div>
                  <RamBar
                    usedMb={status.hardware.memory.used_mb}
                    totalMb={status.hardware.memory.total_mb}
                    label="RAM"
                  />
                  <div className="active-model-mini" title={activeModelLabel}>
                    <span className={`dot ${hasModel ? 'dot-green' : 'dot-grey'}`} />
                    <span className="truncate" dir="ltr">
                      {activeModelLabel}
                    </span>
                  </div>
                </>
              )}
              <div className="footer-controls">
                <GlisseSelect
                  size="sm"
                  className="lang-select"
                  value={uiLang}
                  onValueChange={setUiLang}
                  aria-label="UI language"
                  items={UI_LANGUAGES.map((l) => ({ value: l.code, label: l.native }))}
                />
                <Button
                  size="md"
                  icon={<Icon name={theme === 'dark' ? 'sun' : 'moon'} />}
                  className="theme-toggle"
                  onClick={toggleTheme}
                  aria-label={t('common.theme')}
                  title={t('common.theme')}
                />
              </div>
              <div className="privacy-note">
                <Icon name="lock" />
                <span>{t('common.offlineLocal')}</span>
              </div>
          </SidebarFooter>
        </Sidebar>

        <SidebarInset className="main-area" id="main-content">
          <ErrorBanner
            message={bootError}
            onClose={() => setBootError(null)}
            closeLabel={t('common.dismiss')}
          />
          {tab === 'chat' && (
            <ChatPanel
              uiLang={uiLang}
              status={status}
              sessionId={sessionId}
              onSessionChange={(sid) => {
                setSessionId(sid);
                setOpenMobile(false);
                void refreshSessions();
              }}
              onOpenModels={() => selectTab('models')}
              onDataChanged={refreshAll}
            />
          )}
          {tab === 'memory' && <MemoryPanel uiLang={uiLang} onChanged={refreshAll} />}
          {tab === 'models' && <ModelsPanel uiLang={uiLang} status={status} onChanged={refreshAll} />}
          {tab === 'learning' && <LearningPanel uiLang={uiLang} onChanged={refreshAll} />}
          {tab === 'system' && <SystemPanel uiLang={uiLang} status={status} onChanged={refreshAll} />}
        </SidebarInset>

        <div className="mobile-tabbar" aria-label="Sections">
          <LiquidTabBar
            items={tabItems}
            value={tab}
            onValueChange={(v) => selectTab(v as Tab)}
            rtl={rtl}
            ariaLabel="Sections"
          />
        </div>

      <ConfirmDialog
        open={deleteTarget !== null}
        onOpenChange={(open) => !open && !deleting && setDeleteTarget(null)}
        title={t('common.deleteSessionTitle')}
        description={
          <span className="confirm-desc-stack">
            <span>{t('common.deleteSessionBody')}</span>
            {deleteTarget?.title && (
              <span className="confirm-subject" dir="auto">
                {deleteTarget.title}
              </span>
            )}
          </span>
        }
        confirmLabel={t('common.delete')}
        cancelLabel={t('common.cancel')}
        busy={deleting}
        onConfirm={confirmDeleteSession}
      />
    </>
  );
}
