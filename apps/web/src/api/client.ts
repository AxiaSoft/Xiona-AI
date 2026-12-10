import type { ChatTurnResult, StreamMeta } from '../types';

const BASE = '/api/v1';

export class ApiError extends Error {
  status: number;
  code?: string;
  constructor(message: string, status: number, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

function authHeaders(): Record<string, string> {
  const token = sessionStorage.getItem('xiona_token');
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function parseError(resp: Response): Promise<never> {
  let detail = `${resp.status} ${resp.statusText}`;
  let code: string | undefined;
  try {
    const body = await resp.json();
    if (typeof body.detail === 'string') detail = body.detail;
    else if (body.detail) detail = JSON.stringify(body.detail);
    code = body.code;
  } catch {
    /* non-JSON error body */
  }
  if (resp.status === 401) {
    const token = window.prompt('XIONA API token required (XIONA_API_TOKEN):');
    if (token) sessionStorage.setItem('xiona_token', token);
  }
  throw new ApiError(detail, resp.status, code);
}

export async function apiGet<T>(path: string): Promise<T> {
  const resp = await fetch(`${BASE}${path}`, { headers: { ...authHeaders() } });
  if (!resp.ok) return parseError(resp);
  return resp.json() as Promise<T>;
}

export async function apiSend<T>(
  path: string,
  method: 'POST' | 'PATCH' | 'DELETE',
  body?: unknown,
): Promise<T> {
  const isForm = body instanceof FormData;
  const resp = await fetch(`${BASE}${path}`, {
    method,
    headers: {
      ...authHeaders(),
      ...(isForm || body === undefined ? {} : { 'Content-Type': 'application/json' }),
    },
    body: body === undefined ? undefined : isForm ? (body as FormData) : JSON.stringify(body),
  });
  if (!resp.ok) return parseError(resp);
  if (resp.status === 204) return undefined as T;
  return resp.json() as Promise<T>;
}

export interface ChatStreamPayload {
  message: string;
  session_id: string | null;
  request_id: string;
  language: string;
  use_memory: boolean;
  memory_top_k: number;
  approved_for_learning: boolean;
  params: { max_tokens: number; temperature: number; top_p: number; top_k: number; repeat_penalty: number };
}

export interface StreamHandlers {
  onMeta: (meta: StreamMeta) => void;
  onDelta: (text: string) => void;
  onDone: (data: { message_id: string; user_message_id: string; session_id: string; finish_reason: string; usage: ChatTurnResult['usage'] }) => void;
  onError: (err: Error) => void;
  onCancelled?: () => void;
}

export async function streamChat(payload: ChatStreamPayload, handlers: StreamHandlers, signal: AbortSignal): Promise<void> {
  let resp: Response;
  try {
    resp = await fetch(`${BASE}/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeaders() },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err: any) {
    if (err?.name === 'AbortError') {
      handlers.onCancelled?.();
      return;
    }
    handlers.onError(err);
    return;
  }
  if (!resp.ok || !resp.body) {
    try {
      await parseError(resp);
    } catch (err: any) {
      handlers.onError(err);
    }
    return;
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let currentEvent = 'message';

  const dispatch = (dataStr: string) => {
    let data: any;
    try {
      data = JSON.parse(dataStr);
    } catch {
      return;
    }
    if (currentEvent === 'meta') handlers.onMeta(data as StreamMeta);
    else if (currentEvent === 'delta') handlers.onDelta(data.text ?? '');
    else if (currentEvent === 'done') handlers.onDone(data);
    else if (currentEvent === 'error') handlers.onError(new ApiError(data.error ?? 'Stream error', 500, data.type));
  };

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      // Normalize CRLF just in case a proxy rewrites line endings.
      buffer = buffer.replace(/\r\n/g, '\n');
      let sep: number;
      while ((sep = buffer.indexOf('\n\n')) !== -1) {
        const rawBlock = buffer.slice(0, sep);
        buffer = buffer.slice(sep + 2);
        const dataLines: string[] = [];
        for (const line of rawBlock.split('\n')) {
          if (line.startsWith('event:')) currentEvent = line.slice(6).trim();
          else if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart());
        }
        if (dataLines.length) dispatch(dataLines.join('\n'));
        currentEvent = 'message';
      }
    }
  } catch (err: any) {
    if (err?.name === 'AbortError') handlers.onCancelled?.();
    else handlers.onError(err);
  }
}

export async function cancelChat(requestId: string, sessionId: string | null): Promise<void> {
  try {
    await apiSend('/chat/cancel', 'POST', { request_id: requestId, session_id: sessionId });
  } catch {
    /* best-effort cancellation */
  }
}
