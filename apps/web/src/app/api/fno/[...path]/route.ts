import { NextRequest, NextResponse } from 'next/server';
import { handleVercelFnoRequest } from '@/lib/fno-vercel-engine';

function getConfiguredBackendUrl(): string | null {
  const raw = (process.env.FNO_API_URL || process.env.NEXT_PUBLIC_FNO_API_URL || '').trim();
  if (!raw) return null;
  if (process.env.VERCEL && /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?/i.test(raw)) {
    return null;
  }
  return raw.replace(/\/$/, '');
}

async function dispatch(request: NextRequest, paramsPromise: Promise<{ path: string[] }>) {
  const { path } = await paramsPromise;
  const subPath = '/' + (path || []).join('/');
  const upstreamBase = getConfiguredBackendUrl();

  const rawBody = request.method === 'POST' ? await request.text() : undefined;

  if (upstreamBase) {
    try {
      const targetUrl = `${upstreamBase}${subPath}${request.nextUrl.search}`;
      const upstreamRes = await fetch(targetUrl, {
        method: request.method,
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
        },
        body: rawBody,
        cache: 'no-store',
        signal: AbortSignal.timeout(18000),
      });
      const text = await upstreamRes.text();
      return new NextResponse(text, {
        status: upstreamRes.status,
        headers: {
          'Content-Type': upstreamRes.headers.get('content-type') || 'application/json',
          'X-Fno-Bridge': 'UPSTREAM_FASTAPI',
        },
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Upstream Python service unreachable';
      return NextResponse.json(
        {
          error: `Upstream Python F&O backend (${upstreamBase}) unreachable: ${message}`,
        },
        { status: 502 }
      );
    }
  }

  let parsedBody: Record<string, unknown> | undefined;
  if (rawBody) {
    try {
      parsedBody = JSON.parse(rawBody) as Record<string, unknown>;
    } catch {
      return NextResponse.json({ error: 'Invalid JSON request body' }, { status: 400 });
    }
  }

  const result = await handleVercelFnoRequest(subPath, request.nextUrl.searchParams, request.method, parsedBody);
  return NextResponse.json(result.body, {
    status: result.status,
    headers: {
      'Cache-Control': 'no-store',
      'X-Fno-Bridge': 'VERCEL_LIVE_FALLBACK',
    },
  });
}

export async function GET(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  return dispatch(request, context.params);
}

export async function POST(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  return dispatch(request, context.params);
}
