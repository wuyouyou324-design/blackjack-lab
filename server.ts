import { execFile, spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';
import { promisify } from 'node:util';
import express, { type Request, type Response } from 'express';

const execFileAsync = promisify(execFile);

const PORT = 3000;
const FASTAPI_HOST = '127.0.0.1';
const FASTAPI_PORT = Number(process.env.FASTAPI_PORT ?? '8765');
const FASTAPI_BASE = `http://${FASTAPI_HOST}:${FASTAPI_PORT}`;

async function hasPythonUvicorn(pythonBin: string): Promise<boolean> {
  try {
    await execFileAsync(pythonBin, ['-c', 'import fastapi, uvicorn, pydantic, websockets']);
    return true;
  } catch {
    return false;
  }
}

async function ensurePythonBackendEnv(backendDir: string): Promise<string> {
  const venvPython = path.join(backendDir, '.venv', 'bin', 'python');
  const reqFile = path.join(backendDir, 'requirements.txt');

  if (fs.existsSync(venvPython)) {
    if (await hasPythonUvicorn(venvPython)) {
      return venvPython;
    }
    try {
      await execFileAsync(venvPython, ['-m', 'pip', 'install', '--quiet', '-r', reqFile]);
      if (await hasPythonUvicorn(venvPython)) {
        return venvPython;
      }
    } catch {
      // Fall through to system python or fresh bootstrap
    }
  }

  if (await hasPythonUvicorn('python3')) {
    return 'python3';
  }

  console.log('Bootstrapping Python FastAPI virtual environment...');
  const venvDir = path.join(backendDir, '.venv');
  await execFileAsync('python3', ['-m', 'venv', '--without-pip', venvDir]);

  const getPipRes = await fetch('https://bootstrap.pypa.io/get-pip.py');
  if (!getPipRes.ok) {
    throw new Error('Failed to download get-pip.py for backend bootstrap.');
  }
  const getPipScript = await getPipRes.text();
  const tmpPip = path.join(backendDir, '.get-pip.py');
  fs.writeFileSync(tmpPip, getPipScript, 'utf8');
  try {
    await execFileAsync(venvPython, [tmpPip, '--quiet']);
  } finally {
    if (fs.existsSync(tmpPip)) {
      fs.unlinkSync(tmpPip);
    }
  }

  await execFileAsync(venvPython, ['-m', 'pip', 'install', '--quiet', '-r', reqFile]);
  return venvPython;
}

async function waitForBackend(timeoutMs = 90000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${FASTAPI_BASE}/api/health`);
      if (res.ok) {
        return;
      }
    } catch {
      // FastAPI still booting
    }
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  throw new Error('FastAPI backend failed to respond on /api/health within timeout.');
}

async function startFastApiBackend(): Promise<ChildProcess> {
  const backendDir = path.resolve(process.cwd(), 'backend');
  const pythonBin = await ensurePythonBackendEnv(backendDir);

  const child = spawn(
    pythonBin,
    [
      '-m',
      'uvicorn',
      'app.main:app',
      '--host',
      FASTAPI_HOST,
      '--port',
      String(FASTAPI_PORT),
      '--log-level',
      'warning',
    ],
    {
      cwd: backendDir,
      stdio: 'inherit',
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
    },
  );

  child.on('exit', (code, signal) => {
    if (code !== null && code !== 0) {
      console.error(`FastAPI backend exited with code ${code}`);
    } else if (signal) {
      console.log(`FastAPI backend stopped by signal ${signal}`);
    }
  });

  await waitForBackend();
  return child;
}

async function proxyToFastApi(
  req: Request,
  res: Response,
  getBackendReady: () => Promise<ChildProcess>,
): Promise<void> {
  try {
    await getBackendReady();
  } catch (err) {
    console.error('FastAPI backend startup failed:', err);
    res.status(503).json({ detail: 'Blackjack backend service failed to initialize.' });
    return;
  }

  if (!req.originalUrl.startsWith('/api/') || /[\r\n\0]/.test(req.originalUrl)) {
    res.status(400).json({ detail: 'Invalid API request path.' });
    return;
  }

  const targetUrl = `${FASTAPI_BASE}${req.originalUrl}`;
  const headers = new Headers();

  const authHeader = req.header('authorization');
  if (authHeader && !/[\r\n\0]/.test(authHeader)) {
    headers.set('authorization', authHeader);
  }
  const contentType = req.header('content-type');
  if (contentType && !/[\r\n\0]/.test(contentType)) {
    headers.set('content-type', contentType);
  }
  headers.set('accept', 'application/json');

  const hasBody = !['GET', 'HEAD'].includes(req.method.toUpperCase());
  const body = hasBody && req.body !== undefined ? JSON.stringify(req.body) : undefined;

  try {
    const upstream = await fetch(targetUrl, {
      method: req.method,
      headers,
      body,
      signal: AbortSignal.timeout(120_000),
    });

    res.status(upstream.status);
    const upstreamType = upstream.headers.get('content-type');
    if (upstreamType) {
      res.setHeader('Content-Type', upstreamType);
    }
    const text = await upstream.text();
    res.send(text);
  } catch (err) {
    console.error('Error proxying request to FastAPI:', err);
    const isTimeout =
      err instanceof Error && (err.name === 'TimeoutError' || err.name === 'AbortError');
    res.status(isTimeout ? 504 : 502).json({
      detail: isTimeout
        ? 'Blackjack backend request timed out.'
        : 'Blackjack backend service is unavailable.',
    });
  }
}

async function proxyWebSocketUpgrade(
  req: http.IncomingMessage,
  socket: net.Socket,
  head: Buffer,
  getBackendReady: () => Promise<ChildProcess>,
): Promise<void> {
  try {
    await getBackendReady();
  } catch {
    socket.write('HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n\r\n');
    socket.destroy();
    return;
  }

  const reqUrl = req.url ?? '/';
  if (!reqUrl.startsWith('/api/') || /[\r\n\0\s]/.test(reqUrl)) {
    socket.write('HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n');
    socket.destroy();
    return;
  }

  const upstream = net.connect(FASTAPI_PORT, FASTAPI_HOST, () => {
    const method = req.method && /^[A-Z]+$/.test(req.method) ? req.method : 'GET';
    const httpVersion = req.httpVersion === '1.0' ? '1.0' : '1.1';
    let rawRequest = `${method} ${reqUrl} HTTP/${httpVersion}\r\n`;
    rawRequest += `Host: ${FASTAPI_HOST}:${FASTAPI_PORT}\r\n`;
    for (let i = 0; i < req.rawHeaders.length; i += 2) {
      const name = req.rawHeaders[i];
      const value = req.rawHeaders[i + 1];
      if (
        !name ||
        value === undefined ||
        name.toLowerCase() === 'host' ||
        /[\r\n\0:]/.test(name) ||
        /[\r\n\0]/.test(value)
      ) {
        continue;
      }
      rawRequest += `${name}: ${value}\r\n`;
    }
    rawRequest += '\r\n';
    upstream.write(rawRequest);
    if (head && head.length > 0) {
      upstream.write(head);
    }
    socket.pipe(upstream);
    upstream.pipe(socket);
  });

  const cleanup = (): void => {
    if (!socket.destroyed) socket.destroy();
    if (!upstream.destroyed) upstream.destroy();
  };

  upstream.on('error', cleanup);
  socket.on('error', cleanup);
  upstream.on('close', cleanup);
  socket.on('close', cleanup);
}

async function bootstrap(): Promise<void> {
  let fastApiProc: ChildProcess | null = null;
  let backendPromise: Promise<ChildProcess> | null = null;

  const getBackendReady = (): Promise<ChildProcess> => {
    if (!backendPromise) {
      backendPromise = startFastApiBackend()
        .then((proc) => {
          fastApiProc = proc;
          proc.on('exit', () => {
            backendPromise = null;
            fastApiProc = null;
          });
          return proc;
        })
        .catch((err) => {
          backendPromise = null;
          throw err;
        });
      backendPromise.catch((err) => {
        console.error('Background FastAPI boot error:', err);
      });
    }
    return backendPromise;
  };

  void getBackendReady().catch(() => {});

  const shutdown = (): void => {
    if (fastApiProc && !fastApiProc.killed) {
      fastApiProc.kill('SIGTERM');
    }
    process.exit(0);
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);

  const app = express();
  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    next();
  });
  app.use(express.json({ limit: '1mb' }));
  app.use(
    (
      err: { status?: number; type?: string } | null,
      _req: Request,
      res: Response,
      next: express.NextFunction,
    ) => {
      if (err instanceof SyntaxError && (err.status === 400 || err.type === 'entity.parse.failed')) {
        res.status(400).json({ detail: 'Invalid JSON body.' });
        return;
      }
      next(err);
    },
  );

  app.use('/api', (req, res) => {
    void proxyToFastApi(req, res, getBackendReady);
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.use((_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const httpServer = http.createServer(app);
  httpServer.on('upgrade', (req, socket, head) => {
    if (req.url && req.url.startsWith('/api/')) {
      void proxyWebSocketUpgrade(req, socket as net.Socket, head, getBackendReady);
    }
  });

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`Blackjack Lab server listening on http://localhost:${PORT}`);
  });
}

void bootstrap();
