import { defineConfig, type Plugin } from "vite"
import react from "@vitejs/plugin-react"
import fs from "node:fs"
import path from "node:path"
import os from "node:os"
import http from "node:http"
import { execFile } from "node:child_process"

function resolveRuntimeHome(): string {
  const envHome = process.env.AGENT_RUNTIME_HOME?.trim()
  if (envHome) return path.resolve(envHome)
  const localAppData =
    process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local")
  return path.join(localAppData, "agent-runtime")
}

function readDaemonTarget(runtimeHome: string): { host: string; port: number; token: string } | null {
  try {
    const controlPath = path.join(runtimeHome, "control.json")
    const tokenPath = path.join(runtimeHome, "tokens", "default.token")
    if (!fs.existsSync(controlPath) || !fs.existsSync(tokenPath)) return null
    const info = JSON.parse(fs.readFileSync(controlPath, "utf-8"))
    const token = fs.readFileSync(tokenPath, "utf-8").trim()
    return { host: info.host || "127.0.0.1", port: Number(info.port), token }
  } catch {
    return null
  }
}

function runAgentCtl(
  runtimeHome: string,
  args: string[],
  stdinText?: string,
): Promise<{ code: number; stdout: string; stderr: string }> {
  const repoRoot = path.resolve(__dirname, "..")
  const venvPy = path.join(repoRoot, ".venv", "Scripts", "python.exe")
  const pyExe = fs.existsSync(venvPy) ? venvPy : "python"
  return new Promise((resolve) => {
    const child = execFile(
      pyExe,
      ["-m", "agent_runtime.cli", "--runtime-home", runtimeHome, ...args],
      { cwd: repoRoot, env: { ...process.env, PYTHONUTF8: "1" } },
      (err, stdout, stderr) => {
        const exitCode =
          err && typeof (err as { code?: number }).code === "number"
            ? (err as { code: number }).code
            : err
              ? 1
              : 0
        resolve({ code: exitCode, stdout, stderr })
      },
    )
    if (stdinText !== undefined && child.stdin) {
      child.stdin.write(stdinText + "\n")
      child.stdin.end()
    }
  })
}

function pickFolderWindowsTopMost(): Promise<string | null> {
  return new Promise((resolve) => {
    const psScript = `
      Add-Type -AssemblyName System.Windows.Forms
      $top = New-Object System.Windows.Forms.Form
      $top.TopMost = $true
      $top.StartPosition = 'CenterScreen'
      $f = New-Object System.Windows.Forms.FolderBrowserDialog
      $f.Description = "Select Project Workspace Directory"
      $f.ShowNewFolderButton = $true
      if ($f.ShowDialog($top) -eq [System.Windows.Forms.DialogResult]::OK) {
        Write-Output $f.SelectedPath
      }
      $top.Dispose()
    `
    execFile(
      "powershell.exe",
      ["-NoProfile", "-STA", "-WindowStyle", "Hidden", "-Command", psScript],
      (err, stdout) => {
        if (err) return resolve(null)
        const picked = stdout.trim()
        resolve(picked || null)
      },
    )
  })
}

function daemonBridgePlugin(): Plugin {
  const runtimeHome = resolveRuntimeHome()
  const repoRoot = path.resolve(__dirname, "..")

  const mcpPath = path.join(runtimeHome, "mcp_servers.json")
  if (!fs.existsSync(mcpPath)) {
    void runAgentCtl(runtimeHome, ["mcp", "sync"])
  }

  return {
    name: "agent-runtime-daemon-bridge",
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const url = req.url || ""

        if (url.startsWith("/__ui/")) {
          res.setHeader("Content-Type", "application/json; charset=utf-8")

          const readJsonBody = (): Promise<Record<string, unknown>> =>
            new Promise((resolve) => {
              const chunks: Buffer[] = []
              req.on("data", (c) => chunks.push(Buffer.from(c)))
              req.on("end", () => {
                try {
                  resolve(JSON.parse(Buffer.concat(chunks).toString("utf-8") || "{}"))
                } catch {
                  resolve({})
                }
              })
            })

          if (url === "/__ui/info" && req.method === "GET") {
            const target = readDaemonTarget(runtimeHome)
            const authRes = await runAgentCtl(runtimeHome, ["auth", "status"])
            let authData: unknown = { state: "UNAUTHENTICATED" }
            try {
              authData = JSON.parse(authRes.stdout)
            } catch {
              // ignore
            }
            res.end(
              JSON.stringify({
                runtime_home: runtimeHome,
                repo_root: repoRoot,
                default_workspace: path.join(repoRoot, "workspace"),
                daemon_connected: target !== null,
                daemon_port: target?.port ?? null,
                device_auth: authData,
              }),
            )
            return
          }
          const userSettingsPath = path.join(repoRoot, "user_settings.json")

          if (url === "/__ui/user-settings" && req.method === "GET") {
            try {
              if (fs.existsSync(userSettingsPath)) {
                const raw = fs.readFileSync(userSettingsPath, "utf-8")
                res.end(raw || "{}")
              } else {
                res.end("{}")
              }
            } catch (e) {
              res.statusCode = 500
              res.end(JSON.stringify({ error: String(e) }))
            }
            return
          }

          if (url === "/__ui/user-settings" && req.method === "POST") {
            const body = await readJsonBody()
            try {
              let existing: Record<string, unknown> = {}
              if (fs.existsSync(userSettingsPath)) {
                try {
                  existing = JSON.parse(fs.readFileSync(userSettingsPath, "utf-8") || "{}")
                } catch {
                  existing = {}
                }
              }
              const merged = { ...existing, ...body, updated_at: new Date().toISOString() }
              fs.writeFileSync(userSettingsPath, JSON.stringify(merged, null, 2) + "\n", "utf-8")
              res.end(JSON.stringify({ ok: true, path: userSettingsPath }))
            } catch (e) {
              res.statusCode = 500
              res.end(JSON.stringify({ error: String(e) }))
            }
            return
          }
          if (url === "/__ui/pipeline/load-file" && req.method === "POST") {
            const body = await readJsonBody()
            const rawPath = String(body.file_path || "").trim()
            if (!rawPath) {
              res.statusCode = 400
              res.end(JSON.stringify({ error: "file_path is required" }))
              return
            }

            let resolved = path.resolve(rawPath)
            if (!fs.existsSync(resolved)) {
              const candidates = [
                path.join(repoRoot, "workspace", rawPath),
                path.join(repoRoot, rawPath),
                path.join(runtimeHome, rawPath),
                path.join(runtimeHome, "pipelines", rawPath),
              ]
              for (const cand of candidates) {
                if (fs.existsSync(cand)) {
                  resolved = cand
                  break
                }
              }
            }

            if (!fs.existsSync(resolved)) {
              res.statusCode = 404
              res.end(JSON.stringify({ error: `File not found: ${resolved}` }))
              return
            }

            try {
              const content = fs.readFileSync(resolved, "utf-8")
              const parsed = JSON.parse(content)
              res.end(JSON.stringify({ ok: true, spec: parsed, file_path: resolved }))
            } catch (e) {
              res.statusCode = 400
              res.end(JSON.stringify({ error: `Failed parsing JSON in ${resolved}: ${String(e)}` }))
            }
            return
          }

          if (url === "/__ui/bundle/import" && req.method === "POST") {
            const body = await readJsonBody()
            const bundlePath = String(body.bundle_path || "").trim()
            const out = await runAgentCtl(runtimeHome, ["pipeline", "import", bundlePath])
            if (out.code === 0) {
              try {
                res.end(out.stdout || "{}")
              } catch {
                res.end(JSON.stringify({ ok: true, stdout: out.stdout }))
              }
            } else {
              res.statusCode = 400
              res.end(JSON.stringify({ error: out.stderr || "Failed importing bundle" }))
            }
            return
          }

          if (url === "/__ui/pick-workspace" && req.method === "POST") {
            const folder = await pickFolderWindowsTopMost()
            res.end(JSON.stringify({ path: folder }))
            return
          }

          if (url === "/__ui/fs/dirs" && req.method === "POST") {
            const body = await readJsonBody()
            const currentDir = String(body.path || repoRoot).trim() || repoRoot
            const createSub = String(body.create_folder || "").trim()
            try {
              const resolved = path.resolve(currentDir)
              if (createSub) {
                const newDir = path.join(resolved, createSub.replace(/[<>:"/\\|?*]/g, "_"))
                fs.mkdirSync(newDir, { recursive: true })
              }
              const entries = fs.readdirSync(resolved, { withFileTypes: true })
              const dirs = entries
                .filter((e) => e.isDirectory() && !e.name.startsWith("."))
                .map((e) => ({ name: e.name, path: path.join(resolved, e.name) }))
                .sort((a, b) => a.name.localeCompare(b.name))
              res.end(
                JSON.stringify({
                  current: resolved,
                  parent: path.dirname(resolved) !== resolved ? path.dirname(resolved) : null,
                  dirs,
                }),
              )
            } catch (e) {
              res.statusCode = 400
              res.end(JSON.stringify({ error: String(e) }))
            }
            return
          }

          if (url === "/__ui/workspace/files" && req.method === "POST") {
            const body = await readJsonBody()
            const wsDir = String(body.workspace || path.join(repoRoot, "workspace")).trim()
            const targetFile = String(body.file || "").trim()
            try {
              const wsRoot = path.resolve(wsDir)
              if (!fs.existsSync(wsRoot)) {
                res.end(JSON.stringify({ files: [] }))
                return
              }
              if (targetFile) {
                const absTarget = path.resolve(wsRoot, targetFile)
                if (!absTarget.startsWith(wsRoot) || !fs.existsSync(absTarget)) {
                  res.statusCode = 404
                  res.end(JSON.stringify({ error: "File not found" }))
                  return
                }
                const currentContent = fs.readFileSync(absTarget, "utf-8")
                const bakPath = path.join(wsRoot, ".agent_memory", "backups", `${targetFile}.bak`)
                const backupContent = fs.existsSync(bakPath) ? fs.readFileSync(bakPath, "utf-8") : null
                res.end(
                  JSON.stringify({
                    file: targetFile,
                    content: currentContent.slice(0, 60000),
                    backup: backupContent ? backupContent.slice(0, 60000) : null,
                    has_backup: backupContent !== null,
                  }),
                )
                return
              }

              const ignored = new Set([".git", ".agent_memory", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"])
              const collected: Array<{ path: string; size_bytes: number; mtime: number; has_backup: boolean }> = []
              const walk = (dir: string) => {
                for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
                  if (ignored.has(entry.name) || entry.name.startsWith(".")) continue
                  const full = path.join(dir, entry.name)
                  if (entry.isDirectory()) {
                    walk(full)
                  } else if (entry.isFile()) {
                    const rel = path.relative(wsRoot, full).replace(/\\/g, "/")
                    const st = fs.statSync(full)
                    const bakPath = path.join(wsRoot, ".agent_memory", "backups", `${rel}.bak`)
                    collected.push({
                      path: rel,
                      size_bytes: st.size,
                      mtime: st.mtimeMs,
                      has_backup: fs.existsSync(bakPath),
                    })
                  }
                }
              }
              walk(wsRoot)
              collected.sort((a, b) => b.mtime - a.mtime)
              res.end(JSON.stringify({ files: collected.slice(0, 80) }))
            } catch (e) {
              res.statusCode = 400
              res.end(JSON.stringify({ error: String(e) }))
            }
            return
          }

          if (url === "/__ui/workspace/revert" && req.method === "POST") {
            const body = await readJsonBody()
            const wsDir = String(body.workspace || path.join(repoRoot, "workspace")).trim()
            const targetFile = String(body.file || "").trim()
            try {
              const wsRoot = path.resolve(wsDir)
              const absTarget = path.resolve(wsRoot, targetFile)
              const bakPath = path.resolve(wsRoot, ".agent_memory", "backups", `${targetFile}.bak`)
              if (!absTarget.startsWith(wsRoot) || !fs.existsSync(bakPath)) {
                res.statusCode = 404
                res.end(JSON.stringify({ error: "No backup snapshot found for this file" }))
                return
              }
              const restored = fs.readFileSync(bakPath, "utf-8")
              fs.writeFileSync(absTarget, restored, "utf-8")
              res.end(JSON.stringify({ ok: true, file: targetFile, bytes: restored.length }))
            } catch (e) {
              res.statusCode = 400
              res.end(JSON.stringify({ error: String(e) }))
            }
            return
          }

          if (url === "/__ui/daemon/start" && req.method === "POST") {
            const out = await runAgentCtl(runtimeHome, ["daemon", "start"])
            res.statusCode = out.code === 0 ? 200 : 500
            res.end(JSON.stringify({ ok: out.code === 0, stdout: out.stdout, stderr: out.stderr }))
            return
          }

          if (url === "/__ui/mcp/list" && req.method === "GET") {
            const out = await runAgentCtl(runtimeHome, ["mcp", "list"])
            res.statusCode = out.code === 0 ? 200 : 400
            res.end(out.stdout || "{}")
            return
          }

          if (url === "/__ui/mcp/sync" && req.method === "POST") {
            const out = await runAgentCtl(runtimeHome, ["mcp", "sync"])
            res.statusCode = out.code === 0 ? 200 : 400
            res.end(out.stdout || JSON.stringify({ error: out.stderr || "MCP sync failed" }))
            return
          }

          if (url === "/__ui/mcp/add" && req.method === "POST") {
            const body = await readJsonBody()
            const slug = String(body.slug || "").trim()
            const command = String(body.command || "").trim()
            const operations = String(body.operations || "read:read").trim()
            const workingDir = String(body.working_dir || "none").trim()
            const startupTimeout = Number(body.startup_timeout || 15)
            const discover = Boolean(body.discover)
            const rawEnvs = String(body.env || "")
              .split(/[\n,]+/)
              .map((s) => s.trim())
              .filter(Boolean)
            const rawArgs = Array.isArray(body.args)
              ? body.args.map(String)
              : String(body.args || "")
                  .split(/\s+/)
                  .filter(Boolean)

            const cliArgs = [
              "mcp",
              "add",
              slug,
              command,
              "--working-dir",
              workingDir,
              "--startup-timeout",
              String(startupTimeout),
              "--yes",
            ]
            if (discover) {
              cliArgs.push("--discover")
            } else {
              cliArgs.push("--operations", operations)
            }
            for (const envPair of rawEnvs) {
              cliArgs.push("--env", envPair)
            }
            if (rawArgs.length > 0) {
              cliArgs.push("--", ...rawArgs)
            }
            const out = await runAgentCtl(runtimeHome, cliArgs)
            res.statusCode = out.code === 0 ? 200 : 400
            res.end(JSON.stringify({ ok: out.code === 0, stdout: out.stdout, error: out.stderr }))
            return
          }

          if (url === "/__ui/mcp/probe" && req.method === "POST") {
            const body = await readJsonBody()
            const slug = String(body.slug || "").trim() || "probe"
            const command = String(body.command || "").trim()
            const workingDir = String(body.working_dir || "none").trim()
            const startupTimeout = Number(body.startup_timeout || 25)
            const rawEnvs = String(body.env || "")
              .split(/[\n,]+/)
              .map((s) => s.trim())
              .filter(Boolean)
            const rawArgs = Array.isArray(body.args)
              ? body.args.map(String)
              : String(body.args || "")
                  .split(/\s+/)
                  .filter(Boolean)

            const cliArgs = [
              "mcp",
              "probe",
              slug,
              command,
              "--working-dir",
              workingDir,
              "--startup-timeout",
              String(startupTimeout),
            ]
            for (const envPair of rawEnvs) {
              cliArgs.push("--env", envPair)
            }
            if (rawArgs.length > 0) {
              cliArgs.push("--", ...rawArgs)
            }
            const out = await runAgentCtl(runtimeHome, cliArgs)
            res.statusCode = out.code === 0 ? 200 : 400
            res.end(out.stdout || JSON.stringify({ error: out.stderr || "MCP probe failed" }))
            return
          }

          if (url === "/__ui/mcp/remove" && req.method === "POST") {
            const body = await readJsonBody()
            const slug = String(body.slug || "").trim()
            const out = await runAgentCtl(runtimeHome, ["mcp", "remove", slug])
            res.statusCode = out.code === 0 ? 200 : 400
            res.end(JSON.stringify({ ok: out.code === 0, stdout: out.stdout, error: out.stderr }))
            return
          }

          if (url === "/__ui/mcp/test" && req.method === "POST") {
            const body = await readJsonBody()
            const slug = String(body.slug || "").trim()
            const ws = String(body.workspace || "").trim()
            const cliArgs = ["mcp", "test", slug]
            if (ws) cliArgs.push("--workspace", ws)
            const out = await runAgentCtl(runtimeHome, cliArgs)
            res.statusCode = out.code === 0 ? 200 : 400
            res.end(out.stdout || JSON.stringify({ error: out.stderr || "MCP test failed" }))
            return
          }

          if (url === "/__ui/secrets/list" && req.method === "GET") {
            const out = await runAgentCtl(runtimeHome, ["secrets", "list"])
            res.statusCode = 200
            res.end(out.stdout || '{"secrets":[]}')
            return
          }

          if (url === "/__ui/secrets/set" && req.method === "POST") {
            const body = await readJsonBody()
            const credRef = String(body.credentials_ref || "").trim()
            const hosts = String(body.hosts || "").trim()
            const secretVal = String(body.secret || "").trim()
            const out = await runAgentCtl(
              runtimeHome,
              ["secrets", "set", credRef, "--hosts", hosts, "--stdin"],
              secretVal,
            )
            res.statusCode = out.code === 0 ? 200 : 400
            res.end(JSON.stringify({ ok: out.code === 0, stdout: out.stdout, error: out.stderr }))
            return
          }

          if (url === "/__ui/secrets/delete" && req.method === "POST") {
            const body = await readJsonBody()
            const credRef = String(body.credentials_ref || "").trim()
            const out = await runAgentCtl(runtimeHome, ["secrets", "delete", credRef])
            res.statusCode = out.code === 0 ? 200 : 400
            res.end(JSON.stringify({ ok: out.code === 0 }))
            return
          }

          if (url === "/__ui/auth/login" && req.method === "POST") {
            const body = await readJsonBody()
            const token = String(body.token || "").trim()
            const backendUrl = String(body.backend_url || "").trim()
            const cliArgs = ["auth", "login", "--token", token]
            if (backendUrl) cliArgs.push("--backend-url", backendUrl)
            const out = await runAgentCtl(runtimeHome, cliArgs)
            res.statusCode = out.code === 0 ? 200 : 400
            res.end(out.stdout || JSON.stringify({ error: out.stderr }))
            return
          }

          if (url === "/__ui/auth/logout" && req.method === "POST") {
            const out = await runAgentCtl(runtimeHome, ["auth", "logout"])
            res.statusCode = 200
            res.end(out.stdout || "{}")
            return
          }
        }

        if (url.startsWith("/v1/")) {
          const target = readDaemonTarget(runtimeHome)
          if (!target) {
            res.statusCode = 503
            res.setHeader("Content-Type", "application/json")
            res.end(
              JSON.stringify({
                error: {
                  code: "daemon_unavailable",
                  message: `Daemon is not running in ${runtimeHome}. Click 'Start Daemon' in the top bar.`,
                },
              }),
            )
            return
          }

          const proxyHeaders: http.OutgoingHttpHeaders = {
            host: `${target.host}:${target.port}`,
            authorization: `Bearer ${target.token}`,
            accept: req.headers.accept || "application/json",
          }
          if (req.headers["content-type"]) {
            proxyHeaders["content-type"] = req.headers["content-type"]
          }
          if (req.headers["last-event-id"]) {
            proxyHeaders["last-event-id"] = req.headers["last-event-id"]
          }

          const proxyReq = http.request(
            {
              hostname: target.host,
              port: target.port,
              path: url,
              method: req.method,
              headers: proxyHeaders,
            },
            (proxyRes) => {
              res.statusCode = proxyRes.statusCode || 200
              for (const [k, v] of Object.entries(proxyRes.headers)) {
                if (v !== undefined) res.setHeader(k, v)
              }
              proxyRes.pipe(res)
            },
          )

          proxyReq.on("error", (err) => {
            res.statusCode = 502
            res.setHeader("Content-Type", "application/json")
            res.end(JSON.stringify({ error: { code: "proxy_error", message: err.message } }))
          })

          req.pipe(proxyReq)
          return
        }

        next()
      })
    },
  }
}

export default defineConfig({
  plugins: [react(), daemonBridgePlugin()],
  build: {
    outDir: "../src/agent_runtime/ui_dist",
    emptyOutDir: true,
  },
  server: {
    host: "127.0.0.1",
    port: 5174,
    strictPort: false,
  },
})