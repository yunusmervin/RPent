import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { Client } from '@modelcontextprotocol/client'
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/client'
import type { Context } from '@deepseek-ai/cordis'

export const name = 'episode-writer'

const completed = new Set<string>()

async function recordEpisode(episode: Record<string, unknown>, signal: AbortSignal) {
  const url = process.env.MEMORY_MCP_URL ?? 'http://127.0.0.1:8765/mcp'
  const token = process.env.MEMORY_MCP_ADMIN_TOKEN
  if (!token) throw new Error('MEMORY_MCP_ADMIN_TOKEN is required')

  const client = new Client(
    { name: 'dsh-episode-writer', version: '0.1.0' },
    { capabilities: {}, versionNegotiation: { mode: 'auto' } },
  )
  const transport = new StreamableHTTPClientTransport(new URL(url), {
    requestInit: { headers: { Authorization: `Bearer ${token}` } },
  })

  try {
    await client.connect(transport, { signal, timeout: 300_000 })
    const result = await client.callTool(
      { name: 'record_dsh_session', arguments: { session: episode } },
      { signal, timeout: 300_000 },
    )
    if (result.isError) throw new Error(JSON.stringify(result.content))
    return result.structuredContent
  } finally {
    await client.close()
  }
}

export function apply(ctx: Context): void {
  ctx.on('agent/turn-stopping', async ({ agent, turn, signal }) => {
    const key = `${agent.session.id}:${turn}`
    if (completed.has(key)) return

    const cwd = agent.session.header.cwd ?? process.cwd()
    const path = join(cwd, process.env.EPISODE_JSON_PATH ?? '.memory/episode.json')
    let episode: Record<string, unknown>
    try {
      episode = JSON.parse(await readFile(path, 'utf8')
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return
      ctx.logger.warn(`episode-writer: invalid JSON ${path}: ${error}`)
      return
    }

    try {
      episode.episode_id ??= `dsh_${agent.session.id}_turn_${turn}`
      episode.cell_tag ??= `dsh_${agent.session.id}`
      const result = await recordEpisode(episode, signal)
      completed.add(key)
      ctx.logger.info(`episode-writer: recorded ${episode.episode_id}: ${JSON.stringify(result)}`)
    } catch (error) {
      ctx.logger.warn(`episode-writer: record failed for ${episode.episode_id}: ${error}`)
    }
  })
}
