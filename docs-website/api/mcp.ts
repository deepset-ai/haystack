// Files under `api/` become HTTP endpoints automatically — this is `/api/mcp`.
import { VercelRequest, VercelResponse } from "@vercel/node";

type JsonRpcMessage = {
  id?: string | number | null;
  method?: string;
  params?: { name?: string };
  result?: { tools?: { name: string }[] };
};

// The upstream server lists every service of the workspace that is switched on
// as an MCP tool. Only the tools named here are public; the rest stay private.
const DEFAULT_ALLOWED_TOOLS = "search_haystack_docs";

function keepAllowedTools(
  message: JsonRpcMessage,
  allowedTools: Set<string>
): JsonRpcMessage {
  const tools = message?.result?.tools;
  if (!Array.isArray(tools)) return message;
  return {
    ...message,
    result: {
      ...message.result,
      tools: tools.filter((tool) => allowedTools.has(tool.name)),
    },
  };
}

// Rewrites a `tools/list` response, which is either plain JSON or an event
// stream with one JSON-RPC message per `data:` line.
function filterToolList(
  body: string,
  contentType: string | null,
  allowedTools: Set<string>
): string {
  const filter = (json: string) => {
    const parsed = JSON.parse(json);
    return JSON.stringify(
      Array.isArray(parsed)
        ? parsed.map((message) => keepAllowedTools(message, allowedTools))
        : keepAllowedTools(parsed, allowedTools)
    );
  };
  if (!contentType?.includes("text/event-stream")) return filter(body);
  return body
    .split("\n")
    .map((line) =>
      line.startsWith("data:") ? `data: ${filter(line.slice(5))}` : line
    )
    .join("\n");
}

export default async function handler(req: VercelRequest, res: VercelResponse) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader(
    "Access-Control-Allow-Headers",
    "Content-Type, Accept, Mcp-Session-Id, Mcp-Protocol-Version"
  );
  res.setHeader("Access-Control-Expose-Headers", "Mcp-Session-Id");

  if (req.method === "OPTIONS") {
    return res.status(204).end();
  }

  if (req.method !== "POST") {
    res.setHeader("Allow", "POST, OPTIONS");
    return res.status(405).end("Method Not Allowed");
  }

  // Get environment variables
  const { MCP_WORKSPACE_ID, SEARCH_API_TOKEN, MCP_ALLOWED_TOOLS } =
    process.env;

  if (!MCP_WORKSPACE_ID || !SEARCH_API_TOKEN) {
    return res.status(500).json({ error: "MCP service is not configured." });
  }

  const allowedTools = new Set(
    (MCP_ALLOWED_TOOLS || DEFAULT_ALLOWED_TOOLS)
      .split(",")
      .map((name) => name.trim())
      .filter(Boolean)
  );
  const messages: JsonRpcMessage[] = Array.isArray(req.body)
    ? req.body
    : [req.body];

  // A call to a tool that is not public is answered here, as if the tool
  // did not exist. Nothing of the request is forwarded.
  const blockedCalls = messages.filter(
    (message) =>
      message?.method === "tools/call" &&
      !allowedTools.has(message.params?.name ?? "")
  );
  if (blockedCalls.length > 0) {
    const errors = blockedCalls.map((message) => ({
      jsonrpc: "2.0",
      id: message.id ?? null,
      error: { code: -32602, message: `Unknown tool: ${message.params?.name}` },
    }));
    return res.status(200).json(Array.isArray(req.body) ? errors : errors[0]);
  }
  const listsTools = messages.some(
    (message) => message?.method === "tools/list"
  );

  try {
    // Forward the JSON-RPC body unchanged with the API key injected, so we
    // don't need to know any other MCP methods.
    const apiResponse = await fetch(
      `https://api.cloud.deepset.ai/api/v2/workspaces/${MCP_WORKSPACE_ID}/mcp`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept:
            (req.headers.accept as string) ||
            "application/json, text/event-stream",
          "X-Client-Source": "haystack-docs",
          Authorization: `Bearer ${SEARCH_API_TOKEN}`,
          // Forward MCP session id so upstream can correlate requests.
          ...(req.headers["mcp-session-id"] && {
            "Mcp-Session-Id": req.headers["mcp-session-id"] as string,
          }),
          // Forward the protocol version the client negotiated.
          ...(req.headers["mcp-protocol-version"] && {
            "Mcp-Protocol-Version": req.headers[
              "mcp-protocol-version"
            ] as string,
          }),
        },
        body: JSON.stringify(req.body),
      }
    );

    // Pass the response through (status, content-type, raw body). Only the
    // tool list is reduced to the public tools.
    const contentType = apiResponse.headers.get("content-type");
    let text = await apiResponse.text();
    if (listsTools && apiResponse.ok) {
      // A tool list that can't be read is not passed on: it could name
      // private tools.
      text = filterToolList(text, contentType, allowedTools);
    }
    res.status(apiResponse.status);
    if (contentType) res.setHeader("Content-Type", contentType);
    // Surface the session id back to the client (browsers can read it because
    // it's in Access-Control-Expose-Headers above).
    const sessionId = apiResponse.headers.get("mcp-session-id");
    if (sessionId) res.setHeader("Mcp-Session-Id", sessionId);
    return res.send(text);
  } catch (error) {
    console.error("MCP proxy error:", error);
    return res.status(502).json({ error: "Failed to reach MCP upstream." });
  }
}
