import { DurableObject } from "cloudflare:workers";

const DOMAINS = new Set(["objects", "digits", "letters"]);

export class DoodleMindApp extends DurableObject {
  async fetch(request) {
    const container = this.ctx.container;
    if (!container) {
      throw new Error("DoodleMind Container is not configured.");
    }

    if (!container.running) {
      container.start({
        image: container.images.base,
        instance: "standard-1",
        enableInternet: false
      });
    }

    const port = container.getTcpPort(8000);
    let lastFailure = "No health-check response.";
    for (let attempt = 0; attempt < 120; attempt++) {
      try {
        const response = await port.fetch("http://container/health");
        if (response.ok) {
          return port.fetch(request);
        }
        lastFailure = `Health check returned HTTP ${response.status}.`;
      } catch (error) {
        lastFailure = error instanceof Error ? error.message : String(error);
      }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }

    console.error("DoodleMind Container failed its health check:", lastFailure);
    return new Response(`DoodleMind Container is not ready: ${lastFailure}`, {
      status: 503
    });
  }
}

function jsonResponse(data, status = 200) {
  return Response.json(data, { status });
}

async function handleScores(request, env) {
  if (request.method === "POST") {
    let data;
    try {
      data = await request.json();
    } catch {
      return jsonResponse({ error: "Invalid JSON request body." }, 400);
    }

    const domain = data.domain ?? "objects";
    const score = data.score ?? 0;
    if (!DOMAINS.has(domain)) {
      return jsonResponse({ error: "Invalid recognition domain." }, 400);
    }
    if (!Number.isInteger(score) || score < 0) {
      return jsonResponse({ error: "Score must be a non-negative integer." }, 400);
    }

    await env.SCORES_DB.prepare(
      "INSERT INTO scores (name, mode, score, domain) VALUES (?, ?, ?, ?)"
    )
      .bind(
        String(data.name ?? "Player").slice(0, 40),
        String(data.mode ?? "Quick Draw").slice(0, 40),
        score,
        domain
      )
      .run();

    return jsonResponse({ success: true });
  }

  if (request.method !== "GET") {
    return jsonResponse({ error: "Method not allowed." }, 405);
  }

  const requestedDomain = new URL(request.url).searchParams.get("domain") ?? "objects";
  if (requestedDomain !== "all" && !DOMAINS.has(requestedDomain)) {
    return jsonResponse({ error: "Invalid recognition domain." }, 400);
  }

  const query =
    requestedDomain === "all"
      ? env.SCORES_DB.prepare(
          "SELECT name, mode, score, domain FROM scores ORDER BY score DESC, id ASC LIMIT 10"
        )
      : env.SCORES_DB.prepare(
          "SELECT name, mode, score, domain FROM scores WHERE domain = ? ORDER BY score DESC, id ASC LIMIT 10"
        ).bind(requestedDomain);

  const { results } = await query.all();
  return jsonResponse(results);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/scores") {
      return handleScores(request, env);
    }

    const id = env.DOODLEMIND_APP.idFromName("doodlemind");
    return env.DOODLEMIND_APP.get(id).fetch(request);
  },
};
