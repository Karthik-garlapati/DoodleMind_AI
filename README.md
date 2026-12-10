   # DoodleMind AI on Cloudflare

The Flask/TensorFlow app runs in a Cloudflare Container. A Worker forwards app
requests to the container and handles `/scores` with D1 so leaderboard data
survives container restarts.

## Deploy

1. Install Node.js and Docker, then install the project dependencies:

   ```sh
   npm install
   ```

2. Log in to Cloudflare and create the scores database:

   ```sh
   npx wrangler login
   npx wrangler d1 create doodlemind-scores
   ```

3. Copy the `database_id` returned by the D1 command into `wrangler.jsonc`,
   replacing the all-zero placeholder.
4. Apply the D1 schema and deploy:

   ```sh
   npx wrangler d1 migrations apply doodlemind-scores --remote
   npm run deploy
   ```

The first deployment builds the Docker image and can take several minutes.
The Worker starts the container as a `standard-1` instance (4 GiB of memory)
and waits for the Flask health check before forwarding requests.

To deploy through Workers Builds instead, push this project to a Git provider,
connect it to a Cloudflare Worker, and use `npm run deploy` as the deploy
command. Workers Builds can build the Dockerfile remotely.

## Vercel deployment

Vercel can run this Flask app as a Python Function. Its TensorFlow dependency
requires Large Functions support; the `doodlemind-ai` project is configured
for it. After signing in with `npx vercel login`, deploy a preview with:

```sh
npx vercel@latest deploy
```

Promote a verified preview to production with:

```sh
npx vercel@latest deploy --prod
```

Vercel's function filesystem is temporary, so leaderboard scores are stored
under `/tmp` and may be lost when an instance restarts. Configure a persistent
database before using the leaderboard for production.
