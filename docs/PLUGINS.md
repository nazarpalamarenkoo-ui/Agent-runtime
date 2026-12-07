# MCP integrations and plugins

The **Integration catalog** in **MCP Servers & Credentials** is the recommended path for built-in integrations. Connect Notion with an integration token, or Gmail with a Google OAuth desktop client. The credentials are saved through the runtime's secret command into the OS keyring, then the bundled adapter is registered automatically. They are not written into a workflow spec. The first Gmail action still requires Google's browser authorization, and Notion pages must be shared with the integration.

Use **Sync Built-in MCP** to add the local filesystem and public web search tools. The custom MCP setup is collapsed under **Advanced setup**: probe a server first to discover operations, then register only the operations the graph needs. Keep arbitrary servers and credential entry as an advanced path; a catalog integration should declare its setup fields, allowed operations, and read/write behavior explicitly.

## Browser search

Browser search and local visual verification are provided by the existing `web` MCP server. In **MCP Servers & Credentials**, choose **Sync Built-in MCP** if `web` is not registered. Agents can search and fetch public sources; for frontend changes, `preview_workspace` opens the local workspace in headless Chromium and reports rendered DOM, console errors, and network failures.

## Notion

1. Create an internal integration in Notion and copy its secret.
2. Choose **Connect Notion** in the integration catalog and paste the token into the one-time setup form. The runtime stores it as `notion_api_token`, scoped to `api.notion.com`, then registers the bundled adapter.
3. In Notion, share the target parent page with the integration. The `create_page` operation creates a new child page under the page ID explicitly given in the task; it does not edit existing pages.

The adapter exposes `search`, `get_page`, and `create_page`.

## Gmail

1. In Google Cloud, enable the Gmail API and create OAuth credentials for a Desktop app. Configure the OAuth consent screen and add your account as a test user when the app is in testing mode.
2. Choose **Set up Google OAuth** in the integration catalog and enter the OAuth client ID and client secret. The runtime stores them as `google_oauth_client_id` and `google_oauth_client_secret`, scoped to Google's OAuth hosts, then registers the bundled adapter.
3. The first Gmail tool call opens the Google OAuth page in the default browser; finish consent within the adapter's bounded timeout.

The adapter exposes `search_emails`, `read_email`, and `create_draft`. It has no send, forward, or delete tool. Google classifies `gmail.readonly` and `gmail.compose` as restricted scopes; the compose scope can authorize sending through the Gmail API, so only use the adapter with a client you control and understand. This adapter itself only implements draft creation.

## Adding a catalog plugin

A catalog entry should package (1) the adapter/recipe, (2) a setup flow that stores credentials in the keyring, (3) an operation allowlist with read/write effects, and (4) a health check plus clear missing-credential guidance. Do not put secrets in workflow JSON, node arguments, prompts, or logs. The existing quick-connect endpoints and `McpRecipe` contract are the starting point for adding another bundled connector.


