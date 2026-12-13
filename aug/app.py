"""FastAPI application factory.

Startup sequence:
1. Configure structured logging.
2. Open the database and migrate it to the newest schema.
3. Create LangGraph Postgres checkpointer (shared across all agents).
4. Mount API routers.
5. Optionally start Telegram polling bot.
6. Announce the boot on every interface that has a push channel.

All shared resources are stored on ``app.state`` so routers can access them
via ``request.app.state.<resource>``.
"""

import asyncio
import logging
import re
import sys
import time
from contextlib import AsyncExitStack, asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from aug import __version__
from aug.api.interfaces.telegram import TelegramInterface
from aug.api.internal.gateway import serve_gateway
from aug.api.routers import (
    auth,
    browser,
    chat,
    files,
    gmail_auth,
    hooks,
    oauth,
    settings,
    skills,
    threads,
)
from aug.config import get_settings
from aug.core import transcript
from aug.core.browser_view import BrowserViewHub
from aug.core.chat_search.bm25 import BM25ChatSearch
from aug.core.cross_chat import CrossChat
from aug.core.dispatch import broadcast, deliver_unsolicited, fire_push
from aug.core.jobs import job_runner
from aug.core.mcp.manager import McpBootSnapshot, MCPManager
from aug.core.mcp.manager import set_manager as set_mcp_manager
from aug.core.oauth.providers import PROVIDERS_FILE, ProviderRegistry
from aug.core.registry import (
    base_tool_names,
    configure_harnesses,
    configure_mcp_tools,
    harnesses,
    migrate_conversations,
)
from aug.core.skill_deps import warm_all_skills
from aug.core.workspace import init_workspace
from aug.storage import Database, get_database, open_database, set_database
from aug.utils.app_ref import set_app
from aug.utils.file_settings import load_settings
from aug.utils.logging import configure_logging, set_correlation_id
from aug.utils.ratelimit import RateLimiter
from aug.utils.scheduler import start_scheduler, stop_scheduler

logger = logging.getLogger(__name__)

_BANNER = r"""
   █████╗ ██╗   ██╗ ██████╗
  ██╔══██╗██║   ██║██╔════╝
  ███████║██║   ██║██║  ███╗
  ██╔══██║██║   ██║██║   ██║
  ██║  ██║╚██████╔╝╚██████╔╝
  ╚═╝  ╚═╝ ╚═════╝  ╚═════╝

"""


@asynccontextmanager
async def _checkpointer_context(dsn: str):
    """Async context manager that owns the Postgres checkpointer lifetime.

    Import is deferred so the module loads without libpq (tests mock this).
    ``from_conn_string`` returns a context manager in langgraph-checkpoint-postgres 2+.
    """

    # Checkpoints from before approvals were awaited inside the tool hold interrupts with
    # these payloads; aug.core.tools.approval still exposes both names.
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[
            ("aug.core.tools.approval", "ApprovalRequest"),
            ("aug.core.tools.approval", "ApprovalDecision"),
        ]
    )
    async with AsyncPostgresSaver.from_conn_string(dsn, serde=serde) as checkpointer:
        await checkpointer.setup()
        yield checkpointer


async def _announce_startup(
    app: FastAPI, mcp_manager: MCPManager, boot: McpBootSnapshot, booted_at: float
) -> None:
    """Tell every interface with a push channel that AUG is back up, and deliver
    any MCP install/remove outcome a previous boot left mid-restart back to
    whoever requested it. Best-effort, runs as a background task. Per-conversation
    delivery isn't gated on STARTUP_ANNOUNCEMENT — that only silences reload
    spam in local dev, not an answer to something the user actually asked for.

    The MCP operations are reconciled here, not in the lifespan, so the boot never
    waits on the database for them. They are judged by ``boot``, the snapshot the
    lifespan took once ``mcp_manager`` had finished connecting, and only those
    recorded before ``booted_at``: one a turn records meanwhile is this boot's own,
    still in flight. A failed reconcile is logged and the announcement goes out
    without outcomes.
    """
    try:
        mcp_outcomes = await mcp_manager.reconcile_operations(boot, recorded_before=booted_at)
    except Exception:
        logger.warning("mcp operations not reconciled", exc_info=True)
        mcp_outcomes = []

    fallback_summaries = []
    for outcome in mcp_outcomes:
        if not (outcome.interface and outcome.thread_id):
            fallback_summaries.append(outcome.summary)
            continue
        try:
            await fire_push(
                app,
                interface=outcome.interface,
                context_id=outcome.thread_id,
                message=outcome.summary,
                push_type="forward",
            )
        except Exception:
            logger.warning(
                "mcp outcome delivery failed server=%s interface=%s",
                outcome.server_name,
                outcome.interface,
                exc_info=True,
            )
            fallback_summaries.append(outcome.summary)

    if not get_settings().STARTUP_ANNOUNCEMENT:
        return
    message = f"🟢 AUG {__version__} is up."
    if fallback_summaries:
        message = "\n".join([message, *fallback_summaries])
    delivered = await broadcast(app, message)
    logger.info("startup announcement delivered to %d thread(s)", delivered)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup and shutdown of shared resources."""
    # Every MCP operation recorded before this moment belongs to an earlier boot.
    booted_at = time.time()
    configure_logging(debug=get_settings().DEBUG)
    logger.info("AUG %s starting up…", __version__)
    init_workspace()

    # Database — migrated before anything reads or writes it. A failed migration
    # raises MigrationError and stops the boot.
    chat_search = BM25ChatSearch(
        load_settings().chat_search.languages, link=lambda name, cid: _chat_link(app, name, cid)
    )

    database = await open_database(get_settings().DATABASE_URL)
    set_database(database)

    # The engine is disposed however startup or shutdown ends.
    try:
        # Chat search — listens to the event writes from now on and builds its index in
        # the background; search_chats says it is still building until then.
        await chat_search.start()
        app.state.chat_search = chat_search

        # LangGraph Postgres checkpointer
        # Strip the +asyncpg driver suffix — psycopg expects a plain postgres:// URI.
        dsn = re.sub(r"^postgresql\+asyncpg://", "postgresql://", get_settings().DATABASE_URL)
        async with _checkpointer_context(dsn) as checkpointer:
            app.state.checkpointer = checkpointer

            # OAuth — provider registry, and the transport the flow uses (None = default).
            app.state.oauth_providers = ProviderRegistry(PROVIDERS_FILE)
            app.state.oauth_transport = None
            # Both public OAuth endpoints are unauthenticated by necessity — see the
            # design doc.  Per client IP, refused before any database work happens.
            app.state.oauth_start_limiter = RateLimiter(limit=30, per_seconds=3600)
            app.state.oauth_callback_limiter = RateLimiter(limit=10, per_seconds=60)

            # Interface registry — keyed by interface name, used for proactive notifications
            app.state.interfaces = {}
            # new_chat and send_to_chat: deliver to the chats of those interfaces.
            app.state.cross_chat = CrossChat(app.state.interfaces)

            # Live browser view — lazy; the screencast only runs while someone watches.
            app.state.browser_view_hub = BrowserViewHub(get_settings().BROWSER_CDP_URL)

            # Before Telegram starts polling, so no message reaches a deleted agent version.
            await migrate_conversations()

            # Before Telegram starts polling, so the first message already finds a harness.
            # Agents rebuilt by configure_mcp_tools() below get fresh harnesses on first use.
            configure_harnesses(checkpointer)

            telegram = TelegramInterface()
            await telegram.start_polling(app)

            # MCP servers — connects before the profiles' tool lists are finalized, so
            # the agent that gets built (or resumed from a checkpoint) sees whichever
            # servers were actually reachable this boot. Bounded by its own overall
            # deadline; a server that never comes up just isn't in the tool list.
            mcp_manager = MCPManager()
            await mcp_manager.load_all(base_tool_names=base_tool_names())
            boot = mcp_manager.boot_snapshot()  # what reconcile judges by; no database
            configure_mcp_tools(mcp_manager.tools)
            harness_stack = AsyncExitStack()
            for harness in harnesses():
                await harness_stack.enter_async_context(
                    harness.running(on_unsolicited=deliver_unsolicited)
                )
            set_mcp_manager(mcp_manager)
            app.state.mcp_manager = mcp_manager

            set_app(app)
            await job_runner.start()
            scheduler_task = await start_scheduler(app)

            # Pre-resolve installed skills' PEP 723 dependencies so the first agent run after
            # a rebuild doesn't stall on downloads. Background + best-effort: never blocks
            # startup, runs off the event loop (uv shells out, which is blocking).
            warmup_task = asyncio.create_task(asyncio.to_thread(warm_all_skills))

            # Loopback token gateway — lets the agent use OAuth credentials it cannot read.
            gateway_task = asyncio.create_task(serve_gateway(app.state))

            # Reconciles the MCP operations first, judged by the boot snapshot above.
            announce_task = asyncio.create_task(
                _announce_startup(app, mcp_manager, boot, booted_at)
            )

            sys.stdout.flush()
            sys.stdout.write(_BANNER)
            sys.stdout.flush()
            settings = get_settings()
            mcp_active = sum(1 for h in mcp_manager.health.values() if h.status == "active")
            logger.info(
                "AUG startup complete — version=%s telegram=%s brave=%s gmail=%s portainer=%s "
                "mcp_servers=%d/%d mcp_tools=%d",
                __version__,
                bool(settings.TELEGRAM_BOT_TOKEN),
                bool(settings.BRAVE_API_KEY),
                bool(settings.GMAIL_CLIENT_ID),
                bool(settings.PORTAINER_URL),
                mcp_active,
                len(mcp_manager.health),
                len(mcp_manager.tools),
            )
            yield

            await app.state.cross_chat.stop()
            gateway_task.cancel()
            announce_task.cancel()
            await job_runner.stop()
            scheduler_task.cancel()
            warmup_task.cancel()
            await stop_scheduler(app)
            await telegram.stop_polling(app)
            await harness_stack.aclose()
            await app.state.browser_view_hub.aclose()
            await mcp_manager.aclose()
    finally:
        try:
            await chat_search.close()
        finally:
            await _close_storage(database)
    logger.info("AUG shutdown complete.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="AUG — Agent Using Graph",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "PUT", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def correlation_id_middleware(request: Request, call_next) -> Response:
        cid = request.headers.get("X-Correlation-ID", str(uuid4())[:8])
        set_correlation_id(cid)
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = cid
        return response

    @app.get("/health", tags=["health"])
    async def health():
        checks: dict[str, object] = {"version": __version__}

        # DB probe
        try:
            await get_database().ping()
            checks["db"] = "ok"
        except Exception:
            checks["db"] = "error"

        checks["status"] = "ok" if checks["db"] == "ok" else "degraded"
        return checks

    app.include_router(auth.router)
    app.include_router(chat.router)
    app.include_router(threads.router)
    app.include_router(files.router)
    app.include_router(gmail_auth.router)
    app.include_router(settings.router)
    app.include_router(skills.router)
    app.include_router(hooks.router)
    app.include_router(browser.router)
    app.include_router(oauth.router)

    return app


app = create_app()


async def _chat_link(app: FastAPI, interface: str, conversation_id: str) -> str | None:
    """The link to a chat on its platform, from the interface that has it; None when
    that interface is not running."""
    registered = getattr(app.state, "interfaces", None) or {}
    found = registered.get(interface)
    return (await found.conversation_info(conversation_id)).link if found is not None else None


async def _close_storage(database: Database) -> None:
    """Close the transcript — its queued records written (within a bound) while the
    database is still there — then dispose the database, even if that close raises
    or is cancelled."""
    try:
        await transcript.transcripts.close()
    finally:
        await database.dispose()
