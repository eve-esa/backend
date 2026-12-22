"""Tests for resilient per-server MCP tool loading and discovery cache."""

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import asyncio

import httpx
import pytest
from mcp.shared.exceptions import McpError
from mcp.types import ErrorData

from src.database.models.mcp_server import MCPServer, ToolConfig, ToolTransport
from src.schemas.generation_request import GenerationRequest
from src.services.agents.core.runner import _build_tools, _load_mcp_tools_for_servers
from src.services.mcp.tool_cache import clear_mcp_tool_cache

_RUNNER = "src.services.agents.core.runner"
_LOADER = "src.services.mcp.tool_loader"

pytestmark = pytest.mark.no_db


def _mcp_server(name: str, url: str) -> MCPServer:
    return MCPServer(
        name=name,
        config=ToolConfig(url=url, transport=ToolTransport.STREAMABLE_HTTP),
    )


@pytest.fixture(autouse=True)
def _clear_mcp_tool_cache_fixture():
    clear_mcp_tool_cache()
    yield
    clear_mcp_tool_cache()


@pytest.fixture(autouse=True)
def _policy_log():
    with patch(f"{_LOADER}.persist_policy_event", new_callable=AsyncMock) as mocked:
        yield mocked


class TestServerStamp:
    @pytest.mark.asyncio
    async def test_each_tool_names_its_server_row(self):
        from types import SimpleNamespace

        from src.services.mcp.tool_loader import MCP_SERVER_METADATA_KEY

        retrieve = SimpleNamespace(name="eve_retrieval_retrieve", metadata={"readOnlyHint": True})
        search = SimpleNamespace(name="effis_search", metadata=None)

        async def get_tools(*, server_name=None):
            return [retrieve] if server_name == "eve_retrieval" else [search]

        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(side_effect=get_tools)

        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient",
            return_value=mock_client,
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.logger"):
            await _load_mcp_tools_for_servers(
                [
                    _mcp_server("eve_retrieval", "https://retrieval.example/mcp"),
                    _mcp_server("effis", "https://effis.example/mcp"),
                ]
            )

        assert retrieve.metadata == {"readOnlyHint": True, MCP_SERVER_METADATA_KEY: "eve_retrieval"}
        assert search.metadata == {MCP_SERVER_METADATA_KEY: "effis"}


class TestLoadMcpToolsForServers:
    @pytest.mark.asyncio
    async def test_partial_failure_still_returns_other_server_tools(self):
        good_tool = MagicMock(name="good_tool")
        good_tool.name = "effis_search"

        async def get_tools(*, server_name=None):
            if server_name == "effis":
                return [good_tool]
            raise RuntimeError("MCP server unavailable")

        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(side_effect=get_tools)

        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient",
            return_value=mock_client,
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.logger"):
            tools = await _load_mcp_tools_for_servers(
                [
                    _mcp_server("effis", "https://effis.example/mcp"),
                    _mcp_server("dummy_image", "https://dummy.example/mcp"),
                ]
            )

        assert tools == [good_tool]
        assert mock_client.get_tools.await_count == 2

    @pytest.mark.asyncio
    async def test_load_failure_logs_mcp_load_policy(self, _policy_log):
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(side_effect=RuntimeError("down"))

        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient",
            return_value=mock_client,
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.logger"):
            tools = await _load_mcp_tools_for_servers(
                [_mcp_server("effis", "https://effis.example/mcp")]
            )

        assert tools == []
        _policy_log.assert_awaited()
        kwargs = _policy_log.await_args.kwargs
        assert kwargs["policy"] == "mcp_load"
        assert kwargs["source"] == "mcp_load"
        assert kwargs["extra"]["server"] == "effis"

    @pytest.mark.asyncio
    async def test_missing_url_logs_mcp_load_policy(self, _policy_log):
        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient",
            return_value=MagicMock(get_tools=AsyncMock(return_value=[])),
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.logger"):
            tools = await _load_mcp_tools_for_servers(
                [_mcp_server("orphan", "")]
            )

        assert tools == []
        _policy_log.assert_awaited()
        kwargs = _policy_log.await_args.kwargs
        assert kwargs["policy"] == "mcp_load"
        assert kwargs["extra"]["server"] == "orphan"

    @pytest.mark.asyncio
    async def test_all_servers_fail_returns_empty_list(self):
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(side_effect=RuntimeError("down"))

        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient",
            return_value=mock_client,
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.logger"):
            tools = await _load_mcp_tools_for_servers(
                [_mcp_server("effis", "https://effis.example/mcp")]
            )

        assert tools == []

    @pytest.mark.asyncio
    async def test_routes_through_proxy_when_bearer_token_and_base_url_set(self):
        captured_connections: dict = {}

        def make_client(connections, **kwargs):
            captured_connections.update(connections)
            mock_client = MagicMock()
            mock_client.get_tools = AsyncMock(return_value=[])
            return mock_client

        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient", side_effect=make_client
        ), patch(
            f"{_LOADER}.backend_mcp_proxy_url",
            return_value="http://127.0.0.1:8000/mcp/effis",
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.ErrorLoggingInterceptor", return_value=MagicMock()), patch(
            f"{_LOADER}.logger"
        ):
            await _load_mcp_tools_for_servers(
                [_mcp_server("effis", "https://agentcore.example/mcp")],
                mcp_proxy_bearer_token="user-jwt",
            )

        assert captured_connections["effis"]["url"] == "http://127.0.0.1:8000/mcp/effis"
        assert captured_connections["effis"]["headers"]["Authorization"] == (
            "Bearer user-jwt"
        )

    @pytest.mark.asyncio
    async def test_streamable_http_connection_does_not_terminate_on_close(self):
        """AgentCore and the proxy are stateless: the closing DELETE answers 404."""
        captured_connections: dict = {}

        def make_client(connections, **kwargs):
            captured_connections.update(connections)
            mock_client = MagicMock()
            mock_client.get_tools = AsyncMock(return_value=[])
            return mock_client

        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient", side_effect=make_client
        ), patch(
            f"{_LOADER}.backend_mcp_proxy_url",
            return_value="http://127.0.0.1:8000/mcp/effis",
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.ErrorLoggingInterceptor", return_value=MagicMock()), patch(
            f"{_LOADER}.logger"
        ):
            await _load_mcp_tools_for_servers(
                [_mcp_server("effis", "https://agentcore.example/mcp")],
                mcp_proxy_bearer_token="user-jwt",
            )

        assert captured_connections["effis"]["terminate_on_close"] is False

    @pytest.mark.asyncio
    async def test_direct_path_forwards_user_token_as_x_eve_token(self):
        """When the proxy is not configured, the agentic runner connects to
        the MCP server directly with a Cognito M2M token. The caller's EVE
        credential must still reach the server as ``X-EVE-Token`` so
        user-scoped retrieval (private collections) runs as the user rather
        than the server's shared ``EVE_API_KEY``.
        """
        captured_connections: dict = {}

        def make_client(connections, **kwargs):
            captured_connections.update(connections)
            mock_client = MagicMock()
            mock_client.get_tools = AsyncMock(return_value=[])
            return mock_client

        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient", side_effect=make_client
        ), patch(
            f"{_LOADER}.backend_mcp_proxy_url", return_value=None
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.ErrorLoggingInterceptor", return_value=MagicMock()), patch(
            f"{_LOADER}.logger"
        ):
            await _load_mcp_tools_for_servers(
                [_mcp_server("eve_retrieval", "https://agentcore.example/mcp")],
                mcp_proxy_bearer_token="user-jwt",
            )

        # Direct path: the upstream URL is the server's own URL (not the proxy).
        assert captured_connections["eve_retrieval"]["url"] == (
            "https://agentcore.example/mcp"
        )
        assert (
            captured_connections["eve_retrieval"]["headers"]["X-EVE-Token"]
            == "user-jwt"
        )

    @pytest.mark.asyncio
    async def test_client_survives_gc_after_load_returns(self):
        """Live-repro bug: ArtifactInterceptor.bind_client() only keeps a
        weakref to the MultiServerMCPClient (see artifact_ingestion.py). The
        local ``client`` variable inside the tool_loader discovery path used
        to be the only strong reference, so it was garbage-collected the
        moment the loader returned — silently breaking ResourceLink
        resolution for every subsequent tool call in the run. The returned
        tools list must itself keep the client alive, even on the
        no-user-id / uncached path (see ``test_no_user_id_bypasses_cache``).
        """
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(return_value=[])

        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient",
            return_value=mock_client,
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.ErrorLoggingInterceptor", return_value=MagicMock()), patch(
            f"{_LOADER}.logger"
        ):
            tools = await _load_mcp_tools_for_servers(
                [_mcp_server("effis", "https://effis.example/mcp")]
            )

        ref = weakref.ref(mock_client)
        del mock_client
        gc.collect()
        assert ref() is not None, (
            "the MultiServerMCPClient was garbage-collected even though the "
            "returned tools list should hold a strong reference to it"
        )
        assert getattr(tools, "_mcp_client", None) is ref()

    @pytest.mark.asyncio
    async def test_cache_hit_skips_second_get_tools(self):
        good_tool = MagicMock()
        good_tool.name = "effis_search"
        mock_client = MagicMock()
        mock_client.connections = {
            "effis": {
                "url": "http://127.0.0.1:8000/mcp/effis",
                "headers": {"Authorization": "Bearer old-jwt"},
            }
        }
        mock_client.get_tools = AsyncMock(return_value=[good_tool])
        configs = [_mcp_server("effis", "https://effis.example/mcp")]

        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient",
            return_value=mock_client,
        ), patch(
            f"{_LOADER}.backend_mcp_proxy_url",
            return_value="http://127.0.0.1:8000/mcp/effis",
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.ErrorLoggingInterceptor", return_value=MagicMock()), patch(
            f"{_LOADER}.logger"
        ):
            first = await _load_mcp_tools_for_servers(
                configs,
                mcp_proxy_bearer_token="old-jwt",
                mcp_user_id="user-1",
            )
            second = await _load_mcp_tools_for_servers(
                configs,
                mcp_proxy_bearer_token="new-jwt",
                mcp_user_id="user-1",
            )

        assert first == second == [good_tool]
        assert mock_client.get_tools.await_count == 1
        assert mock_client.connections["effis"]["headers"]["Authorization"] == (
            "Bearer new-jwt"
        )

    @pytest.mark.asyncio
    async def test_cache_miss_when_server_config_changes(self):
        good_tool = MagicMock()
        good_tool.name = "effis_search"
        mock_client = MagicMock()
        mock_client.connections = {}
        mock_client.get_tools = AsyncMock(return_value=[good_tool])

        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient",
            return_value=mock_client,
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.ErrorLoggingInterceptor", return_value=MagicMock()), patch(
            f"{_LOADER}.logger"
        ):
            await _load_mcp_tools_for_servers(
                [_mcp_server("effis", "https://effis.example/mcp")],
                mcp_user_id="user-1",
            )
            await _load_mcp_tools_for_servers(
                [_mcp_server("effis", "https://effis.example/mcp-v2")],
                mcp_user_id="user-1",
            )

        assert mock_client.get_tools.await_count == 2

    @pytest.mark.asyncio
    async def test_no_user_id_bypasses_cache(self):
        good_tool = MagicMock()
        good_tool.name = "effis_search"
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(return_value=[good_tool])
        configs = [_mcp_server("effis", "https://effis.example/mcp")]

        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient",
            return_value=mock_client,
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.ErrorLoggingInterceptor", return_value=MagicMock()), patch(
            f"{_LOADER}.logger"
        ):
            await _load_mcp_tools_for_servers(configs)
            await _load_mcp_tools_for_servers(configs)

        assert mock_client.get_tools.await_count == 2


class TestBuildTools:
    @pytest.mark.asyncio
    async def test_returns_mcp_tools_from_partial_load(self):
        mcp_tool = MagicMock(name="effis_search")
        request = GenerationRequest(query="test")
        request.mcp_server_configs = [_mcp_server("effis", "https://effis.example/mcp")]

        with patch(f"{_RUNNER}._langgraph_available", True), patch(
            f"{_RUNNER}._load_mcp_tools_for_servers",
            AsyncMock(return_value=[mcp_tool]),
        ) as load_mock, patch(f"{_RUNNER}.logger"):
            request.mcp_proxy_bearer_token = "user-jwt"
            request.mcp_user_id = "user-1"
            tools = await _build_tools(request)

        load_mock.assert_awaited_once_with(
            request.mcp_server_configs,
            mcp_proxy_bearer_token="user-jwt",
            mcp_user_id="user-1",
        )
        assert tools == [mcp_tool]

    @pytest.mark.asyncio
    async def test_returns_empty_when_no_mcp_servers_configured(self):
        request = GenerationRequest(query="test")

        with patch(f"{_RUNNER}._langgraph_available", True):
            tools = await _build_tools(request)

        assert tools == []

    @pytest.mark.asyncio
    async def test_client_keepalive_survives_tools_extend(self):
        """_build_tools copies elements via tools.extend(mcp_tools) — a plain
        list.extend does NOT carry over mcp_tools's own `_mcp_client`
        attribute, so the client reference must be re-attached to the final
        list _build_tools returns, or it's lost right where the caller needs
        it kept alive for the whole graph run.
        """
        from src.services.agents.core.runner import _MCPToolsWithClient

        mcp_tool = MagicMock(name="effis_search")
        sentinel_client = MagicMock()
        wrapped = _MCPToolsWithClient([mcp_tool], sentinel_client)

        request = GenerationRequest(query="test")
        request.mcp_server_configs = [_mcp_server("effis", "https://effis.example/mcp")]

        with patch(f"{_RUNNER}._langgraph_available", True), patch(
            f"{_RUNNER}._load_mcp_tools_for_servers",
            AsyncMock(return_value=wrapped),
        ), patch(f"{_RUNNER}.logger"):
            tools = await _build_tools(request)

        assert tools == [mcp_tool]
        assert getattr(tools, "_mcp_client", None) is sentinel_client

    @pytest.mark.asyncio
    async def test_history_tools_keep_the_mcp_client(self):
        from src.services.agents.core.runner import _MCPToolsWithClient

        mcp_tool = MagicMock(name="effis_search")
        sentinel_client = MagicMock()
        wrapped = _MCPToolsWithClient([mcp_tool], sentinel_client)
        request = GenerationRequest(query="test")
        request.mcp_server_configs = [_mcp_server("effis", "https://effis.example/mcp")]

        with patch(f"{_RUNNER}._langgraph_available", True), patch(
            f"{_RUNNER}._load_mcp_tools_for_servers",
            AsyncMock(return_value=wrapped),
        ), patch(f"{_RUNNER}.logger"):
            tools = await _build_tools(request, conversation_id="conv-1")

        assert tools[0] is mcp_tool
        assert [tool.name for tool in tools[1:]] == [
            "search_history",
            "read_history",
        ]
        assert getattr(tools, "_mcp_client", None) is sentinel_client


class TestMcpToolCache:
    def test_ttl_expiry_drops_stale_entry(self):
        from src.services.mcp import tool_cache

        good_tool = MagicMock()
        client = MagicMock()
        client.connections = {}
        cache_key = "user-1|effis:https://x/mcp:streamable_http"

        tool_cache._store_entry(cache_key, client, [good_tool], uses_proxy=False)
        tool_cache._mcp_tools_cache[cache_key].expiry = 0.0

        assert tool_cache._get_cached_entry(cache_key) is None
        assert cache_key not in tool_cache._mcp_tools_cache


_CACHE = "src.services.mcp.tool_cache"


def _http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://effis.example/mcp")
    return httpx.HTTPStatusError(
        f"HTTP {status}", request=request, response=httpx.Response(status, request=request)
    )


def _in_task_groups(error: BaseException) -> BaseExceptionGroup:
    """The shape MultiServerMCPClient raises: the error inside two task groups."""
    return BaseExceptionGroup(
        "unhandled errors in a TaskGroup",
        [BaseExceptionGroup("unhandled errors in a TaskGroup", [error])],
    )


def _mcp_error(message: str, code: int = -32600) -> McpError:
    return McpError(ErrorData(code=code, message=message))


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


class TestDiscoveryFailureCache:
    """A server whose discovery fails is skipped for the failure window."""

    @pytest.fixture
    def clock(self):
        clock = _Clock()
        with patch(f"{_CACHE}.time", SimpleNamespace(monotonic=clock.monotonic)), patch(
            f"{_CACHE}.MCP_TOOLS_DISCOVERY_FAILURE_TTL", 30.0
        ), patch(f"{_CACHE}.MCP_TOOLS_CACHE_TTL", 300.0):
            yield clock

    @pytest.fixture
    def servers(self):
        """``down`` names the servers whose discovery raises ``error``.

        Set ``gate`` to an asyncio.Event to hold a down server's discovery open.
        """
        state = SimpleNamespace(
            down=set(), error=httpx.ConnectError("refused"), tools={}, gate=None
        )

        async def get_tools(*, server_name=None):
            if server_name in state.down:
                if state.gate is not None:
                    await state.gate.wait()
                raise state.error
            return state.tools.setdefault(server_name, [SimpleNamespace(name=f"{server_name}_tool", metadata=None)])

        client = MagicMock()
        client.get_tools = AsyncMock(side_effect=get_tools)
        with patch(f"{_LOADER}._mcp_adapters_available", True), patch(
            f"{_LOADER}.MultiServerMCPClient", return_value=client
        ), patch(f"{_LOADER}.get_cognito_token_provider", return_value=None), patch(
            f"{_LOADER}.LatencyInterceptor", return_value=MagicMock()
        ), patch(f"{_LOADER}.logger") as logger:
            state.client = client
            state.logger = logger
            yield state

    @staticmethod
    def _calls_for(client, server_name: str) -> int:
        return sum(
            1 for call in client.get_tools.await_args_list
            if call.kwargs.get("server_name") == server_name
        )

    @pytest.mark.asyncio
    async def test_the_next_turn_skips_a_down_server(self, clock, servers):
        servers.down = {"effis"}
        effis = [_mcp_server("effis", "https://effis.example/mcp")]

        assert await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1") == []
        assert await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1") == []

        assert self._calls_for(servers.client, "effis") == 1

    @pytest.mark.asyncio
    async def test_another_user_skips_it_too(self, clock, servers):
        servers.down = {"effis"}
        effis = [_mcp_server("effis", "https://effis.example/mcp")]

        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")
        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-2")

        assert self._calls_for(servers.client, "effis") == 1

    @pytest.mark.asyncio
    async def test_the_server_is_tried_again_after_the_window(self, clock, servers):
        servers.down = {"effis"}
        effis = [_mcp_server("effis", "https://effis.example/mcp")]
        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")

        clock.now += 29
        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")
        assert self._calls_for(servers.client, "effis") == 1

        servers.down = set()
        clock.now += 1
        tools = await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")

        assert [tool.name for tool in tools] == ["effis_tool"]
        assert self._calls_for(servers.client, "effis") == 2
        recovered = [
            call for call in servers.logger.info.call_args_list
            if "answers tool discovery again" in call.args[0]
        ]
        assert len(recovered) == 1
        assert recovered[0].args[1:] == ("effis", 30.0)

    @pytest.mark.asyncio
    async def test_a_list_missing_a_server_expires_with_its_window(self, clock, servers):
        servers.down = {"dummy"}
        both = [
            _mcp_server("effis", "https://effis.example/mcp"),
            _mcp_server("dummy", "https://dummy.example/mcp"),
        ]

        first = await _load_mcp_tools_for_servers(both, mcp_user_id="user-1")
        assert [tool.name for tool in first] == ["effis_tool"]

        clock.now += 29
        cached = await _load_mcp_tools_for_servers(both, mcp_user_id="user-1")
        assert [tool.name for tool in cached] == ["effis_tool"]
        assert servers.client.get_tools.await_count == 2

        servers.down = set()
        clock.now += 1
        tools = await _load_mcp_tools_for_servers(both, mcp_user_id="user-1")

        assert sorted(tool.name for tool in tools) == ["dummy_tool", "effis_tool"]

    @pytest.mark.asyncio
    async def test_a_full_list_keeps_the_normal_ttl(self, clock, servers):
        effis = [_mcp_server("effis", "https://effis.example/mcp")]
        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")

        clock.now += 299
        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")

        assert servers.client.get_tools.await_count == 1

    @pytest.mark.asyncio
    async def test_an_outage_is_logged_once(self, clock, servers, _policy_log):
        servers.down = {"effis"}
        effis = [_mcp_server("effis", "https://effis.example/mcp")]

        for _ in range(3):
            await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")
            clock.now += 31

        assert self._calls_for(servers.client, "effis") == 3
        assert _policy_log.await_count == 1
        assert servers.logger.error.call_count == 1
        assert servers.logger.warning.call_count == 1

    @pytest.mark.parametrize(
        ("error", "skipped"),
        [
            (TimeoutError(), True),
            (_in_task_groups(httpx.ReadTimeout("read")), True),
            (_in_task_groups(httpx.ConnectError("refused")), True),
            (ConnectionResetError(), True),
            (_in_task_groups(_http_error(503)), True),
            (_in_task_groups(_http_error(401)), False),
            (_in_task_groups(_http_error(429)), False),
            # A 404 reaches the caller as this, with no HTTP status in it.
            (_in_task_groups(_mcp_error("Session terminated")), False),
            (_in_task_groups(_mcp_error("Invalid request")), False),
            (RuntimeError("unexpected"), False),
        ],
        ids=[
            "timeout", "read-timeout", "connect", "reset", "503",
            "401", "429", "404", "json-rpc-error", "unknown",
        ],
    )
    @pytest.mark.asyncio
    async def test_only_failures_shared_by_every_caller_are_cached(
        self, clock, servers, error, skipped
    ):
        servers.down = {"effis"}
        servers.error = error
        effis = [_mcp_server("effis", "https://effis.example/mcp")]

        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")
        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")

        assert self._calls_for(servers.client, "effis") == (1 if skipped else 2)

    @pytest.mark.parametrize(
        ("error", "skipped"),
        [
            # What build_proxy_app's FastMCP proxy answers when its upstream is down.
            (_mcp_error("Client failed to connect: All connection attempts failed", -32603), True),
            (_mcp_error("Client failed to connect: Failed to initialize server session", 0), True),
            (_mcp_error("Server error '503 Service Unavailable' for url 'https://x/mcp'", -32603), True),
            (_mcp_error("Timed out while waiting for response to ClientRequest. Waited 300.0 seconds.", 408), True),
            (_mcp_error("Client error '401 Unauthorized' for url 'https://x/mcp'", -32603), False),
            (_mcp_error("Session terminated"), False),
        ],
        ids=["refused", "hung", "503", "request-timeout", "401", "404"],
    )
    @pytest.mark.asyncio
    async def test_the_proxy_reports_a_down_upstream_in_its_error(
        self, clock, servers, error, skipped
    ):
        servers.down = {"effis"}
        servers.error = _in_task_groups(error)
        effis = [_mcp_server("effis", "https://effis.example/mcp")]
        with patch(
            f"{_LOADER}.backend_mcp_proxy_url", return_value="http://127.0.0.1:8000/mcp/effis"
        ):
            for user in ("user-1", "user-2"):
                await _load_mcp_tools_for_servers(
                    effis, mcp_proxy_bearer_token="user-jwt", mcp_user_id=user
                )

        assert self._calls_for(servers.client, "effis") == (1 if skipped else 2)

    @pytest.mark.asyncio
    async def test_a_direct_mcp_error_is_not_read_as_a_down_upstream(self, clock, servers):
        servers.down = {"effis"}
        servers.error = _in_task_groups(
            _mcp_error("Client failed to connect: All connection attempts failed", -32603)
        )
        effis = [_mcp_server("effis", "https://effis.example/mcp")]

        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")
        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-2")

        assert self._calls_for(servers.client, "effis") == 2

    @pytest.mark.asyncio
    async def test_a_hung_server_costs_one_deadline_then_is_skipped(self, clock, servers):
        servers.down = {"effis"}
        servers.gate = asyncio.Event()  # never set: the server never answers
        effis = [_mcp_server("effis", "https://effis.example/mcp")]
        others = [_mcp_server("lakes", "https://lakes.example/mcp")]

        with patch(f"{_LOADER}.MCP_TOOLS_DISCOVERY_TIMEOUT", 0.05):
            first = await asyncio.wait_for(
                _load_mcp_tools_for_servers(effis + others, mcp_user_id="user-1"), timeout=1
            )
            second = await asyncio.wait_for(
                _load_mcp_tools_for_servers(effis + others, mcp_user_id="user-2"), timeout=1
            )

        assert [tool.name for tool in first] == ["lakes_tool"]
        assert [tool.name for tool in second] == ["lakes_tool"]
        assert self._calls_for(servers.client, "effis") == 1

    @pytest.mark.asyncio
    async def test_one_turn_probes_when_the_window_ends(self, clock, servers):
        servers.down = {"effis"}
        effis = [_mcp_server("effis", "https://effis.example/mcp")]
        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-0")

        clock.now += 30
        servers.gate = asyncio.Event()
        probe = asyncio.create_task(_load_mcp_tools_for_servers(effis, mcp_user_id="user-1"))
        for _ in range(5):
            await asyncio.sleep(0)
        # The other turns must not wait for the probe: a second probe would block.
        others = await asyncio.wait_for(
            asyncio.gather(
                *[_load_mcp_tools_for_servers(effis, mcp_user_id=f"user-{n}") for n in range(2, 6)]
            ),
            timeout=1,
        )

        assert others == [[], [], [], []]
        assert self._calls_for(servers.client, "effis") == 2
        servers.gate.set()
        assert await probe == []
        assert self._calls_for(servers.client, "effis") == 2

    @pytest.mark.asyncio
    async def test_a_list_built_during_a_probe_expires_within_a_window(self, clock, servers):
        servers.down = {"dummy"}
        both = [
            _mcp_server("effis", "https://effis.example/mcp"),
            _mcp_server("dummy", "https://dummy.example/mcp"),
        ]
        await _load_mcp_tools_for_servers(both[1:], mcp_user_id="user-0")

        clock.now += 30
        servers.gate = asyncio.Event()
        probe = asyncio.create_task(_load_mcp_tools_for_servers(both[1:], mcp_user_id="user-1"))
        for _ in range(5):
            await asyncio.sleep(0)
        await _load_mcp_tools_for_servers(both, mcp_user_id="user-2")
        servers.gate.set()
        servers.down = set()
        await probe

        clock.now += 30
        tools = await _load_mcp_tools_for_servers(both, mcp_user_id="user-2")

        assert sorted(tool.name for tool in tools) == ["dummy_tool", "effis_tool"]

    @pytest.mark.asyncio
    async def test_a_cancelled_probe_frees_the_server(self, clock, servers):
        servers.down = {"effis"}
        effis = [_mcp_server("effis", "https://effis.example/mcp")]
        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")

        clock.now += 30
        servers.gate = asyncio.Event()
        probe = asyncio.create_task(_load_mcp_tools_for_servers(effis, mcp_user_id="user-1"))
        for _ in range(5):
            await asyncio.sleep(0)
        probe.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe

        servers.gate = None
        servers.down = set()
        tools = await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")

        assert [tool.name for tool in tools] == ["effis_tool"]

    @pytest.mark.asyncio
    async def test_an_old_outage_is_logged_as_a_new_one(self, clock, servers, _policy_log):
        servers.down = {"effis"}
        effis = [_mcp_server("effis", "https://effis.example/mcp")]
        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")

        clock.now += 30 + 10 * 30 + 1
        await _load_mcp_tools_for_servers(effis, mcp_user_id="user-1")

        assert self._calls_for(servers.client, "effis") == 2
        assert _policy_log.await_count == 2

    @pytest.mark.asyncio
    async def test_the_proxy_route_fails_on_its_own(self, clock, servers):
        servers.down = {"effis"}
        effis = [_mcp_server("effis", "https://effis.example/mcp")]
        with patch(
            f"{_LOADER}.backend_mcp_proxy_url", return_value="http://127.0.0.1:8000/mcp/effis"
        ):
            await _load_mcp_tools_for_servers(
                effis, mcp_proxy_bearer_token="user-jwt", mcp_user_id="user-1"
            )
            servers.down = set()
            direct = await _load_mcp_tools_for_servers(effis, mcp_user_id="user-2")
            proxied = await _load_mcp_tools_for_servers(
                effis, mcp_proxy_bearer_token="user-jwt", mcp_user_id="user-3"
            )

        assert [tool.name for tool in direct] == ["effis_tool"]
        assert proxied == []

    @pytest.mark.asyncio
    async def test_a_new_url_is_tried_at_once(self, clock, servers):
        servers.down = {"effis"}
        await _load_mcp_tools_for_servers(
            [_mcp_server("effis", "https://old.example/mcp")], mcp_user_id="user-1"
        )

        await _load_mcp_tools_for_servers(
            [_mcp_server("effis", "https://new.example/mcp")], mcp_user_id="user-1"
        )

        assert self._calls_for(servers.client, "effis") == 2

    @pytest.mark.asyncio
    async def test_the_turn_span_names_the_skipped_server(self, clock, servers):
        from src.services.agents.core.runner import _mcp_setup_attributes

        servers.down = {"dummy"}
        request = GenerationRequest(query="test")
        request.mcp_server_configs = [
            _mcp_server("effis", "https://effis.example/mcp"),
            _mcp_server("dummy", "https://dummy.example/mcp"),
        ]
        await _load_mcp_tools_for_servers(request.mcp_server_configs, mcp_user_id="user-1")

        attributes = _mcp_setup_attributes(request, {"setup_mcp_tool_loading_s": 0.00042})

        assert attributes == {
            "eve.setup.mcp_tool_loading_s": 0.0,
            "eve.mcp.servers_unavailable": ("dummy",),
        }
        request.mcp_proxy_bearer_token = "user-jwt"
        with patch(
            f"{_LOADER}.backend_mcp_proxy_url", return_value="http://127.0.0.1:8000/mcp/x"
        ):
            assert _mcp_setup_attributes(request, {}) == {}
        request.mcp_proxy_bearer_token = None

        clock.now += 30
        assert _mcp_setup_attributes(request, {}) == {}

    def test_turn_attributes_never_raise(self):
        from src.services.agents.core.runner import _mcp_setup_attributes

        request = GenerationRequest(query="test")
        request.mcp_server_configs = [SimpleNamespace(name="no-config-row")]

        assert _mcp_setup_attributes(request, {"setup_mcp_tool_loading_s": 1.23456}) == {
            "eve.setup.mcp_tool_loading_s": 1.235
        }
